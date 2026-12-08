"""
V-JEPA 2 (latent-space prediction) vs generative world models (Cosmos / LTX-Video)
on a crash-test video.

VERSION HISTORY  (results go to <--out>_<VERSION>/ so versions never overwrite each other)
  v1  first version (crashed on GPU when drawing PCA: cuda tensor -> numpy)
  v2  fix: move features to CPU after inference; add report.html
  v3  fair copy-last baseline: real context + frozen last FRAME, encoded like a generated
      video (v2 repeated the context-only latent, which put copy-last at a disadvantage);
      version tag in folder name, metrics.json and report
  v4  compare.mp4: side-by-side playback of every method (top: pixels, bottom: latent PCA),
      embedded in report.html
  v5  latent -> pixel decoder (latent_decoder.py) trained on this video with the target
      frames excluded; V-JEPA 2 predictions are decoded to video, plus a
      "GT latent -> decoder" column as the decoder's upper bound
  v6  sanity check "infill": the TRAINING-style task (a spatial block masked through all
      frames, encoder sees only visible tokens). Tells whether a failed future prediction
      is a bug in this pipeline or a limit of the model. Writes infill.mp4 + table.
  v7  v6's box hid the WHOLE car, so no method could recover it (unfair test). Now two fair
      masks: "half-car" (front half hidden, rear visible) and "random small blocks" (~30%,
      2x2-patch tubes, closer to V-JEPA training). Verdict is no longer automatic.
  v8  decoder-free diagnostics (diagnostics.py): retrieval accuracy of predicted tokens
      (top-1 / neighbour / car recall, orange-car detector) and retrieval RENDERING
      (each predicted token drawn as its most similar allowed patch: context for the
      future, visible patches for infill). future_retrieval.mp4 + retrieval columns.
  v9  predictor-aware decoder: v8 showed the predicted latents DO contain the car but the
      decoder (trained only on encoder latents) could not draw them. The decoder now also
      trains on predictor outputs from the training windows (future-prediction and
      random-block infill), still excluding the target frames.
  v10 decoder: + LPIPS perceptual loss (--perceptual, default 0.5) for sharper frames;
      --decoder_past_only trains it only on frames BEFORE the target (no near-duplicate
      slow-motion frames from after the target -> no indirect leakage).
      (also: fp32 automatically on GPUs without bf16, e.g. T4 - results unchanged)

Pipeline
  1. Read the real video, sample N_CTX + N_TGT frames.
  2. V-JEPA 2 latent prediction (no future leakage):
       ctx tokens  = encoder(context frames ONLY)
       pred tokens = predictor(ctx tokens -> target token positions)
       GT tokens   = encoder(full real clip)[target positions]
  3. Generated videos (Cosmos, LTX, ...): build clip = real context + generated future,
     encode with the SAME V-JEPA encoder, take target tokens -> compare to GT.
     => every method is measured in the same latent space.
  4. Baselines: "copy last" (repeat last context latent) in latent space,
     and "copy last frame" in pixel space.
  5. Pixel metrics (PSNR / SSIM / optional LPIPS) for methods that output pixels.
  6. PCA visualisation of patch features: lets you SEE JEPA predictions without a decoder.

Outputs (in --out): metrics.json, latent_cosine.png, pca_grid.png, frames_grid.png
"""
import argparse, json, os, math
from diagnostics import car_patch_mask, retrieval_scores, retrieval_render

VERSION = "v10"
import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------- video io
def read_video(path):
    """Return frames uint8 [T,H,W,3] and fps."""
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 30.0
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return np.stack(frames), fps


def sample_by_time(frames, fps, times):
    idx = np.clip(np.round(np.asarray(times) * fps).astype(int), 0, len(frames) - 1)
    return frames[idx], idx


def to_square(frames, size, chunk=32):
    """uint8 [T,H,W,3] -> float [T,3,size,size] in [0,1]: center square crop, then resize.
    Cropping at native resolution first keeps real and generated videos pixel-aligned."""
    if len(frames) > chunk:  # keep memory low for long videos
        return torch.cat([to_square(frames[i:i + chunk], size, chunk) for i in range(0, len(frames), chunk)])
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0
    _, _, h, w = x.shape
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    x = x[:, :, top:top + side, left:left + side]
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x.clamp(0, 1)


def normalize(x01):  # [T,3,H,W] -> model input [1,T,3,H,W]
    return ((x01 - MEAN) / STD).unsqueeze(0)


# ----------------------------------------------------------------------------- model
def load_model(name, device, tiny_random=False):
    from transformers import VJEPA2Model, VJEPA2Config
    if tiny_random:  # for smoke tests without downloading weights
        cfg = VJEPA2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                           pred_hidden_size=32, pred_num_hidden_layers=2,
                           pred_num_attention_heads=4, crop_size=64, frames_per_clip=16)
        model = VJEPA2Model(cfg)
    else:
        # bf16 needs compute capability >= 8 (A100/L40s/H100); older GPUs (e.g. T4) -> fp32
        bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if bf16 else torch.float32
        print(f"model dtype: {dtype}" + (f" on {torch.cuda.get_device_name()}" if device == "cuda" else ""))
        model = VJEPA2Model.from_pretrained(name, torch_dtype=dtype)
    return model.to(device).eval()


@torch.no_grad()
def encode(model, x01, device):
    """x01 [T,3,H,W] -> tokens [T/tubelet * gh * gw, D] (float32)."""
    dtype = next(model.parameters()).dtype
    out = model.get_vision_features(normalize(x01).to(device, dtype))
    return out[0].float().cpu()


@torch.no_grad()
def jepa_predict(model, ctx_tokens, n_ctx_tok, n_total_tok, device):
    dtype = next(model.parameters()).dtype
    cm = [torch.arange(n_ctx_tok, device=device).unsqueeze(0)]
    tm = [torch.arange(n_ctx_tok, n_total_tok, device=device).unsqueeze(0)]
    out = model.predictor(ctx_tokens.unsqueeze(0).to(device, dtype), context_mask=cm, target_mask=tm)
    return out.last_hidden_state[0].float().cpu()


@torch.no_grad()
def encode_visible(model, x01, vis_idx, device):
    """Encoder that only sees the visible tokens (exactly like V-JEPA's context encoder)."""
    dtype = next(model.parameters()).dtype
    enc = model.encoder
    h = enc.embeddings(normalize(x01).to(device, dtype))          # [1, N, D]
    pm = vis_idx.to(device).unsqueeze(0)
    h = h[:, vis_idx.to(device)]
    for layer in enc.layer:
        h = layer(h, pm)[0]
    return enc.layernorm(h)[0].float().cpu()


@torch.no_grad()
def infill_masks(T, grid, block, seed=0, frac=0.3, b=2):
    """Two tube masks [T,grid,grid]: a rectangle, and random bxb blocks covering ~frac."""
    r0, r1, c0, c1 = block
    rect = torch.zeros(T, grid, grid, dtype=torch.bool); rect[:, r0:r1, c0:c1] = True
    g = torch.Generator().manual_seed(seed)
    rnd = torch.zeros(grid, grid, dtype=torch.bool)
    while rnd.float().mean() < frac:
        r, c = torch.randint(0, grid - b + 1, (2,), generator=g).tolist()
        rnd[r:r + b, c:c + b] = True
    return {"half-car": rect, "random blocks": rnd.expand(T, grid, grid).clone()}


@torch.no_grad()
def jepa_infill(model, x01, m, device):
    """m: bool [T,grid,grid] tube mask (True = hidden). Encoder sees only visible tokens."""
    m = m.flatten()
    vis, hid = (~m).nonzero().squeeze(1), m.nonzero().squeeze(1)
    ctx = encode_visible(model, x01, vis, device)
    full = torch.zeros(m.numel(), ctx.shape[-1])  # predictor gathers context by index;
    full[vis] = ctx                               # hidden positions stay zero (never read)
    dtype = next(model.parameters()).dtype
    out = model.predictor(full.unsqueeze(0).to(device, dtype),
                          context_mask=[vis.to(device).unsqueeze(0)],
                          target_mask=[hid.to(device).unsqueeze(0)])
    return out.last_hidden_state[0].float().cpu(), vis, hid, m, ctx


def make_simple_video(out, name, cols, outlines=None, tile=256, fps=8):
    """cols: {title: frames [T,3,S,S]}; outlines: {title: bool [grid,grid]} hidden patches."""
    import av
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:
        font = ImageFont.load_default()
    names, gap, title = list(cols), 6, 28
    T = next(iter(cols.values())).shape[0]
    W = len(names) * (tile + gap) + gap; H = title + tile + 2 * gap
    W, H = W + W % 2, H + H % 2
    frames = []
    for i in range(T):
        cv = Image.new("RGB", (W, H), (20, 20, 20)); d = ImageDraw.Draw(cv)
        for c, n in enumerate(names):
            x = gap + c * (tile + gap)
            d.text((x + 2, 5), n, fill="white", font=font)
            im = Image.fromarray((cols[n][i].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
            cv.paste(im.resize((tile, tile), Image.BILINEAR), (x, title))
            if outlines and n in outlines:
                mk = outlines[n]; gs = mk.shape[0]; p = tile / gs
                for r in range(gs):
                    for cc in range(gs):
                        if not mk[r, cc]:
                            continue
                        x0, y0 = x + cc * p, title + r * p
                        if r == 0 or not mk[r - 1, cc]: d.line([x0, y0, x0 + p, y0], fill=(255, 210, 0), width=2)
                        if r == gs - 1 or not mk[r + 1, cc]: d.line([x0, y0 + p, x0 + p, y0 + p], fill=(255, 210, 0), width=2)
                        if cc == 0 or not mk[r, cc - 1]: d.line([x0, y0, x0, y0 + p], fill=(255, 210, 0), width=2)
                        if cc == gs - 1 or not mk[r, cc + 1]: d.line([x0 + p, y0, x0 + p, y0 + p], fill=(255, 210, 0), width=2)
        frames.append(np.asarray(cv))
    frames += [frames[-1]] * fps
    path = os.path.join(out, name)
    with av.open(path, "w") as o:
        st = o.add_stream("libx264", rate=fps); st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.options = {"crf": "20"}
        for f in frames:
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")): o.mux(p)
        for p in st.encode(): o.mux(p)


# ----------------------------------------------------------------------------- metrics
def ln(x):  # V-JEPA targets are compared after layer norm
    return F.layer_norm(x, x.shape[-1:])


def latent_metrics(pred, gt, tokens_per_step):
    """per target time step: mean cosine sim and mean L1 (as in V-JEPA loss), after LN."""
    p, g = ln(pred), ln(gt)
    cos = F.cosine_similarity(p, g, dim=-1).view(-1, tokens_per_step).mean(1)
    l1 = (p - g).abs().mean(-1).view(-1, tokens_per_step).mean(1)
    return {"cosine_per_step": cos.tolist(), "l1_per_step": l1.tolist(),
            "cosine_mean": cos.mean().item(), "l1_mean": l1.mean().item()}


def pixel_metrics(pred01, gt01, use_lpips=True):
    from skimage.metrics import structural_similarity as ssim
    mse = ((pred01 - gt01) ** 2).flatten(1).mean(1)
    psnr = (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).tolist()
    ss = [float(ssim(p.permute(1, 2, 0).numpy(), g.permute(1, 2, 0).numpy(),
               channel_axis=2, data_range=1.0)) for p, g in zip(pred01, gt01)]
    res = {"psnr_per_frame": psnr, "ssim_per_frame": ss,
           "psnr_mean": float(np.mean(psnr)), "ssim_mean": float(np.mean(ss))}
    if use_lpips:
        try:
            import lpips
            fn = lpips.LPIPS(net="alex", verbose=False)
            with torch.no_grad():
                d = fn(pred01 * 2 - 1, gt01 * 2 - 1).flatten().tolist()
            res.update(lpips_per_frame=d, lpips_mean=float(np.mean(d)))
        except Exception as e:  # lpips not installed / no weights offline
            res["lpips_error"] = str(e)
    return res


# ----------------------------------------------------------------------------- plots
def pca_rgb(tokens_list, grid, fit_on):
    """Project [N,D] token sets to RGB with a PCA fitted on `fit_on`."""
    X = ln(fit_on)
    mu = X.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(X - mu, q=3, center=False)
    proj = [(ln(t) - mu) @ V[:, :3] for t in tokens_list]
    allp = torch.cat(proj)
    lo, hi = allp.quantile(0.01, 0), allp.quantile(0.99, 0)
    return [((p - lo) / (hi - lo)).clamp(0, 1).view(-1, grid, grid, 3).numpy() for p in proj]


# ----------------------------------------------------------------------------- side-by-side video
def make_compare_video(out, clip, n_ctx, tub, grid, gt_all, pca_sets, pix_future, rel_times,
                       tile=256, fps=8):
    """compare.mp4 - one column per method. Top row: pixels, bottom row: latent PCA.
    Context frames are the same real input for every column; after that each method's future."""
    import av
    from PIL import Image, ImageDraw, ImageFont
    names = list(pca_sets)
    n_ctx_steps = n_ctx // tub
    proj = pca_rgb([gt_all] + [pca_sets[n] for n in names], grid, fit_on=gt_all)
    gt_pca, m_pca = proj[0], dict(zip(names, proj[1:]))
    try:
        font = ImageFont.load_default(size=17); small = ImageFont.load_default(size=14)
    except TypeError:
        font = small = ImageFont.load_default()

    gap, head, title = 6, 34, 26
    W = len(names) * (tile + gap) + gap
    H = head + title + 2 * tile + 3 * gap
    W, H = W + W % 2, H + H % 2
    to_tile = lambda x01: Image.fromarray((x01 * 255).astype(np.uint8)).resize((tile, tile), Image.BILINEAR)
    lat_tile = lambda a: Image.fromarray((a * 255).astype(np.uint8)).resize((tile, tile), Image.NEAREST)

    frames = []
    for i in range(clip.shape[0]):
        future = i >= n_ctx
        canvas = Image.new("RGB", (W, H), (20, 20, 20))
        d = ImageDraw.Draw(canvas)
        t = rel_times[i]
        banner = f"PREDICTED  t = +{t:.2f}s" if future else f"context (real input)  t = {t:.2f}s"
        d.rectangle([0, 0, W, head], fill=(170, 30, 30) if future else (40, 90, 160))
        d.text((gap + 4, 8), banner, fill="white", font=font)
        for c, n in enumerate(names):
            x = gap + c * (tile + gap)
            y0 = head + title
            d.text((x + 2, head + 5), n, fill="white", font=font)
            # pixels
            if not future:
                canvas.paste(to_tile(clip[i].permute(1, 2, 0).numpy()), (x, y0))
            elif pix_future.get(n) is not None:
                canvas.paste(to_tile(pix_future[n][i - n_ctx].permute(1, 2, 0).numpy()), (x, y0))
                if n in ("V-JEPA 2 predictor", "GT latent -> decoder"):
                    d.rectangle([x + 4, y0 + 4, x + 72, y0 + 24], fill=(0, 0, 0))
                    d.text((x + 8, y0 + 6), "decoded", fill=(255, 220, 120), font=small)
            else:
                d.rectangle([x, y0, x + tile, y0 + tile], fill=(45, 45, 45))
                d.text((x + 20, y0 + tile // 2 - 10), "latent only (no decoder)", fill=(200, 200, 200), font=small)
            # latent PCA
            y1 = y0 + tile + gap
            step = i // tub
            lat = gt_pca[step] if not future else m_pca[n][step - n_ctx_steps]
            canvas.paste(lat_tile(lat), (x, y1))
            if future:
                for yy in (y0, y1):
                    d.rectangle([x, yy, x + tile - 1, yy + tile - 1], outline=(220, 50, 50), width=3)
        frames.append(np.asarray(canvas))
    frames += [frames[-1]] * fps  # hold last frame ~1 s

    path = os.path.join(out, "compare.mp4")
    with av.open(path, "w") as o:
        st = o.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.options = {"crf": "20"}
        for f in frames:
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                o.mux(p)
        for p in st.encode():
            o.mux(p)
    return path


def save_plots(out, results, pca_imgs, frame_rows, step_times):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, r in results.items():
        ax.plot(step_times, r["latent"]["cosine_per_step"], marker="o", label=name)
    ax.set_xlabel("seconds after last context frame")
    ax.set_ylabel("cosine sim to GT latent (LN)")
    ax.set_title("Future prediction quality in V-JEPA 2 latent space")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "latent_cosine.png"), dpi=150); plt.close(fig)

    for fname, rows in [("pca_grid.png", pca_imgs), ("frames_grid.png", frame_rows)]:
        names = list(rows)
        n_col = len(next(iter(rows.values())))
        fig, axes = plt.subplots(len(names), n_col, figsize=(1.6 * n_col, 1.7 * len(names)),
                                 squeeze=False)
        for i, n in enumerate(names):
            for j in range(n_col):
                a = axes[i, j]; a.imshow(rows[n][j]); a.set_xticks([]); a.set_yticks([])
                if j == 0: a.set_ylabel(n, fontsize=8)
                if i == 0: a.set_title(f"+{step_times[j]:.2f}s", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, fname), dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="real crash-test video")
    ap.add_argument("--gen", nargs="*", default=[],
                    help="generated future videos as name=path[@offset_s], "
                         "e.g. cosmos_v2v=g/cosmos_v2v.mp4@0.4 ltx_i2v=g/ltx_i2v.mp4")
    ap.add_argument("--gen_offset", type=float, default=0.0,
                    help="time (s) in generated video that corresponds to the last context frame "
                         "(0 if it was image-to-video from that frame)")
    ap.add_argument("--start", type=float, default=0.0, help="clip start time (s) in real video")
    ap.add_argument("--n_ctx", type=int, default=16, help="context frames (multiple of 2)")
    ap.add_argument("--n_tgt", type=int, default=16, help="future frames to predict (multiple of 2)")
    ap.add_argument("--stride", type=float, default=None,
                    help="seconds between sampled frames (default: every 2nd native frame)")
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--infill_block", default="6,13,4,10",
                    help="half-car mask r0,r1,c0,c1 in patch units (16x16 grid; hides the car's front half)")
    ap.add_argument("--decoder_steps", type=int, default=4000, help="0 = no decoder")
    ap.add_argument("--perceptual", type=float, default=0.5, help="LPIPS weight in decoder loss (0 = L1 only)")
    ap.add_argument("--decoder_past_only", action="store_true",
                    help="train the decoder only on frames before the target (strict, no near-duplicates)")
    ap.add_argument("--decoder_gt_only", action="store_true",
                    help="v5-v8 behaviour: decoder trained on encoder latents only")
    ap.add_argument("--tiny_random", action="store_true", help="smoke test, random tiny model")
    a = ap.parse_args()
    assert a.n_ctx % 2 == 0 and a.n_tgt % 2 == 0, "frame counts must be multiples of tubelet=2"
    a.out = f"{a.out.rstrip('/')}_{VERSION}"
    os.makedirs(a.out, exist_ok=True)
    print(f"run_compare.py {VERSION} -> {a.out}/")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(a.model, device, a.tiny_random)
    cfg = model.config
    size, grid, tub = cfg.crop_size, cfg.crop_size // cfg.patch_size, cfg.tubelet_size
    tps = grid * grid  # tokens per time step

    # ---- real clip
    frames, fps = read_video(a.video)
    stride = a.stride or 2.0 / fps
    T = a.n_ctx + a.n_tgt
    times = a.start + stride * np.arange(T)
    clip_u8, idx = sample_by_time(frames, fps, times)
    print(f"video: {len(frames)} frames @ {fps:.1f} fps | using frames {idx[0]}..{idx[-1]} "
          f"(stride {stride:.3f}s, {T * stride:.2f}s total)")
    clip = to_square(clip_u8, size)
    ctx, tgt = clip[:a.n_ctx], clip[a.n_ctx:]
    n_ctx_tok, n_tot_tok = (a.n_ctx // tub) * tps, (T // tub) * tps
    t_last_ctx = times[a.n_ctx - 1]
    step_times = [float(times[a.n_ctx + k * tub + tub - 1] - t_last_ctx) for k in range(a.n_tgt // tub)]

    # ---- latents
    gt_all = encode(model, clip, device)                        # GT latents, whole clip
    gt_tok = gt_all[n_ctx_tok:]                                 # GT future latents
    ctx_tok = encode(model, ctx, device)                        # context only, no leakage
    pred_tok = jepa_predict(model, ctx_tok, n_ctx_tok, n_tot_tok, device)
    frozen = ctx[-1:].repeat(a.n_tgt, 1, 1, 1)                  # baseline: freeze last frame
    copy_tok = encode(model, torch.cat([ctx, frozen]), device)[n_ctx_tok:]  # evaluated like a generated video

    # ---- decoder: render latents as pixels (trained without the target frames)
    pred_pix = gt_dec_pix = None
    if a.decoder_steps > 0:
        from latent_decoder import train_decoder, decode
        step_native = max(1, int(round(stride * fps)))
        block_ = [int(v) for v in a.infill_block.split(",")]
        seed = [0]

        def variants(clip_w):  # same pixels, three kinds of latents
            full = encode(model, clip_w, device)
            half = clip_w.shape[0] // 2
            nct = (half // tub) * tps
            fut = jepa_predict(model, encode(model, clip_w[:half], device), nct, full.shape[0], device)
            seed[0] += 1
            msk = infill_masks(clip_w.shape[0] // tub, grid, block_, seed=seed[0])["random blocks"]
            inf_tok, _, hid_, _, _ = jepa_infill(model, clip_w, msk, device)
            v_inf = full.clone(); v_inf[hid_] = inf_tok
            return [full, torch.cat([full[:nct], fut]), v_inf]

        excl = (int(idx[a.n_ctx]), len(frames) if a.decoder_past_only else int(idx[-1]))
        dec = train_decoder(model, to_square(frames, size), step_native, T,
                            excl, encode, device, cfg, perceptual=a.perceptual,
                            steps=a.decoder_steps,
                            cache=os.path.join(a.out, "decoder.pt"),
                            variants_fn=None if a.decoder_gt_only else variants,
                            start_step=4 if a.decoder_gt_only else 6)
        pred_pix = decode(dec, pred_tok, device)
        gt_dec_pix = decode(dec, gt_tok, device)

    results = {
        "V-JEPA 2 predictor": {"latent": latent_metrics(pred_tok, gt_tok, tps)},
        "copy-last (baseline)": {
            "latent": latent_metrics(copy_tok, gt_tok, tps),
            "pixel": pixel_metrics(frozen, tgt, not a.no_lpips)},
    }
    if pred_pix is not None:
        results["V-JEPA 2 predictor"]["pixel"] = pixel_metrics(pred_pix, tgt, not a.no_lpips)
        results["GT latent -> decoder (upper bound)"] = {
            "latent": latent_metrics(gt_tok, gt_tok, tps),
            "pixel": pixel_metrics(gt_dec_pix, tgt, not a.no_lpips)}
    pca_sets = {"GT (encoder)": gt_tok, "V-JEPA 2 predictor": pred_tok, "copy-last (baseline)": copy_tok}
    if pred_pix is not None:
        pca_sets = {"GT (encoder)": gt_tok, "GT latent -> decoder": gt_tok,
                    "V-JEPA 2 predictor": pred_tok, "copy-last (baseline)": copy_tok}
    show = [k * tub + tub - 1 for k in range(a.n_tgt // tub)]  # one frame per tubelet
    to_img = lambda x: [x[i].permute(1, 2, 0).numpy() for i in show]
    frame_rows = {"GT": to_img(tgt), "copy-last": to_img(frozen)}
    pix_future = {"GT (encoder)": tgt, "V-JEPA 2 predictor": pred_pix, "copy-last (baseline)": frozen,
                  "GT latent -> decoder": gt_dec_pix}
    if pred_pix is not None:
        frame_rows["GT latent -> dec"] = to_img(gt_dec_pix)
        frame_rows["V-JEPA 2 (decoded)"] = to_img(pred_pix)

    # ---- generated videos
    for spec in a.gen:
        name, path = spec.split("=", 1)
        offset = a.gen_offset
        if "@" in path:  # name=path@offset  (per-video offset)
            path, off = path.rsplit("@", 1)
            offset = float(off)
        g_frames, g_fps = read_video(path)
        g_times = offset + (times[a.n_ctx:] - t_last_ctx)
        if g_times[-1] * g_fps > len(g_frames) - 1:
            print(f"[warn] {name}: video too short ({len(g_frames) / g_fps:.2f}s), last frames repeated")
        g_u8, _ = sample_by_time(g_frames, g_fps, g_times)
        g = to_square(g_u8, size)
        g_tok = encode(model, torch.cat([ctx, g]), device)[n_ctx_tok:]
        results[name] = {"latent": latent_metrics(g_tok, gt_tok, tps),
                         "pixel": pixel_metrics(g, tgt, not a.no_lpips)}
        pca_sets[name] = g_tok
        frame_rows[name] = to_img(g)
        pix_future[name] = g

    # ---- sanity check: training-style infill (tube masks; encoder sees only visible tokens)
    block = [int(v) for v in a.infill_block.split(",")]
    cos = lambda p, g: F.cosine_similarity(ln(p), ln(g), dim=-1).mean().item()
    infill = {"future_pred_cos": results["V-JEPA 2 predictor"]["latent"]["cosine_mean"], "tests": {}}
    inf_cols = {"GT": clip}
    car = car_patch_mask(clip, grid, tub)
    retr_inf = {}
    if pred_pix is not None:
        inf_cols["GT latent -> decoder"] = decode(dec, gt_all, device)
    for mname, mask in infill_masks(T // tub, grid, block).items():
        inf_tok, vis, hid, m, vis_tok = jepa_infill(model, clip, mask, device)
        gt_hid = gt_all[hid]
        mean_fill = gt_all[vis].mean(0, keepdim=True).expand_as(gt_hid)
        infill["tests"][mname] = {"masked_fraction": float(m.float().mean()),
                                  "jepa_cos": cos(inf_tok, gt_hid), "mean_fill_cos": cos(mean_fill, gt_hid)}
        t = infill["tests"][mname]
        print(f"infill [{mname}] ({t['masked_fraction']:.0%} masked): "
              f"V-JEPA cos {t['jepa_cos']:.4f} | mean-fill {t['mean_fill_cos']:.4f}")
        t["retrieval_jepa"] = retrieval_scores(inf_tok, hid, gt_all, grid, car)
        t["retrieval_mean_fill"] = retrieval_scores(mean_fill, hid, gt_all, grid, car)
        print(f"   retrieval: V-JEPA top1 {t['retrieval_jepa']['top1']:.2f} within1 "
              f"{t['retrieval_jepa']['within1']:.2f} car {t['retrieval_jepa']['car_recall']:.2f} | "
              f"mean-fill car {t['retrieval_mean_fill']['car_recall']:.2f} | chance car {t['retrieval_jepa']['chance_car']:.2f}")
        retr_inf[mname] = retrieval_render(inf_tok, hid, vis_tok, vis, clip, grid, tub)
        if pred_pix is not None:
            comp = gt_all.clone(); comp[hid] = inf_tok
            inf_cols[f"V-JEPA: {mname}"] = decode(dec, comp, device)
    masks = infill_masks(T // tub, grid, block)
    for mname, fr in retr_inf.items():
        inf_cols[f"{mname} (retrieval)"] = fr
    make_simple_video(a.out, "infill.mp4", inf_cols,
                      outlines={"V-JEPA: half-car": masks["half-car"][0],
                                "V-JEPA: random blocks": masks["random blocks"][0],
                                "half-car (retrieval)": masks["half-car"][0],
                                "random blocks (retrieval)": masks["random blocks"][0]})

    # ---- decoder-free check of the FUTURE prediction
    fut_pos = torch.arange(n_ctx_tok, n_tot_tok)
    ctx_pos = torch.arange(n_ctx_tok)
    infill["future_retrieval"] = {
        "V-JEPA 2 predictor": retrieval_scores(pred_tok, fut_pos, gt_all, grid, car),
        "copy-last (baseline)": retrieval_scores(copy_tok, fut_pos, gt_all, grid, car)}
    fr_ = infill["future_retrieval"]
    print(f"future retrieval: V-JEPA top1 {fr_['V-JEPA 2 predictor']['top1']:.2f} car "
          f"{fr_['V-JEPA 2 predictor']['car_recall']:.2f} | copy-last top1 "
          f"{fr_['copy-last (baseline)']['top1']:.2f} car {fr_['copy-last (baseline)']['car_recall']:.2f}")
    rend = lambda tok: retrieval_render(tok, fut_pos, ctx_tok, ctx_pos, clip, grid, tub)[a.n_ctx:]
    make_simple_video(a.out, "future_retrieval.mp4", {
        "GT future": tgt, "GT latent (retrieval)": rend(gt_tok),
        "V-JEPA 2 (retrieval)": rend(pred_tok), "copy-last (retrieval)": rend(copy_tok)})

    # ---- visualise
    grid_sets = {n: t for n, t in pca_sets.items() if n != "GT latent -> decoder"}
    pca = pca_rgb(list(grid_sets.values()), grid, fit_on=gt_tok)
    pca_rows = {n: [p[k] for k in range(a.n_tgt // tub)] for n, p in zip(grid_sets, pca)}
    save_plots(a.out, results, pca_rows, frame_rows, step_times)
    make_compare_video(a.out, clip, a.n_ctx, tub, grid, gt_all, pca_sets, pix_future,
                       times - t_last_ctx)

    meta = dict(infill=infill, version=VERSION, video=a.video, model=a.model, fps=fps, frame_idx=idx.tolist(), stride_s=stride,
                n_ctx=a.n_ctx, n_tgt=a.n_tgt, step_times_s=step_times, gen_offset=a.gen_offset)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)

    print(f"\n{'method':28s} {'latent cos':>10s} {'latent L1':>10s} {'PSNR':>7s} {'SSIM':>6s} {'LPIPS':>6s}")
    for n, r in results.items():
        p = r.get("pixel", {})
        fmt = lambda k, w, d: f"{p[k]:{w}.{d}f}" if k in p else " " * (w - 1) + "-"
        print(f"{n:28s} {r['latent']['cosine_mean']:10.4f} {r['latent']['l1_mean']:10.4f} "
              f"{fmt('psnr_mean', 7, 2)} {fmt('ssim_mean', 6, 3)} {fmt('lpips_mean', 6, 3)}")
    write_report(a.out, meta, results)
    print(f"\nsaved to {a.out}/  (open report.html in a browser)")


def write_report(out, meta, results):
    """Single self-contained HTML page: metrics table + all plots (images embedded)."""
    import base64, html
    img = lambda f: base64.b64encode(open(os.path.join(out, f), "rb").read()).decode()
    cell = lambda r, k, d: f"{r[k]:.{d}f}" if k in r else "–"
    rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{r['latent']['cosine_mean']:.4f}</td>"
        f"<td>{r['latent']['l1_mean']:.4f}</td><td>{cell(r.get('pixel', {}), 'psnr_mean', 2)}</td>"
        f"<td>{cell(r.get('pixel', {}), 'ssim_mean', 3)}</td><td>{cell(r.get('pixel', {}), 'lpips_mean', 3)}</td></tr>"
        for n, r in results.items())
    figs = [("latent_cosine.png", "Latent-space prediction quality over time (higher = better)"),
            ("pca_grid.png", "PCA of patch features (GT vs predictions) — same colours = similar latents"),
            ("frames_grid.png", "Frames: ground truth vs generated")]
    video = (f"<h2>Side-by-side playback</h2><p class='meta'>Top row: pixels · bottom row: latent PCA "
             f"(same colour = similar features). Blue banner = real context given to every method, "
             f"red = each method's prediction.</p>"
             f"<video src='data:video/mp4;base64,{img('compare.mp4')}' controls autoplay loop muted playsinline></video>")
    inf = meta.get("infill")
    if inf:
        rows_i = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{v['masked_fraction']:.0%}</td>"
            f"<td>{v['jepa_cos']:.4f}</td><td>{v['mean_fill_cos']:.4f}</td></tr>"
            for k, v in inf["tests"].items())
        video += (f"<h2>Sanity check: infill (training-style masks)</h2>"
                  f"<p class='meta'>Yellow outline = patches hidden in EVERY frame; the encoder only sees the rest "
                  f"and the predictor fills the hidden patches (decoded for display). "
                  f"Judge by eye: does V-JEPA restore the hidden part of the car?</p>"
                  f"<table><tr><th>mask</th><th>hidden</th><th>V-JEPA cos ↑</th><th>mean-fill cos ↑</th></tr>"
                  f"{rows_i}</table><p class='meta'>Main task (future prediction) V-JEPA cos: "
                  f"{inf['future_pred_cos']:.4f}. Note: layer-normed features share a large common "
                  f"component, so even mean-fill scores high; compare the gap, not the absolute value.</p>")
        fmt = lambda r: (f"<td>{r['top1']:.2f}</td><td>{r['within1']:.2f}</td>"
                         f"<td>{r['car_recall']:.2f}</td>")
        rr = ""
        for k, v in inf["tests"].items():
            rr += f"<tr><td>infill {html.escape(k)} · V-JEPA</td>{fmt(v['retrieval_jepa'])}</tr>"
            rr += f"<tr><td>infill {html.escape(k)} · mean-fill</td>{fmt(v['retrieval_mean_fill'])}</tr>"
        for k, v in inf.get("future_retrieval", {}).items():
            rr += f"<tr><td>future · {html.escape(k)}</td>{fmt(v)}</tr>"
        anyr = next(iter(inf["tests"].values()))["retrieval_jepa"]
        video += (f"<h2>Decoder-free check: retrieval</h2><p class='meta'>For each predicted token, the most "
                  f"similar GT token in the same frame. top-1 = exact position, within-1 = position or a "
                  f"neighbour, car recall = car stays car. Chance: top-1 {anyr['chance_top1']:.3f}, "
                  f"within-1 {anyr['chance_within1']:.3f}, car ≈ {anyr['chance_car']:.2f}.</p>"
                  f"<table><tr><th>prediction</th><th>top-1 ↑</th><th>within-1 ↑</th><th>car recall ↑</th></tr>"
                  f"{rr}</table>")
        if os.path.exists(os.path.join(out, "future_retrieval.mp4")):
            video += ("<h3>Future prediction rendered by retrieval (no decoder, no leakage: patches "
                      "come only from the context frames)</h3>"
                      f"<video src='data:video/mp4;base64,{img('future_retrieval.mp4')}' controls autoplay loop muted playsinline></video>")
        if os.path.exists(os.path.join(out, "infill.mp4")):
            video += f"<video src='data:video/mp4;base64,{img('infill.mp4')}' controls autoplay loop muted playsinline></video>"
    sections = video + "".join(f"<h2>{t}</h2><img src='data:image/png;base64,{img(f)}'>" for f, t in figs)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>JEPA vs generative — results</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;margin:1rem 0}}td,th{{border:1px solid #ccc;padding:.4rem .8rem;text-align:right}}
td:first-child,th:first-child{{text-align:left}}th{{background:#f3f3f3}}img,video{{max-width:100%;border:1px solid #eee}}
.meta{{color:#666;font-size:.9rem}}</style></head><body>
<h1>V-JEPA 2 vs generative world models</h1>
<p class="meta"><b>run_compare.py {meta['version']}</b> · {html.escape(meta['video'])} · model {html.escape(meta['model'])} ·
context {meta['n_ctx']} frames → predict {meta['n_tgt']} frames · stride {meta['stride_s']:.3f}s ·
frames {meta['frame_idx'][0]}–{meta['frame_idx'][-1]}</p>
<table><tr><th>method</th><th>latent cos ↑</th><th>latent L1 ↓</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th></tr>
{rows}</table>{sections}</body></html>"""
    with open(os.path.join(out, "report.html"), "w") as f:
        f.write(page)


if __name__ == "__main__":
    main()
