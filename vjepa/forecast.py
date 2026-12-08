"""
Forecast BEYOND the end of the video with V-JEPA 2 (no ground truth -> qualitative).

Same starting point as the teammates' Cosmos / LTX continuations: the model sees the last
~1 s of crash.mp4 and predicts what comes after the cut.

  context   = last N_CTX sampled frames of the video (default: 16 frames, every 2nd -> ~1 s)
  predicted = next N_TGT tubelet frames (default 16 -> ~1 s after the end)

Rendering (V-JEPA has no decoder):
  - "decoded"   : latent_decoder trained on the WHOLE video (allowed: no ground truth exists
                  after the end), predictor-aware, L1 + LPIPS
  - "retrieval" : each predicted token drawn as its most similar CONTEXT patch (decoder-free)
Optional --gen name=path@offset adds other models' continuations side by side
(offset = second in that video that corresponds to the last real frame).

Outputs in <out>_<VERSION>/: forecast.mp4, forecast_frames.png, forecast_report.html

f2: --decoder_videos (train one decoder on several short clips, windows never cross clips),
    --decoder_start_step, --decoder_cache (train once, reuse for the other clips)
"""
import argparse, base64, json, os
import numpy as np
import torch

from run_compare import (read_video, sample_by_time, to_square, load_model, encode,
                         jepa_predict, jepa_infill, infill_masks)
from latent_decoder import train_decoder, decode
from diagnostics import retrieval_render

VERSION = "f2"


def render_video(path, ctx, cols, rel_t, n_ctx, tile=256, fps=8):
    """ctx [n_ctx,3,S,S] real frames shown in every column, then cols {name: [n_tgt,3,S,S]}."""
    import av
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=17); small = ImageFont.load_default(size=14)
    except TypeError:
        font = small = ImageFont.load_default()
    names, gap, head, title = list(cols), 6, 34, 26
    W = len(names) * (tile + gap) + gap; H = head + title + tile + 2 * gap
    W, H = W + W % 2, H + H % 2
    n_tgt = next(iter(cols.values())).shape[0]
    to_img = lambda x: Image.fromarray((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((tile, tile), Image.BILINEAR)
    frames = []
    for i in range(n_ctx + n_tgt):
        fut = i >= n_ctx
        cv = Image.new("RGB", (W, H), (20, 20, 20)); d = ImageDraw.Draw(cv)
        d.rectangle([0, 0, W, head], fill=(170, 30, 30) if fut else (40, 90, 160))
        d.text((gap + 4, 8), (f"PREDICTED (after the video ends)  t = +{rel_t[i]:.2f}s" if fut
                              else f"context: last real frames  t = {rel_t[i]:.2f}s"), fill="white", font=font)
        for c, n in enumerate(names):
            x = gap + c * (tile + gap)
            d.text((x + 2, head + 5), n, fill="white", font=font)
            cv.paste(to_img(cols[n][i - n_ctx] if fut else ctx[i]), (x, head + title))
            if fut:
                d.rectangle([x, head + title, x + tile - 1, head + title + tile - 1], outline=(220, 50, 50), width=3)
        frames.append(np.asarray(cv))
    frames += [frames[-1]] * fps
    with av.open(path, "w") as o:
        st = o.add_stream("libx264", rate=fps); st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.options = {"crf": "20"}
        for f in frames:
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")): o.mux(p)
        for p in st.encode(): o.mux(p)


def frames_png(path, ctx_last, cols, times, tub):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = list(range(tub - 1, next(iter(cols.values())).shape[0], tub))
    rows = list(cols)
    fig, ax = plt.subplots(len(rows), len(show) + 1, figsize=(1.6 * (len(show) + 1), 1.7 * len(rows)), squeeze=False)
    for r, n in enumerate(rows):
        ax[r, 0].imshow(ctx_last.permute(1, 2, 0).numpy())
        for j, k in enumerate(show):
            ax[r, j + 1].imshow(cols[n][k].permute(1, 2, 0).numpy())
            if r == 0: ax[r, j + 1].set_title(f"+{times[k]:.2f}s", fontsize=8)
        if r == 0: ax[r, 0].set_title("last real frame", fontsize=8)
        ax[r, 0].set_ylabel(n, fontsize=8)
        for a_ in ax[r]: a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--end", type=float, default=None, help="last real second to use (default: end of video)")
    ap.add_argument("--n_ctx", type=int, default=16)
    ap.add_argument("--n_tgt", type=int, default=16)
    ap.add_argument("--stride", type=float, default=None, help="seconds between frames (default 2 native frames)")
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--decoder_steps", type=int, default=4000)
    ap.add_argument("--perceptual", type=float, default=0.5)
    ap.add_argument("--decoder_videos", nargs="*", default=[], help="extra clips to train the decoder on")
    ap.add_argument("--decoder_start_step", type=int, default=6, help="frames between training windows")
    ap.add_argument("--decoder_cache", default=None, help="decoder weights file to reuse/create")
    ap.add_argument("--gen", nargs="*", default=[], help="other continuations: name=path@offset_s")
    ap.add_argument("--out", default="results/forecast")
    ap.add_argument("--tiny_random", action="store_true")
    a = ap.parse_args()
    a.out = f"{a.out.rstrip('/')}_{VERSION}"
    os.makedirs(a.out, exist_ok=True)
    print(f"forecast.py {VERSION} -> {a.out}/")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.model, device, a.tiny_random)
    cfg = model.config
    size, grid, tub = cfg.crop_size, cfg.crop_size // cfg.patch_size, cfg.tubelet_size
    tps = grid * grid

    frames, fps = read_video(a.video)
    stride = a.stride or 2.0 / fps
    t_end = a.end if a.end is not None else (len(frames) - 1) / fps
    ctx_times = t_end - stride * np.arange(a.n_ctx)[::-1]
    ctx_u8, idx = sample_by_time(frames, fps, ctx_times)
    ctx = to_square(ctx_u8, size)
    rel_t = list(ctx_times - t_end) + [stride * (k + 1) for k in range(a.n_tgt)]
    print(f"video: {len(frames)} frames @ {fps:.1f} fps | context frames {idx[0]}..{idx[-1]} "
          f"({ctx_times[0]:.2f}-{t_end:.2f}s) -> predicting {a.n_tgt * stride:.2f}s after the end")

    # ---- V-JEPA 2 forecast in latent space
    n_ctx_tok = (a.n_ctx // tub) * tps
    n_tot_tok = ((a.n_ctx + a.n_tgt) // tub) * tps
    ctx_tok = encode(model, ctx, device)
    pred_tok = jepa_predict(model, ctx_tok, n_ctx_tok, n_tot_tok, device)

    # ---- decoder on the whole video (no ground truth after the end -> nothing to exclude)
    T = a.n_ctx + a.n_tgt
    seed = [0]

    def variants(clip_w):
        full = encode(model, clip_w, device)
        half = clip_w.shape[0] // 2
        nct = (half // tub) * tps
        fut = jepa_predict(model, encode(model, clip_w[:half], device), nct, full.shape[0], device)
        seed[0] += 1
        msk = infill_masks(clip_w.shape[0] // tub, grid, [0, 1, 0, 1], seed=seed[0])["random blocks"]
        inf_tok, _, hid_, _, _ = jepa_infill(model, clip_w, msk, device)
        v_inf = full.clone(); v_inf[hid_] = inf_tok
        return [full, torch.cat([full[:nct], fut]), v_inf]

    step_native = max(1, int(round(stride * fps)))
    train_clips = [to_square(frames, size)] + [to_square(read_video(v)[0], size) for v in a.decoder_videos]
    dec = train_decoder(model, train_clips, step_native, T, (-1, -1), encode, device, cfg,
                        steps=a.decoder_steps, cache=a.decoder_cache or os.path.join(a.out, "decoder.pt"),
                        variants_fn=variants, start_step=a.decoder_start_step, perceptual=a.perceptual)

    fut_pos = torch.arange(n_ctx_tok, n_tot_tok)
    cols = {
        "V-JEPA 2 (decoded)": decode(dec, pred_tok, device),
        "V-JEPA 2 (retrieval)": retrieval_render(
            pred_tok, fut_pos, ctx_tok, torch.arange(n_ctx_tok),
            torch.cat([ctx, torch.zeros(a.n_tgt, *ctx.shape[1:])]), grid, tub)[a.n_ctx:],
        "copy-last": ctx[-1:].repeat(a.n_tgt, 1, 1, 1),
    }
    for spec in a.gen:  # other models' continuations, aligned in time
        name, path = spec.split("=", 1)
        off = 0.0
        if "@" in path:
            path, off = path.rsplit("@", 1); off = float(off)
        g, gfps = read_video(path)
        gt = off + stride * np.arange(1, a.n_tgt + 1)
        if gt[-1] * gfps > len(g) - 1:
            print(f"[warn] {name} is shorter than the forecast; last frame repeated")
        cols[name] = to_square(sample_by_time(g, gfps, gt)[0], size)

    render_video(os.path.join(a.out, "forecast.mp4"), ctx, cols, rel_t, a.n_ctx)
    frames_png(os.path.join(a.out, "forecast_frames.png"), ctx[-1], cols, rel_t[a.n_ctx:], tub)

    meta = dict(version=VERSION, video=a.video, model=a.model, fps=fps, context_frames=idx.tolist(),
                context_seconds=[float(ctx_times[0]), float(t_end)], stride_s=stride,
                predicted_seconds_after_end=a.n_tgt * stride, gen=a.gen, perceptual=a.perceptual)
    json.dump(meta, open(os.path.join(a.out, "forecast.json"), "w"), indent=2)
    b64 = lambda f: base64.b64encode(open(os.path.join(a.out, f), "rb").read()).decode()
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>V-JEPA 2 forecast beyond the video</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#222}}
img,video{{max-width:100%;border:1px solid #eee}}.meta{{color:#666;font-size:.9rem}}</style></head><body>
<h1>V-JEPA 2 forecast beyond the end of the video</h1>
<p class="meta"><b>forecast.py {VERSION}</b> · {a.video} · {a.model} · context {ctx_times[0]:.2f}–{t_end:.2f}s
({a.n_ctx} frames) → {a.n_tgt} predicted frames ({a.n_tgt * stride:.2f}s after the end) · no ground truth: qualitative only</p>
<p>Blue = the last real frames (same input for every column). Red = predictions after the video ends.
<b>decoded</b>: small decoder trained on this video (predictor-aware, L1 + {a.perceptual}·LPIPS).
<b>retrieval</b>: each predicted patch replaced by its most similar context patch (no decoder).</p>
<video src="data:video/mp4;base64,{b64('forecast.mp4')}" controls autoplay loop muted playsinline></video>
<h2>Frames</h2><img src="data:image/png;base64,{b64('forecast_frames.png')}"></body></html>"""
    open(os.path.join(a.out, "forecast_report.html"), "w").write(html)
    print(f"saved to {a.out}/  (open forecast_report.html)")


if __name__ == "__main__":
    main()
