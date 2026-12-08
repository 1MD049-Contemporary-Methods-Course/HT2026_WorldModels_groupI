"""V-JEPA 2 ViT-g forecast decoded with Meta's OFFICIAL pixel decoder (no decoder training by us).

The decoder (jepa-wms, vjepa2_vitg_256_INet) was trained by Meta on ImageNet images,
so it has never seen our videos -> nothing memorised, no leakage.

Outputs in <out>_o1/:
  clean_real_then_pred.mp4  real context frames, then decoded prediction (no text) - for slides
  clean_decoded.mp4         decoded context + decoded prediction (same "look" throughout)
  sanity.png                rows: real | decoded real latents | (pred) - shows decoder fidelity
  forecast_official.json

Example (Pelle):
  python forecast_official.py --video data/crash.mp4 --n_ctx 16 --n_tgt 40 --stride 0.125 \
      --decoder ckpt/vjepa2_vitg_256_INet.pth.tar --out results/crash_official
"""
import argparse, json, os
import numpy as np
import torch

from run_compare import read_video, sample_by_time, to_square, load_model, encode, jepa_predict
from official_decoder import load_official_decoder, decode_tokens, URL

VERSION = "o2"


def write_mp4(path, frames01, fps, size):
    import av
    import torch.nn.functional as F
    x = F.interpolate(frames01, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    arr = (x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    with av.open(path, "w") as o:
        st = o.add_stream("libx264", rate=int(round(fps)))
        st.width = st.height = size
        st.pix_fmt = "yuv420p"
        st.options = {"crf": "16", "preset": "veryfast"}
        for f in arr:
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")): o.mux(p)
        for p in st.encode(): o.mux(p)


def sanity_png(path, rows, n=8):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(rows), n, figsize=(2 * n, 2.1 * len(rows)), squeeze=False)
    for r, (name, fr) in enumerate(rows):
        idx = np.linspace(0, len(fr) - 1, n).round().astype(int)
        for c, i in enumerate(idx):
            ax[r, c].imshow(fr[i].permute(1, 2, 0).numpy()); ax[r, c].axis("off")
        ax[r, 0].set_title(name, loc="left", fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--end", type=float, default=None, help="last real second (default: end of video)")
    ap.add_argument("--n_ctx", type=int, default=16)
    ap.add_argument("--n_tgt", type=int, default=16, help="frames to predict (even number)")
    ap.add_argument("--stride", type=float, default=None, help="seconds between frames")
    ap.add_argument("--model", default="facebook/vjepa2-vitg-fpc64-256")
    ap.add_argument("--decoder", default=URL, help="local .pth.tar or URL of the official decoder")
    ap.add_argument("--size", type=int, default=512, help="output video side (upscaled from 256)")
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--out", default="results/forecast_official")
    ap.add_argument("--match_stats", action="store_true",
                    help="rescale predicted tokens per channel to the context tokens' mean/std")
    ap.add_argument("--tiny_random", action="store_true", help="smoke test, random weights")
    a = ap.parse_args()
    a.out = f"{a.out.rstrip('/')}_{VERSION}"
    os.makedirs(a.out, exist_ok=True)
    print(f"forecast_official.py {VERSION} -> {a.out}/")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(a.model, device, a.tiny_random)
    cfg = model.config
    size, grid, tub = cfg.crop_size, cfg.crop_size // cfg.patch_size, cfg.tubelet_size
    tps = grid * grid
    if not a.tiny_random and cfg.hidden_size != 1408:
        raise SystemExit("the official decoder needs ViT-g features (--model facebook/vjepa2-vitg-fpc64-256)")
    dec = load_official_decoder(None if a.tiny_random else a.decoder, device, embed_dim=cfg.hidden_size)

    frames, fps = read_video(a.video)
    stride = a.stride or 2.0 / fps
    t_end = a.end if a.end is not None else (len(frames) - 1) / fps
    ctx_times = t_end - stride * np.arange(a.n_ctx)[::-1]
    ctx_u8, idx = sample_by_time(frames, fps, ctx_times)
    ctx = to_square(ctx_u8, size)
    print(f"context {ctx_times[0]:.2f}-{t_end:.2f}s ({a.n_ctx} frames, stride {stride:.3f}s) "
          f"-> predicting {a.n_tgt * stride:.2f}s")

    with torch.no_grad():
        ctx_tok = encode(model, ctx, device)                       # context only: no future leakage
        n_ctx_tok = (a.n_ctx // tub) * tps
        n_tot_tok = ((a.n_ctx + a.n_tgt) // tub) * tps
        pred_tok = jepa_predict(model, ctx_tok, n_ctx_tok, n_tot_tok, device)
    # diagnostics: is the prediction close to real latents?
    D = ctx_tok.shape[-1]
    ln = lambda t: torch.nn.functional.layer_norm(t, (D,))
    last = ln(ctx_tok[-tps:]); fut = ln(pred_tok).view(-1, tps, D)
    cos = [torch.nn.functional.cosine_similarity(f, last, dim=-1).mean().item() for f in fut]
    print("cos(pred step, last real tubelet):", " ".join(f"{c:.2f}" for c in cos))
    print(f"per-token std  real {ctx_tok.std(-1).mean():.3f} | pred {pred_tok.std(-1).mean():.3f}")
    print(f"spatial var    real {ln(ctx_tok).view(-1,tps,D).var(1).mean():.3f} | pred {fut.var(1).mean():.3f}")
    if a.match_stats:
        m_r, s_r = ctx_tok.mean(0), ctx_tok.std(0)
        m_p, s_p = pred_tok.mean(0), pred_tok.std(0)
        pred_tok = (pred_tok - m_p) / (s_p + 1e-6) * s_r + m_r
        print("match_stats: prediction rescaled to context statistics")
    del model; torch.cuda.empty_cache() if device == "cuda" else None

    rep = lambda x: x.repeat_interleave(tub, dim=0)               # one image per tubelet -> frame rate
    ctx_dec = rep(decode_tokens(dec, ctx_tok, grid, device))
    pred_dec = rep(decode_tokens(dec, pred_tok, grid, device))
    ctx_dec = torch.nn.functional.interpolate(ctx_dec, size=(size, size), mode="bilinear") if ctx_dec.shape[-1] != size else ctx_dec
    pred_dec = torch.nn.functional.interpolate(pred_dec, size=(size, size), mode="bilinear") if pred_dec.shape[-1] != size else pred_dec

    write_mp4(os.path.join(a.out, "clean_real_then_pred.mp4"), torch.cat([ctx, pred_dec]), a.fps, a.size)
    write_mp4(os.path.join(a.out, "clean_decoded.mp4"), torch.cat([ctx_dec, pred_dec]), a.fps, a.size)
    sanity_png(os.path.join(a.out, "sanity.png"),
               [("real context", ctx), ("official decoder on real latents", ctx_dec),
                ("official decoder on V-JEPA prediction", pred_dec)])
    json.dump(dict(version=VERSION, video=a.video, model=a.model, decoder=a.decoder,
                   context_seconds=[float(ctx_times[0]), float(t_end)], stride_s=stride,
                   predicted_seconds=a.n_tgt * stride, context_frames=idx.tolist()),
              open(os.path.join(a.out, "forecast_official.json"), "w"), indent=2)
    print("done:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
