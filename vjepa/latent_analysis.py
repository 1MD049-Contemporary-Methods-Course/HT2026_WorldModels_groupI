"""Latent-space analysis of V-JEPA 2 forecasts (no decoder involved).

  python latent_analysis.py --video data/crash.mp4 --stride 0.133 --n_ctx 16 --n_tgt 38 --test_end 11.35

Outputs (results/latent_analysis/):
  A_change_over_time.png  how much the latent changes per step: real video vs prediction
  B_change_heatmap.png    WHERE the predicted latent changes (per patch), over the last real frame
  C_vs_ground_truth.png   prediction vs real future (only where the video continues), with copy-last baseline
  latent_analysis.json    all numbers
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

from run_compare import read_video, sample_by_time, to_square, load_model, encode, jepa_predict


def ln(t):
    return F.layer_norm(t, (t.shape[-1],))


def steps(tok, tps):  # [n*tps, D] -> [n, tps, D], layer-normed (V-JEPA's target space)
    return ln(tok).view(-1, tps, tok.shape[-1])


def cos_steps(a, b):  # mean patch cosine, per step
    return F.cosine_similarity(a, b, dim=-1).mean(-1).tolist()


def l1_steps(a, b):
    return (a - b).abs().mean((-1, -2)).tolist()


def forecast(model, frames, fps, t_end, a, size, tub, tps, device, with_gt):
    ctx_times = t_end - a.stride * np.arange(a.n_ctx)[::-1]
    ctx = to_square(sample_by_time(frames, fps, ctx_times)[0], size)
    ctx_tok = encode(model, ctx, device)
    n_ctx_tok = (a.n_ctx // tub) * tps
    pred = jepa_predict(model, ctx_tok, n_ctx_tok, ((a.n_ctx + a.n_tgt) // tub) * tps, device)
    out = dict(ctx=ctx, ctx_s=steps(ctx_tok, tps), pred_s=steps(pred, tps))
    if with_gt:  # encode context + real future together (same as V-JEPA's targets)
        fut_times = t_end + a.stride * np.arange(1, a.n_tgt + 1)
        full = to_square(sample_by_time(frames, fps, np.concatenate([ctx_times, fut_times]))[0], size)
        gt = encode(model, full, device)[n_ctx_tok:]
        # copy-last: last real frame frozen, encoded as a video (fair baseline)
        frozen = torch.cat([ctx, ctx[-1:].repeat(a.n_tgt, 1, 1, 1)])
        cp = encode(model, frozen, device)[n_ctx_tok:]
        out.update(gt_s=steps(gt, tps), copy_s=steps(cp, tps))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--n_ctx", type=int, default=16)
    ap.add_argument("--n_tgt", type=int, default=38)
    ap.add_argument("--stride", type=float, default=0.133)
    ap.add_argument("--end", type=float, default=None, help="forecast start (default: end of video)")
    ap.add_argument("--test_end", type=float, default=None,
                    help="second test INSIDE the video so the real future exists (needs n_tgt*stride s after it)")
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--out", default="results/latent_analysis")
    ap.add_argument("--tiny_random", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.model, device, a.tiny_random)
    cfg = model.config
    size, grid, tub = cfg.crop_size, cfg.crop_size // cfg.patch_size, cfg.tubelet_size
    tps = grid * grid
    dt = a.stride * tub  # seconds per latent step
    frames, fps = read_video(a.video)
    t_end = a.end if a.end is not None else (len(frames) - 1) / fps
    res = {}

    # ---------------- A + B: forecast after the end of the video
    f = forecast(model, frames, fps, t_end, a, size, tub, tps, device, with_gt=False)
    c, p = f["ctx_s"], f["pred_s"]
    real_step = l1_steps(c[1:], c[:-1])                       # real change between consecutive steps
    pred_step = l1_steps(p[1:], p[:-1])
    pred_vs_last = l1_steps(p, c[-1:].expand_as(p))
    res["A"] = dict(real_step_change=real_step, pred_step_change=pred_step,
                    pred_change_vs_last_real=pred_vs_last,
                    cos_pred_vs_last_real=cos_steps(p, c[-1:].expand_as(p)),
                    spatial_std_real=c.std(1).mean(-1).tolist(), spatial_std_pred=p.std(1).mean(-1).tolist())
    print(f"real change per step   mean {np.mean(real_step):.3f}")
    print(f"pred change per step   mean {np.mean(pred_step):.3f}  (first 3: {np.round(pred_step[:3], 3).tolist()})")
    print(f"pred vs last real      {np.round(pred_vs_last[::4], 3).tolist()}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    tr = -dt * np.arange(len(real_step))[::-1]
    tp = dt * np.arange(1, len(pred_step) + 1)
    ax[0].plot(tr, real_step, "o-", label="real video (context)")
    ax[0].plot(tp, pred_step, "o-", c="tab:red", label="V-JEPA prediction")
    ax[0].axvline(0, c="k", lw=0.8); ax[0].set_xlabel("time (s), 0 = end of real video")
    ax[0].set_ylabel("latent change per step (L1)"); ax[0].set_title("How much does the latent move?"); ax[0].legend()
    ax[1].plot(dt * np.arange(1, len(pred_vs_last) + 1), pred_vs_last, "o-", c="tab:red", label="prediction vs last real step")
    ax[1].axhline(np.mean(real_step), ls="--", c="tab:blue", label="typical real change per step")
    ax[1].set_xlabel("seconds after the end"); ax[1].set_ylabel("L1 distance"); ax[1].legend()
    ax[1].set_title("Does the prediction drift away from the last frame?")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "A_change_over_time.png"), dpi=120); plt.close()

    # B: where does the predicted latent change? (per patch, vs last real step)
    show = np.linspace(0, len(p) - 1, 4).round().astype(int)
    last_img = f["ctx"][-1].permute(1, 2, 0).numpy()
    real_map = (c[-1] - c[-2]).abs().mean(-1).view(grid, grid).numpy()
    maps = [(p[k] - c[-1]).abs().mean(-1).view(grid, grid).numpy() for k in show]
    vmax = max(m.max() for m in maps + [real_map])
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
    for axi, m, title in zip(ax, [real_map] + maps,
                             ["real: last step change"] + [f"pred +{dt * (k + 1):.1f}s vs last real" for k in show]):
        axi.imshow(last_img); axi.imshow(m, cmap="inferno", alpha=0.6, vmin=0, vmax=vmax,
                                        extent=(0, size, size, 0), interpolation="nearest")
        axi.set_title(title, fontsize=10); axi.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "B_change_heatmap.png"), dpi=120); plt.close()

    # ---------------- C: inside the video, where the real future exists
    if a.test_end is not None:
        need = a.test_end + a.n_tgt * a.stride
        if need > (len(frames) - 1) / fps:
            print(f"[warn] --test_end {a.test_end}: real future only until {(len(frames) - 1) / fps:.2f}s "
                  f"(needs {need:.2f}s) -> lower --test_end or --n_tgt")
        g = forecast(model, frames, fps, a.test_end, a, size, tub, tps, device, with_gt=True)
        jc, cc = cos_steps(g["pred_s"], g["gt_s"]), cos_steps(g["copy_s"], g["gt_s"])
        gt_move = l1_steps(g["gt_s"], g["ctx_s"][-1:].expand_as(g["gt_s"]))
        res["C"] = dict(test_end=a.test_end, cos_jepa_vs_gt=jc, cos_copylast_vs_gt=cc, gt_change_vs_last=gt_move)
        print(f"[test @ {a.test_end}s] cos to real future  V-JEPA {np.mean(jc):.3f} | copy-last {np.mean(cc):.3f}")
        t = dt * np.arange(1, len(jc) + 1)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(t, jc, "o-", c="tab:red", label="V-JEPA prediction")
        ax[0].plot(t, cc, "o-", c="gray", label="copy-last (frozen frame)")
        ax[0].set_xlabel("seconds after context"); ax[0].set_ylabel("cosine to real future latent")
        ax[0].set_title(f"Prediction vs reality (context ends at {a.test_end}s)"); ax[0].legend()
        ax[1].plot(t, gt_move, "o-", c="tab:blue", label="real future vs last context")
        ax[1].plot(t, l1_steps(g["pred_s"], g["ctx_s"][-1:].expand_as(g["pred_s"])), "o-", c="tab:red",
                   label="prediction vs last context")
        ax[1].set_xlabel("seconds after context"); ax[1].set_ylabel("L1 distance"); ax[1].legend()
        ax[1].set_title("Does the prediction move as much as reality?")
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "C_vs_ground_truth.png"), dpi=120); plt.close()

    json.dump(res, open(os.path.join(a.out, "latent_analysis.json"), "w"), indent=1)
    print("done:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
