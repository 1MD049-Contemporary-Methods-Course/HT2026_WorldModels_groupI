"""
Decoder-free diagnostics: does a PREDICTED latent carry the right content?

1) Retrieval accuracy (answer key = GT latents of the same time step):
   for each predicted token, find the most similar GT token in that frame.
   - top-1     : it is exactly the right position
   - within-1  : it is the right position or a direct neighbour
   - car recall: for positions that are car in GT, the match is also a car patch
   Similarity = cosine after layer norm AND removing the pool mean (the large component
   that all tokens share, which made plain cosine look high even for mean-fill).

2) Retrieval rendering (no leakage): every predicted token is drawn as the pixel patch of its
   most similar token in an ALLOWED pool (context tokens for future prediction, visible tokens
   for infill). A sharp, decoder-free picture of what the model "thinks" is there.
"""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import rgb_to_hsv


def car_patch_mask(clip, grid, tub, thr=0.3):
    """Orange-car detector -> bool [T/tub, grid, grid] (uses the last frame of each tubelet)."""
    x = clip[tub - 1::tub]
    hsv = rgb_to_hsv(x.permute(0, 2, 3, 1).numpy())
    o = (hsv[..., 0] > 0.02) & (hsv[..., 0] < 0.12) & (hsv[..., 1] > 0.5) & (hsv[..., 2] > 0.35)
    p = x.shape[-1] // grid
    return torch.from_numpy(o.reshape(len(x), grid, p, grid, p).mean((2, 4)) > thr)


def _prep(x, mu):
    return F.normalize(F.layer_norm(x, x.shape[-1:]) - mu, dim=-1)


def retrieval_scores(pred, pos, gt_all, grid, car):
    """pred [M,D] predicted tokens at global positions pos [M]; gt_all [N,D]; car [T,g,g]."""
    tps = grid * grid
    top1 = near = 0
    car_hit = car_n = 0
    for t in pos.div(tps, rounding_mode="floor").unique():
        sel = (pos // tps) == t
        cand = gt_all[t * tps:(t + 1) * tps]
        mu = F.layer_norm(cand, cand.shape[-1:]).mean(0, keepdim=True)
        sim = _prep(pred[sel], mu) @ _prep(cand, mu).T                 # [m, tps]
        nn_ = sim.argmax(1)
        true = pos[sel] - t * tps
        top1 += (nn_ == true).sum().item()
        dr = (nn_ // grid - true // grid).abs(); dc = (nn_ % grid - true % grid).abs()
        near += ((dr <= 1) & (dc <= 1)).sum().item()
        cm = car[t].flatten()
        is_car = cm[true]
        car_n += is_car.sum().item()
        car_hit += (is_car & cm[nn_]).sum().item()
    M = len(pos)
    car_frac = car.float().mean().item()
    return {"top1": top1 / M, "within1": near / M,
            "car_recall": car_hit / car_n if car_n else float("nan"), "car_patches": int(car_n),
            "chance_top1": 1 / tps, "chance_within1": 9 / tps, "chance_car": car_frac}


def retrieval_render(pred, pos, pool, pool_pos, clip, grid, tub, base=None):
    """Draw each predicted token as the pixels of its nearest pool token.
    clip: [T,3,S,S] pixels the pool positions refer to. Returns frames [T,3,S,S]."""
    tps, S = grid * grid, clip.shape[-1]
    p = S // grid
    out = clip.clone() if base is None else base.clone()
    mu = F.layer_norm(pool, pool.shape[-1:]).mean(0, keepdim=True)
    sim = _prep(pred, mu) @ _prep(pool, mu).T
    src = pool_pos[sim.argmax(1)]
    for d, s_ in zip(pos.tolist(), src.tolist()):
        td, rd, cd = d // tps, (d % tps) // grid, d % grid
        ts, rs, cs = s_ // tps, (s_ % tps) // grid, s_ % grid
        for k in range(tub):
            out[td * tub + k, :, rd * p:(rd + 1) * p, cd * p:(cd + 1) * p] = \
                clip[ts * tub + k, :, rs * p:(rs + 1) * p, cs * p:(cs + 1) * p]
    return out
