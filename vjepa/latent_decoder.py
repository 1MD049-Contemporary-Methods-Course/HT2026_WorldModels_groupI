"""
Small latent -> pixel decoder for V-JEPA 2, so latent predictions can be WATCHED as video.

V-JEPA 2 has no decoder (it never reconstructs pixels). We train one here:
  input : one tubelet of encoder tokens  [grid, grid, D]   (layer-normed, like the targets)
  output: the 2 RGB frames of that tubelet [2, 3, S, S]

Training data = sliding windows from the same video, EXCLUDING every window that touches the
frames we are asked to predict (no leakage of the answer into the decoder).
Decoding the GT future latents with this decoder gives an upper bound ("how good can the
decoder be"), so blur in the decoded JEPA prediction can be attributed correctly.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentDecoder(nn.Module):
    def __init__(self, dim, grid, size, tub=2, width=256):
        super().__init__()
        self.grid, self.size, self.tub = grid, size, tub
        n_up = int(round(np.log2(size / grid)))
        assert grid * 2 ** n_up == size, "crop_size must be grid * 2^k"
        layers = [nn.Conv2d(dim, width, 1), nn.GELU()]
        c = width
        for i in range(n_up):
            nc = max(32, c // 2) if i >= 1 else c
            layers += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(c, nc, 3, padding=1), nn.GroupNorm(8, nc), nn.GELU(),
                       nn.Conv2d(nc, nc, 3, padding=1), nn.GELU()]
            c = nc
        layers += [nn.Conv2d(c, 3 * tub, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, tok):  # tok [B, grid*grid, D] -> [B, tub, 3, S, S]
        B = tok.shape[0]
        x = F.layer_norm(tok, tok.shape[-1:])
        x = x.transpose(1, 2).reshape(B, -1, self.grid, self.grid)
        y = torch.sigmoid(self.net(x))
        return y.view(B, self.tub, 3, self.size, self.size)


@torch.no_grad()
def decode(dec, tokens, device):
    """tokens [n_steps*grid*grid, D] -> frames [n_steps*tub, 3, S, S] (cpu)."""
    tps = dec.grid * dec.grid
    t = tokens.view(-1, tps, tokens.shape[-1]).to(device)
    out = torch.cat([dec(t[i:i + 8]) for i in range(0, len(t), 8)])
    return out.flatten(0, 1).float().cpu()


def build_dataset(model, frames_sq, frame_step, win, exclude, encode_fn, device, start_step=4,
                  variants_fn=None):
    """Encode sliding windows of `win` frames (every `frame_step` native frames).
    frames_sq: [N,3,S,S] float in [0,1] (all native frames, already cropped/resized).
    exclude: (lo, hi) native frame indices that must not appear in any window.
    variants_fn(clip) -> list of token tensors for the same pixels (e.g. GT latents AND
    predictor outputs), so the decoder also learns to read predicted latents."""
    toks, pix = [], []
    span = (win - 1) * frame_step
    n_win = 0
    for s in range(0, len(frames_sq) - span, start_step):
        idx = s + frame_step * np.arange(win)
        if idx[-1] >= exclude[0] and idx[0] <= exclude[1]:
            continue
        clip = frames_sq[idx]
        variants = variants_fn(clip) if variants_fn else [encode_fn(model, clip, device)]
        for t in variants:                                     # each [win/tub*tps, D]
            toks.append(t.half())
            pix.append((clip * 255).to(torch.uint8))
        n_win += 1
    return toks, pix, n_win


def _perceptual(device, log):
    """LPIPS (AlexNet) as a training loss; None if its weights can't be loaded (offline)."""
    try:
        import lpips
        f = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for p in f.parameters():
            p.requires_grad_(False)
        return f
    except Exception as e:
        log(f"decoder: perceptual loss unavailable ({type(e).__name__}) -> L1 only")
        return None


def train_decoder(model, frames_sq, frame_step, win, exclude, encode_fn, device, cfg,
                  steps=3000, batch=16, lr=1e-3, cache=None, log=print, variants_fn=None,
                  start_step=4, perceptual=0.0):
    grid, tub = cfg.crop_size // cfg.patch_size, cfg.tubelet_size
    tps = grid * grid
    dec = LatentDecoder(cfg.hidden_size, grid, cfg.crop_size, tub).to(device)
    if cache and os.path.exists(cache):
        dec.load_state_dict(torch.load(cache, map_location=device))
        log(f"decoder: loaded cached weights {cache}")
        return dec.eval()

    # frames_sq may be a list of videos: windows never cross from one video into another
    toks, pix, n_win = [], [], 0
    for k, fs in enumerate(frames_sq if isinstance(frames_sq, (list, tuple)) else [frames_sq]):
        ex = exclude if k == 0 else (-1, -1)   # the exclusion only refers to the first video
        t_, p_, n_ = build_dataset(model, fs, frame_step, win, ex, encode_fn, device,
                                   start_step=start_step, variants_fn=variants_fn)
        toks += t_; pix += p_; n_win += n_
    if n_win == 0:
        raise RuntimeError("no training windows left after excluding the target frames")
    steps_per_win = win // tub
    X = torch.cat([t.view(steps_per_win, tps, -1) for t in toks]); del toks             # [M,tps,D]
    Y = torch.cat([p.view(steps_per_win, tub, 3, *p.shape[-2:]) for p in pix]); del pix
    log(f"decoder: {n_win} windows -> {len(X)} training tubelets"
        f"{' (GT + predictor-output variants)' if variants_fn else ''} "
        f"(excluded frames {exclude[0]}..{exclude[1]})")

    lp = _perceptual(device, log) if perceptual > 0 else None
    if lp is not None:
        log(f"decoder: loss = L1 + {perceptual} x LPIPS")
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    dec.train()
    for it in range(steps):
        b = torch.randint(0, len(X), (batch,))
        x = X[b].to(device).float()
        y = Y[b].to(device).float() / 255
        out = dec(x)
        loss = F.l1_loss(out, y)
        if lp is not None:  # perceptual term -> sharper textures than L1 alone
            o2, y2 = out.flatten(0, 1), y.flatten(0, 1)
            loss = loss + perceptual * lp(o2 * 2 - 1, y2 * 2 - 1).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if it % max(1, steps // 10) == 0 or it == steps - 1:
            log(f"decoder: step {it:5d}/{steps}  loss {loss.item():.4f}")
    dec.eval()
    if cache:
        torch.save(dec.state_dict(), cache)
    return dec
