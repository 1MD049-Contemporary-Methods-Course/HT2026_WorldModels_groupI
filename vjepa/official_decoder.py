"""Meta's official pixel decoder for V-JEPA 2 ViT-g features (from facebookresearch/jepa-wms).

Checkpoint: vjepa2_vitg_256_INet  (trained by Meta on ImageNet frames, LPIPS + pixel loss)
  https://dl.fbaipublicfiles.com/jepa-wms/vm2m_lpips_vj2vitgnorm_vitldec_dup_256_INet.pth.tar
Architecture copied from jepa-wms app/plan_common/models/decoder.py (same parameter names),
config from configs/vjepa_wm/vm2m/open_source_decs/step2_lpips_vm2m_vjepa2vitgopen_..._norm_bs4_4n.yaml:
  embed_dim 1408 -> decoder ViT-L (1024, depth 12, 16 heads), patch 8, 256x256 output.
Input features: V-JEPA 2 ViT-g tokens, then F.layer_norm (normalize_reps=True).
Output: ImageNet-normalized RGB -> denormalize with ImageNet mean/std.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

URL = "https://dl.fbaipublicfiles.com/jepa-wms/vm2m_lpips_vj2vitgnorm_vitldec_dup_256_INet.pth.tar"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sincos_2d(dim, grid):
    def one(d, pos):
        om = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), om)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gw, gh = np.meshgrid(np.arange(grid, dtype=np.float64), np.arange(grid, dtype=np.float64))  # same order as jepa-wms
    return np.concatenate([one(dim // 2, gh), one(dim // 2, gw)], axis=1)  # [grid*grid, dim]


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn, self.mlp = Attention(dim, heads), MLP(dim, dim * 4)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class OfficialDecoder(nn.Module):
    def __init__(self, embed_dim=1408, dim=1024, depth=12, heads=16, patch=8, img=256):
        super().__init__()
        self.grid, self.patch = img // patch, patch
        self.decoder_embed = nn.Linear(embed_dim, dim)
        self.decoder_pos_embed = nn.Parameter(
            torch.from_numpy(sincos_2d(dim, self.grid)).float().unsqueeze(0), requires_grad=False)
        self.decoder_blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.decoder_norm = nn.LayerNorm(dim, eps=1e-6)
        self.decoder_proj = nn.Linear(dim, patch * patch * 3)
        self.view_tokens = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, feats):
        """feats [B, h, w, D] (one frame each, layer-normed) -> RGB in [0,1], [B,3,256,256]."""
        B, h, w, D = feats.shape
        x = feats
        if (h, w) != (self.grid, self.grid):  # 16x16 V-JEPA grid -> 32x32 decoder grid
            x = F.interpolate(x.permute(0, 3, 1, 2), size=(self.grid, self.grid),
                              mode="bilinear").permute(0, 2, 3, 1)
        x = self.decoder_embed(x.reshape(B, self.grid * self.grid, D))
        x = x + self.decoder_pos_embed + self.view_tokens
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_proj(self.decoder_norm(x))                       # [B, g*g, p*p*3]
        p, g = self.patch, self.grid
        x = x.view(B, g, g, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(B, 3, g * p, g * p)
        return (x.float().cpu() * STD + MEAN).clamp(0, 1)


def load_official_decoder(path_or_url, device, embed_dim=1408):
    dec = OfficialDecoder(embed_dim=embed_dim)
    if path_or_url is not None:
        if path_or_url.startswith("http"):
            ck = torch.hub.load_state_dict_from_url(path_or_url, map_location="cpu")
        else:
            ck = torch.load(path_or_url, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("image_head", ck)) if isinstance(ck, dict) else ck
        sd = {k.replace("module.", ""): v for k, v in sd.items() if k != "decoder_pos_embed"}
        msg = dec.load_state_dict(sd, strict=False)
        missing = [k for k in msg.missing_keys if k != "decoder_pos_embed"]
        print(f"official decoder loaded | missing {missing} | unexpected {msg.unexpected_keys}")
        if missing:
            raise RuntimeError("checkpoint does not match the decoder architecture")
    return dec.to(device).eval()


@torch.no_grad()
def decode_tokens(dec, tokens, grid, device, batch=8):
    """tokens [n_tub*grid*grid, D] (HF V-JEPA 2 output) -> frames [n_tub, 3, 256, 256].
    One image per tubelet (2 video frames); caller repeats it to frame rate."""
    D = tokens.shape[-1]
    t = tokens.view(-1, grid, grid, D)
    t = F.layer_norm(t, (D,))  # normalize_reps=True in Meta's config
    dtype = next(dec.parameters()).dtype
    return torch.cat([dec(t[i:i + batch].to(device, dtype)) for i in range(0, len(t), batch)])
