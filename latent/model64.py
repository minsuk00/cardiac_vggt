"""Unified 64x64 shared latent (replaces E1's 37x37 latent + DPT + bolt-on FineLatent).

Per input frame, ONE 64x64 token map = the frozen trunk's patch tokens at the DPT depths (37x37,
projected and bilinearly upsampled) + a tiny conv stem on the frame's native 256 pixels (64x64).
ONE latent per native plane at 64x64, refined by stages of [windowed cross-attention to all frames'
token maps -> windowed 3D self-attention -> MLP]; both attentions use model.Attn (2D RoPE + |dp_xy|^2
bias + learned |dz| bias) restricted to a +-w cell xy window (any z). ONE plain CNN decoder 64 -> 256.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint

from latent.model import GRID, PATCH, TOK_DIM, Attn, fourier

N = 64                       # latent / token-map side; one cell = 4x4 native pixels
BLOCK = 128                  # flex block = 2 grid rows (row-major tokens)


def window_mask(n_q, n_k, w, dev):
    """BlockMask: query cell (plane, y, x) sees key cell (frame, y', x') iff |y-y'|<=w and |x-x'|<=w,
    for every frame. n_q / n_k = number of 64x64 maps on the query / key side; tokens row-major."""
    nb = N * N // BLOCK                                       # blocks per map
    rows = BLOCK // N
    i = torch.arange(nb, device=dev)
    lo = ((i * rows - w).clamp(min=0)) // rows
    hi = ((i * rows + rows - 1 + w).clamp(max=N - 1)) // rows
    c = int((hi - lo + 1).max())
    loc = lo[:, None] + torch.arange(c, device=dev)[None]     # (nb, c) local kv blocks, valid where <= hi
    valid = loc <= hi[:, None]
    idx = (torch.arange(n_k, device=dev)[None, :, None] * nb + loc[:, None, :])   # (nb, n_k, c)
    idx = torch.where(valid[:, None, :], idx, 0)
    order = (~valid[:, None, :]).expand(nb, n_k, c).flatten(1).float().argsort(dim=1, stable=True)
    idx = idx.flatten(1).gather(1, order)                      # valid blocks first
    idx = F.pad(idx, (0, n_k * nb - idx.shape[1]))             # flex wants the last dim = #kv blocks
    num = (valid.sum(1) * n_k).int()
    idx = idx.repeat(n_q, 1).int()[None, None].contiguous()   # (1, 1, n_q*nb, n_k*c)
    num = num.repeat(n_q)[None, None].contiguous()

    def mask_mod(b, h, q, k):
        q, k = q % (N * N), k % (N * N)
        return ((q // N - k // N).abs() <= w) & ((q % N - k % N).abs() <= w)
    return BlockMask.from_kv_blocks(num, idx, BLOCK_SIZE=BLOCK, mask_mod=mask_mod,
                                    seq_lengths=(n_q * N * N, n_k * N * N))


class Stage64(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n_q, self.n_kv, self.n_s, self.n_m = (nn.LayerNorm(dim) for _ in range(4))
        self.cross, self.self_attn = Attn(dim, heads), Attn(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, lat, kv, g_lat, g_kv, m_cross, m_self, scale=None):
        lat = lat + self.cross(self.n_q(lat), self.n_kv(kv), g_lat[0], g_kv[0], g_lat[1], g_kv[1], m_cross, scale)
        x = self.n_s(lat)
        lat = lat + self.self_attn(x, x, g_lat[0], g_lat[0], g_lat[1], g_lat[1], m_self)
        return lat + self.mlp(self.n_m(lat))


class Latent64(nn.Module):
    def __init__(self, dim=256, heads=8, stages=4, window=4, log_n=False, n_ref=5):
        """log_n: scale the write's logits by log(n)/log(n_ref*cells), n = window cells x frames per
        plane, so attention stays as sharp with N frames as with the n_ref seen in training (SSMax)."""
        super().__init__()
        self.w, self.dim, self.log_n, self.n_ref = window, dim, log_n, n_ref
        self.proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(TOK_DIM), nn.Linear(TOK_DIM, dim)) for _ in range(4))
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(), nn.Conv2d(64, dim, 4, 2, 1))
        self.pe = nn.Parameter(torch.randn(N * N, dim) * 0.02)
        self.zemb = nn.Linear(32, dim)
        self.init = nn.Parameter(torch.zeros(1, dim))
        self.stages = nn.ModuleList(Stage64(dim, heads) for _ in range(stages))
        self.n_o = nn.LayerNorm(dim)

        def res():
            return nn.Sequential(nn.GroupNorm(8, dim), nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(dim, dim, 3, padding=1))
        self.res = nn.ModuleList(res() for _ in range(2))
        self.up = nn.Sequential(nn.Conv2d(dim, 128, 3, padding=1), nn.GELU(),
                                nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(128, 64, 3, padding=1), nn.GELU(),
                                nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(64, 32, 3, padding=1), nn.GELU(),
                                nn.Conv2d(32, 1, 3, padding=1))

    def tokens(self, toks, z_frame, frames):
        """-> (N_f*4096, dim) token maps: projected trunk tokens (37 -> 64 bilinear) + conv stem + z."""
        nf = z_frame.shape[0]
        t = sum(p(x) for p, x in zip(self.proj, toks))
        t = t.view(nf, PATCH, PATCH, -1).permute(0, 3, 1, 2)
        t = F.interpolate(t.float(), size=(N, N), mode="bilinear", align_corners=False).to(t.dtype)
        s = self.stem(frames.reshape(nf, 1, GRID, GRID).to(t.dtype))
        t = t + s + self.zemb(fourier(z_frame))[:, :, None, None].to(t.dtype)
        return t.flatten(2).transpose(1, 2).reshape(nf * N * N, -1)

    def forward(self, toks, z_plane, z_frame, frames, kv=None):
        """Same interface as model.LatentDecoder: toks 4 x (N_f, 1369, 2048) frame-major per plane,
        z_plane (D,), z_frame (N_f,), frames (D, K, 256, 256) -> (D, 256, 256) volume, {}.
        kv: the (N_f*4096, dim) token maps already built by self.tokens (toks is then ignored)."""
        D, nf = z_plane.shape[0], z_frame.shape[0]
        scale = None
        if self.log_n:
            c = (2 * self.w + 1) ** 2
            scale = torch.tensor(math.log(c * nf / D) / math.log(c * self.n_ref), device=z_plane.device)
        dev = z_plane.device
        grid = torch.cartesian_prod(*(torch.arange(N, device=dev),) * 2)
        g_lat = (grid.repeat(D, 1), z_plane.repeat_interleave(N * N))
        g_kv = (grid.repeat(nf, 1), z_frame.repeat_interleave(N * N))
        m_cross, m_self = window_mask(D, nf, self.w, dev), window_mask(D, D, self.w, dev)
        ckpt = self.training and torch.is_grad_enabled()
        if kv is None:
            kv = checkpoint(self.tokens, toks, z_frame, frames, use_reentrant=False) if ckpt \
                else self.tokens(toks, z_frame, frames)
        lat = (self.init + self.pe[None] + self.zemb(fourier(z_plane))[:, None]).reshape(D * N * N, -1)
        for st in self.stages:
            args = (lat, kv, g_lat, g_kv, m_cross, m_self, scale)
            lat = checkpoint(st, *args, use_reentrant=False) if ckpt else st(*args)

        def decode(lat):
            x = self.n_o(lat).view(D, N, N, -1).permute(0, 3, 1, 2)
            for blk in self.res:
                x = x + blk(x)
            return self.up(x)[:, 0]
        V = checkpoint(decode, lat, use_reentrant=False) if ckpt else decode(lat)
        return V, {}
