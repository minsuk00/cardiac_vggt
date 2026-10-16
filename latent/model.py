"""E1 shared-latent decoder on a FROZEN CardioStitch trunk.

A D x 37 x 37 latent (one cell per patch-grid position of every native plane) reads the trunk's
patch tokens of ALL input frames at the DPT depths (4, 11, 17, 23): stage j = cross-attention
(latent -> frame tokens of depth j) + 3D self-attention over the whole latent + MLP. Two decoders:
  paint: each stage's latent -> 2048-ch tokens -> the pretrained CardioStitch DPT head, run per
         latent PLANE (S = D) -> channel 0 = intensity, area-resized 518 -> 256;
  copy:  per output pixel of plane z, softmax over that plane's K input frames of
         <q(latent), k(frame token at depth 23)>, scored at 37x37 and bilinearly upsampled to 256,
         then the weighted sum of the frames' REAL native 256 pixels.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from torch.utils.checkpoint import checkpoint

from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS
from vggt.layers.rope import RotaryPositionEmbedding2D

GRID, PATCH, TOK_DIM = 256, 37, 2048


def fourier(z, n=16):
    """z (N,) physical z_norm -> (N, 2n) sinusoidal features."""
    f = torch.pi * (2.0 ** torch.arange(n, device=z.device, dtype=torch.float32))
    a = z.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


_flex = torch.compile(flex_attention, dynamic=False)
# one compile per (Nq, Nk, grad) shape, i.e. per subject D: lift dynamo's default limit of 8, and crash
# rather than silently fall back to the unfused flex (which materialises the full score matrix).
torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.fail_on_recompile_limit_hit = True


class Attn(nn.Module):
    """Multi-head attention with positional addressing: 2D RoPE on the 37x37 patch grid (as VGGT's
    attention) + a per-head distance bias  -g_h * |dp_xy|^2 (patch units, FIXED) - b_h * |dz| (z_norm,
    LEARNED), added to the logits in fp32 inside flex_attention (no bias matrix is materialised). Slopes
    start ALiBi-style, spread geometrically over heads from local to near-global, so locality exists at
    init. g is fixed because a learned captured slope costs ~3x the attention time (measured: 0.85 vs
    0.30 s per D=21 cross-attention fwd+bwd); the heads already span 1 -> 1e-3."""

    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.rope = RotaryPositionEmbedding2D(frequency=100.0)
        self.register_buffer("g", torch.logspace(0, -3, heads))
        self.log_b = nn.Parameter(torch.linspace(math.log(100.0), math.log(1.0), heads))

    def forward(self, x, y, pos_x, pos_y, z_x, z_y, mask=None, scale=None):
        """x (Nq, C) queries, y (Nk, C) keys/values; pos_* (N, 2) long (row, col) patch index;
        z_* (N,) physical z_norm; mask: optional flex BlockMask (e.g. a local xy window);
        scale: optional 0-d tensor multiplying the whole logit (log-N scaling) -> (Nq, C)."""
        def split(t):
            return t.view(t.shape[0], self.h, -1).transpose(0, 1)[None]          # (1, h, N, d)
        q = self.rope(split(self.q(x)), pos_x[None])
        k = self.rope(split(self.k(y)), pos_y[None])
        v = split(self.v(y))
        q, k = q.to(v.dtype), k.to(v.dtype)
        # per-(head, key) copies of the learned slope: the backward then scatters into Nk slots instead
        # of h, which is ~25x faster than indexing the (h,) parameter directly (measured).
        g = self.g
        b = self.log_b.exp()[:, None].expand(self.h, y.shape[0]).contiguous()
        px, py, zx, zy = pos_x.float(), pos_y.float(), z_x.float(), z_y.float()

        def score_mod(s, bi, hi, qi, ki):
            d2 = (px[qi, 0] - py[ki, 0]) ** 2 + (px[qi, 1] - py[ki, 1]) ** 2
            return s - g[hi] * d2 - b[hi, ki] * (zx[qi] - zy[ki]).abs()
        if scale is not None:
            sc, base = scale.float(), score_mod

            def score_mod(s, bi, hi, qi, ki):
                return base(s, bi, hi, qi, ki) * sc
        o = _flex(q, k, v, score_mod=score_mod, block_mask=mask)
        return self.o(o[0].transpose(0, 1).reshape(x.shape[0], -1))


class Stage(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.inp = nn.Linear(TOK_DIM, dim)
        self.n_q, self.n_kv, self.n_s, self.n_m, self.n_o = (nn.LayerNorm(dim) for _ in range(5))
        self.cross, self.self_attn = Attn(dim, heads), Attn(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.out = nn.Linear(dim, TOK_DIM)

    def forward(self, lat, tok, kv_pos, lat_pos, g_lat, g_kv):
        """g_lat / g_kv = (pos (N, 2), z (N,)) geometry of the latent / frame tokens."""
        kv = self.inp(tok) + kv_pos
        lat = lat + self.cross(self.n_q(lat), self.n_kv(kv), g_lat[0], g_kv[0], g_lat[1], g_kv[1])
        x = self.n_s(lat) + lat_pos
        lat = lat + self.self_attn(x, x, g_lat[0], g_lat[0], g_lat[1], g_lat[1])
        lat = lat + self.mlp(self.n_m(lat))
        return lat, self.out(self.n_o(lat))


class FineLatent(nn.Module):
    """Shallow detail path (DINO-Tok's shallow branch / DINO-SAE's conv stem): a conv stem turns every
    input frame's native 256 pixels into C-ch features at 64x64; a per-plane 64x64 latent, queried from the
    coarse latent, WRITES them by attention over all frames at the same pixel (content keys + learned
    -b*|dz| bias), then mixes in-plane with residual convs. The decoder head reads it via pixel-shuffle
    and adds a zero-init residual to the DPT intensity (so at init the output == the coarse-only decoder)."""

    def __init__(self, dim, c=64):
        super().__init__()
        self.c = c
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(), nn.Conv2d(64, c, 4, 2, 1))
        self.q0 = nn.Linear(dim, c)
        self.zemb = nn.Linear(32, c)
        self.q, self.k, self.v, self.o = (nn.Conv2d(c, c, 1) for _ in range(4))
        self.log_b = nn.Parameter(torch.tensor(math.log(30.0)))
        self.mix = nn.ModuleList(nn.Sequential(nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
                                               nn.Conv2d(c, c, 3, padding=1)) for _ in range(2))
        self.up = nn.Sequential(nn.Conv2d(c, 16 * 16, 1), nn.PixelShuffle(4))           # 64 -> 256, 16 ch
        self.head = nn.Sequential(nn.Conv2d(17, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, lat, V, z_plane, z_frame, frames):
        """lat (D*P, dim) final coarse latent, V (D, 256, 256) coarse intensity, frames (D, K, 256, 256)."""
        D = V.shape[0]
        s = self.stem(frames.reshape(-1, 1, GRID, GRID).to(V.dtype))                   # (N_f, c, 64, 64)
        n = s.shape[-1]
        q0 = self.q0(lat).view(D, PATCH, PATCH, self.c).permute(0, 3, 1, 2)
        q0 = F.interpolate(q0, size=(n, n), mode="bilinear", align_corners=False)
        q0 = q0 + self.zemb(fourier(z_plane))[:, :, None, None]
        logit = torch.einsum("dcp,fcp->dfp", self.q(q0).flatten(2), self.k(s).flatten(2)).float()
        logit = logit / math.sqrt(self.c) - self.log_b.exp() * (z_plane[:, None] - z_frame[None]).abs()[..., None]
        w = logit.softmax(1).to(s.dtype)                                               # over all frames
        x = q0 + self.o(torch.einsum("dfp,fcp->dcp", w, self.v(s).flatten(2)).view(D, self.c, n, n))
        for blk in self.mix:
            x = x + blk(x)
        return V + self.head(torch.cat([V[:, None], self.up(x)], 1))[:, 0]


class LatentDecoder(nn.Module):
    def __init__(self, dpt_head, mode="paint", dim=1024, heads=16, key_dim=256, fine=False):
        super().__init__()
        assert mode in ("paint", "copy")
        self.mode = mode
        self.fine = FineLatent(dim) if fine else None
        self.pe2d = nn.Parameter(torch.randn(PATCH * PATCH, dim) * 0.02)
        self.zemb = nn.Linear(32, dim)
        self.init = nn.Parameter(torch.zeros(1, dim))
        self.stages = nn.ModuleList(Stage(dim, heads) for _ in DPT_INTERMEDIATE_LAYERS)
        if mode == "paint":
            self.dpt = copy.deepcopy(dpt_head).float().requires_grad_(True)
        else:
            self.n_c = nn.LayerNorm(dim)
            self.cq = nn.Linear(dim, key_dim)
            self.ck = nn.Linear(TOK_DIM, key_dim)
            self.key_dim = key_dim

    def forward(self, toks, z_plane, z_frame, frames):
        """toks: list of 4 tensors (N_f, 1369, 2048), the trunk's patch tokens at DPT_INTERMEDIATE_LAYERS
        for N_f = D*K input frames, frame-major per plane (frame i belongs to plane i // K).
        z_plane (D,), z_frame (N_f,): physical z_norm. frames (D, K, 256, 256): native input pixels.
        -> (D, 256, 256) volume, plus aux dict."""
        D = z_plane.shape[0]
        P = PATCH * PATCH
        lat_pos = (self.pe2d[None] + self.zemb(fourier(z_plane))[:, None]).reshape(D * P, -1)
        kv_pos = (self.pe2d[None] + self.zemb(fourier(z_frame))[:, None]).reshape(-1, lat_pos.shape[-1])
        lat = self.init + lat_pos
        grid = torch.cartesian_prod(*(torch.arange(PATCH, device=lat.device),) * 2)     # (P, 2) row, col
        g_lat = (grid.repeat(D, 1), z_plane.repeat_interleave(P))
        g_kv = (grid.repeat(z_frame.shape[0], 1), z_frame.repeat_interleave(P))
        ckpt = self.training and torch.is_grad_enabled()       # activation checkpointing (memory)
        outs = []
        for st, t in zip(self.stages, toks):
            args = (lat, t.reshape(-1, TOK_DIM), kv_pos, lat_pos, g_lat, g_kv)
            lat, o = checkpoint(st, *args, use_reentrant=False) if ckpt else st(*args)
            outs.append(o.view(1, D, P, TOK_DIM))
        if self.mode == "paint":
            def paint(*outs):
                lst = [None] * (max(DPT_INTERMEDIATE_LAYERS) + 1)
                for i, o in zip(DPT_INTERMEDIATE_LAYERS, outs):
                    lst[i] = o.float()
                dummy = torch.zeros(1, D, 3, 518, 518, device=lat.device)
                with torch.amp.autocast("cuda", enabled=False):
                    pred, _ = self.dpt(lst, images=dummy, patch_start_idx=0)
                return F.interpolate(pred[0, ..., 0][:, None], size=(GRID, GRID), mode="area")[:, 0]
            V = checkpoint(paint, *outs, use_reentrant=False) if ckpt else paint(*outs)
            if self.fine is not None:
                args = (lat, V, z_plane, z_frame, frames)
                V = checkpoint(self.fine, *args, use_reentrant=False) if ckpt else self.fine(*args)
            return V, {}
        K = frames.shape[1]
        q = self.cq(self.n_c(lat)).view(D, 1, PATCH, PATCH, -1)
        k = self.ck(toks[-1]).view(D, K, PATCH, PATCH, -1)
        logit = (q * k).sum(-1).float() / math.sqrt(self.key_dim)                    # (D, K, 37, 37)
        logit = F.interpolate(logit, size=(GRID, GRID), mode="bilinear", align_corners=True)
        w = logit.softmax(1)
        return (w * frames.float()).sum(1), {"w": w}
