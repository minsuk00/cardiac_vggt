"""Multi-frame writer (docs/134): reads every candidate frame of every plane and decides, per frame,
WHERE its pixels go (a per-token warp residual on top of its plane's anchor Δ) and HOW MUCH they
count (a score s; the splat weights each pixel by e^s, so the best real pixel wins each voxel).

Per frame, tokens = [1 summary token + 1369 frozen DINO patch tokens], projected to C. Each block:
  1. self-attention within the frame;
  2. attention among the frames of the same plane, summary tokens only (frames compare each other);
  3. cross-attention from every frame token to ALL anchor tokens (final aggregator layer of the
     frozen CardioStitch trunk) — breathing is resolved across many slices (docs/126);
  4. MLP.
Outputs: warp (N, 37, 37, 3) in normalized units = per-frame rigid offset (summary token) + per-token
residual, both zero-init, and score (N,). Non-anchor frames start at IDENTITY (their own scanner
coords): with oracle scores, right-phase frames placed by identity + their true breathing shift beat
the anchors-only volume by +15.3 dB, while starting them from the anchor's Δ LOST 2.7 dB (docs/134).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sincos(x, dim):
    freqs = torch.exp(torch.linspace(0, math.log(64.0), dim // 2, device=x.device))
    a = x[..., None] * freqs * math.pi
    return torch.cat([a.sin(), a.cos()], -1)


class Attn(nn.Module):
    def __init__(self, dim, heads, kv_dim=None):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(kv_dim or dim, 2 * dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, mem=None):
        """x (B, L, C); mem (B, M, Ckv) or None (self-attention)."""
        mem = x if mem is None else mem
        B, L, C = x.shape
        q = self.q(x).view(B, L, self.h, -1).transpose(1, 2)
        k, v = self.kv(mem).view(B, mem.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(B, L, C))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(dim) for _ in range(4))
        self.self_attn = Attn(dim, heads)
        self.frame_attn = Attn(dim, heads)
        self.cross_attn = Attn(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mem, D, K):
        N, L, C = x.shape
        x = x + self.self_attn(self.n1(x))
        s = x[:, 0].view(D, K, C)
        s = s + self.frame_attn(self.n2(s))
        x = torch.cat([s.reshape(N, 1, C), x[:, 1:]], 1)
        # all frames' tokens as ONE query sequence against the shared anchor memory
        x = x + self.cross_attn(self.n3(x).reshape(1, N * L, C), mem).view(N, L, C)
        return x + self.mlp(self.n4(x))


class Writer(nn.Module):
    def __init__(self, dim=192, heads=6, depth=4, tok_dim=1024, mem_dim=2048, grid=37,
                 anchor_score_init=5.0, patch_score=False):
        super().__init__()
        self.dim, self.grid, self.patch_score = dim, grid, patch_score
        if patch_score:
            # per-PATCH score correction on top of the frame score (zero-init): lets the model take
            # PARTS of frames. Off by default so earlier checkpoints load unchanged.
            self.patch_score_head = nn.Linear(dim, 1)
            nn.init.zeros_(self.patch_score_head.weight); nn.init.zeros_(self.patch_score_head.bias)
        self.in_proj = nn.Linear(tok_dim, dim)
        self.in_proj_c = nn.Linear(tok_dim, dim)   # per-plane centred + RMS-scaled tokens (docs/130 fix)
        self.mem_proj = nn.Linear(mem_dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, dim))
        self.summary = nn.Parameter(torch.zeros(1, 1, dim))
        self.anchor_emb = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.out_norm = nn.LayerNorm(dim)
        self.res_head = nn.Linear(dim, 3)
        self.rigid_head = nn.Linear(dim, 3)      # per-frame rigid offset (breathing) from the summary token
        self.score_head = nn.Linear(dim, 1)
        for h in (self.res_head, self.rigid_head, self.score_head):
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        nn.init.normal_(self.pos, std=0.02); nn.init.normal_(self.summary, std=0.02)
        nn.init.normal_(self.anchor_emb, std=0.02)
        # at init the anchor (candidate 0 of each plane) outweighs each other frame by e^5, so
        # with 15 others it carries ~91% of the weight: the writer starts near today's
        # anchors-only reconstruction (at e^3 it started 1.7 dB below it)
        self.anchor_bias = nn.Parameter(torch.tensor(float(anchor_score_init)))

    def forward(self, tok, z_norm, mem, D, K):
        """tok (D*K, 1369, 1024) frozen DINO tokens, candidate 0 of each plane = its anchor;
        z_norm (D*K,) physical z of each frame's plane; mem (M, 2048) anchor tokens.
        -> residual (D*K, 37, 37, 3), score (D*K,)."""
        N = tok.shape[0]
        is_anchor = torch.zeros(D, K, 1, 1, device=tok.device); is_anchor[:, 0] = 1
        is_anchor = is_anchor.view(N, 1, 1)
        zemb = sincos(z_norm.float(), self.dim)[:, None]                          # (N, 1, C)
        # Frames of one plane have nearly identical DINO tokens (static anatomy dominates): without
        # this the per-frame outputs came out IDENTICAL across a plane's frames (measured). Same fix
        # as the docs/130 selector: subtract the plane's mean token over its frames, divide by one
        # RMS per plane, and feed that next to the raw tokens.
        t4 = tok.view(D, K, *tok.shape[1:])
        c = t4 - t4.mean(1, keepdim=True)
        c = c / c.pow(2).mean((1, 2, 3), keepdim=True).sqrt().clamp(min=1e-6)
        x = self.in_proj(tok) + self.in_proj_c(c.view_as(tok)) + self.pos + zemb + is_anchor * self.anchor_emb
        x = torch.cat([self.summary.expand(N, 1, -1) + zemb + is_anchor * self.anchor_emb, x], 1)
        m = self.mem_proj(mem)[None]                                              # (1, M, C)
        for b in self.blocks:
            x = checkpoint(b, x, m, D, K, use_reentrant=False) if self.training else b(x, m, D, K)
        x = self.out_norm(x)
        rigid = self.rigid_head(x[:, 0])                                          # (N, 3) normalized
        res = self.res_head(x[:, 1:]).view(N, self.grid, self.grid, 3) + rigid[:, None, None]
        res = res * (1 - is_anchor.view(N, 1, 1, 1))                              # anchor keeps its Δ
        score = 5 * torch.tanh(self.score_head(x[:, 0])[:, 0] / 5) + self.anchor_bias * is_anchor.view(N)
        if self.patch_score:
            pmap = 5 * torch.tanh(self.patch_score_head(x[:, 1:])[..., 0] / 5).view(N, self.grid, self.grid)
            score = (score, pmap)                     # frame score (N,) + per-patch correction (N, 37, 37)
        return res, score, rigid
