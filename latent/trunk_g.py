"""Latent trunk at any patch grid (e.g. 224 input -> 16x16 tokens), compiled.

Same design and math as latent/trunk.py + latent/trunk_opt.py (frame attn -> latent WRITE -> latent
3D self-attn -> gated frame READ per block, write/self/read reusing global_blocks[i]'s weights, xy
window + fixed |dz| bias + log-N write scale), with the 37x37 grid / 1408 padding constants made
per-instance: gs x gs patch grid, P = gs^2 tokens, PP = P rounded up to a multiple of 128 (224 ->
P = PP = 256, no pad tokens). The window w is in patch units.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint

import latent.model  # noqa: F401  (dynamo recompile limit)
from latent.model import GRID, fourier
from latent.model64 import N as N64
from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS

BLOCK = 128


def window_mask(n_q, n_k, w, gs, dev):
    """BlockMask over padded gs x gs maps: query (map, y, x) sees key (map', y', x') iff |y-y'| <= w and
    |x-x'| <= w (any map'); pad tokens (index >= gs^2 within a map) see / are seen by nothing."""
    P = gs * gs
    PP = -(-P // BLOCK) * BLOCK
    NB = PP // BLOCK

    def rows(b):
        return (b * BLOCK) // gs, min(b * BLOCK + BLOCK - 1, P - 1) // gs
    loc = [[c for c in range(NB) if rows(c)[1] >= rows(b)[0] - w and rows(c)[0] <= rows(b)[1] + w] for b in range(NB)]
    c = max(len(x) for x in loc)
    idx = torch.zeros(NB, n_k * c, dtype=torch.int64)
    num = torch.zeros(NB, dtype=torch.int32)
    for b, x in enumerate(loc):
        cols = (torch.arange(n_k)[:, None] * NB + torch.tensor(x)[None]).flatten()
        idx[b, :len(cols)] = cols
        num[b] = len(cols)
    idx = F.pad(idx, (0, n_k * NB - idx.shape[1]))
    idx = idx.repeat(n_q, 1).int()[None, None].to(dev).contiguous()
    num = num.repeat(n_q)[None, None].to(dev).contiguous()

    def mask_mod(b, h, q, k):
        q, k = q % PP, k % PP
        ok = (q < P) & (k < P)
        return ok & ((q // gs - k // gs).abs() <= w) & ((q % gs - k % gs).abs() <= w)
    return BlockMask.from_kv_blocks(num, idx, BLOCK_SIZE=BLOCK, mask_mod=mask_mod,
                                    seq_lengths=(n_q * PP, n_k * PP))


def _pad(x, PP):
    """(M, P, C) -> (M*PP, C), zero pad tokens."""
    return F.pad(x, (0, 0, 0, PP - x.shape[1])).reshape(-1, x.shape[-1])


def _unpad(x, m, P, PP):
    return x.view(m, PP, -1)[:, :P]


def _xattn(blk, x, y, pos_x, pos_y, zx, zy, b, mask, scale):
    """blk.attn's projections as cross-attention, queries from x (Nq, C), keys/values from y (Nk, C);
    RoPE as the aggregator; logit (s - b[h, key] |dz|) * scale."""
    a = blk.attn
    H, d = a.num_heads, a.head_dim
    C = H * d
    wq, wk, wv = a.qkv.weight.split(C)
    bq, bk, bv = a.qkv.bias.split(C)

    def split(t):
        return t.view(t.shape[0], H, d).transpose(0, 1)[None]
    v = split(F.linear(y, wv, bv))
    q = a.rope(a.q_norm(split(F.linear(x, wq, bq))).to(v.dtype), pos_x[None]).to(v.dtype)
    k = a.rope(a.k_norm(split(F.linear(y, wk, bk))).to(v.dtype), pos_y[None]).to(v.dtype)

    def score_mod(s, bi, hi, qi, ki):
        return (s - b[hi, ki] * (zx[qi] - zy[ki]).abs()) * scale
    o = flex_attention(q, k, v, score_mod=score_mod, block_mask=mask)
    return a.proj(o[0].transpose(0, 1).reshape(x.shape[0], C))


def _mix(g, gate, tokens, lat, pos_f, pos_l, zf, zl, bw, bl, m_w, m_s, m_r, scale, one,
         ps: int, P: int, PP: int, dt: torch.dtype):
    """After block i's frame attention: write -> MLP -> 3D self -> gated read."""
    n, D = tokens.shape[0], lat.shape[0]
    lat = lat.to(tokens.dtype)
    fp = _pad(g.norm1(tokens[:, ps:]).to(dt), PP)
    lp = _pad(g.norm1(lat).to(dt), PP)
    lat = lat + _unpad(g.ls1(_xattn(g, lp, fp, pos_l, pos_f, zl, zf, bw, m_w, scale)), D, P, PP)
    lat = lat + g.ls2(g.mlp(g.norm2(lat)))
    lp = _pad(g.norm1(lat).to(dt), PP)
    lat = lat + _unpad(g.ls1(_xattn(g, lp, lp, pos_l, pos_l, zl, zl, bl, m_s, one)), D, P, PP)
    lp = _pad(g.norm1(lat).to(dt), PP)
    rd = _unpad(g.ls1(_xattn(g, fp, lp, pos_f, pos_l, zf, zl, bl, m_r, one)).to(dt), n, P, PP)
    return torch.cat([tokens[:, :ps], tokens[:, ps:] + gate.to(tokens.dtype) * rd], 1), lat


_mix_c = torch.compile(_mix, dynamic=True)


class LatentTrunkG(nn.Module):
    def __init__(self, agg, gs, window=3, n_ref=5, chunk=96, compile_frames=True):
        """agg: a loaded CardioStitch Aggregator (its global_blocks become write/self/read); gs: patch grid
        side (img_size // 14). Every block is one checkpoint segment in training."""
        super().__init__()
        self.agg, self.gs, self.w, self.n_ref, self.chunk = agg, gs, window, n_ref, chunk
        self.P = gs * gs
        self.PP = -(-self.P // BLOCK) * BLOCK
        self.mix = agg.global_blocks
        del agg.global_blocks
        H, depth = self.mix[0].attn.num_heads, len(self.mix)
        # |dz| slopes per head, fixed geometric 100 -> 1 (as trunk.py's default)
        self.register_buffer("log_b", torch.linspace(math.log(100.0), math.log(1.0), H).repeat(depth, 1))
        self.gate = nn.Parameter(torch.zeros(depth))
        self.lat0 = nn.Parameter(torch.zeros(1, 1, agg.camera_token.shape[-1]))
        if compile_frames:
            for fb in agg.frame_blocks:
                fb.compile(dynamic=True)

    def _frames(self, fn, x, *args):
        """Per-frame function; eval runs it in chunks of frames (bounds activations at large N)."""
        if self.training and torch.is_grad_enabled():
            return fn(x, *args)
        return torch.cat([fn(x[i:i + self.chunk], *[a[i:i + self.chunk] for a in args])
                          for i in range(0, x.shape[0], self.chunk)])

    def embed(self, images, z_idx, is_ref):
        """images (N, 3, R, R) in [0,1] -> tokens (N, 5+P, C), pos (N, 5+P, 2); patch_embed frozen."""
        agg = self.agg

        def pe(im):
            out = agg.patch_embed((im - agg._resnet_mean[0]) / agg._resnet_std[0])
            return out["x_norm_patchtokens"] if isinstance(out, dict) else out
        with torch.no_grad():
            pt = torch.cat([pe(images[i:i + self.chunk]) for i in range(0, images.shape[0], self.chunk)])
        assert pt.shape[1] == self.P, (pt.shape, self.P)
        n = images.shape[0]
        sel = is_ref.to(agg.camera_token.dtype)[:, None, None]
        cam = agg.camera_token[0, 0][None] * sel + agg.camera_token[0, 1][None] * (1 - sel)
        cam = cam + agg.z_embedder(z_idx.view(n, 1).to(cam.dtype))
        reg = agg.register_token[0, 0][None] * sel + agg.register_token[0, 1][None] * (1 - sel)
        tokens = torch.cat([cam.to(pt.dtype), reg.to(pt.dtype), pt], 1)
        pos = agg.position_getter(n, self.gs, self.gs, device=images.device) + 1
        pos = torch.cat([torch.zeros(n, agg.patch_start_idx, 2, device=images.device, dtype=pos.dtype), pos], 1)
        return tokens, pos

    def forward(self, images, z_idx, is_ref, z_frame, z_plane, K, proj):
        """images (D*K, 3, R, R) plane-major; z_frame (D*K,) / z_plane (D,) physical z_norm; proj(j, tok2048
        (M, P, 2048)) -> (M, P, c). Returns sum_j proj(j, .) (D*K, P, c)."""
        D = z_plane.shape[0]
        n = D * K
        dev = images.device
        P, PP, gs = self.P, self.PP, self.gs
        tokens, pos = self.embed(images, z_idx, is_ref)
        ps = self.agg.patch_start_idx
        grid = pos[0, ps:]
        pos_f, pos_l = _pad(grid[None].expand(n, -1, -1), PP).long(), _pad(grid[None].expand(D, -1, -1), PP).long()
        zf, zl = z_frame.float().repeat_interleave(PP), z_plane.float().repeat_interleave(PP)
        masks = (window_mask(D, n, self.w, gs, dev), window_mask(D, D, self.w, gs, dev), window_mask(n, D, self.w, gs, dev))
        c = (2 * self.w + 1) ** 2
        scale = torch.tensor(math.log(c * K) / math.log(c * self.n_ref), device=dev, dtype=torch.float32)
        self._dt = torch.bfloat16 if torch.is_autocast_enabled("cuda") else torch.float32
        lat = (tokens[:, ps:].view(D, K, P, -1).float().mean(1) + self.lat0).to(self._dt)
        tokens = tokens.to(self._dt)
        acc = torch.zeros((), device=dev)
        ctx = (pos, pos_f, pos_l, zf, zl, masks, scale, list(DPT_INTERMEDIATE_LAYERS), proj)
        for i in range(len(self.mix)):
            if self.training and torch.is_grad_enabled():
                tokens, lat, acc = checkpoint(self._block, tokens, lat, acc, i, ctx, use_reentrant=False)
            else:
                tokens, lat, acc = self._block(tokens, lat, acc, i, ctx)
        return acc

    def _block(self, tokens, lat, acc, i, ctx):
        pos, pos_f, pos_l, zf, zl, (m_w, m_s, m_r), scale, layers, proj = ctx
        fb, g, dt, ps = self.agg.frame_blocks[i], self.mix[i], self._dt, self.agg.patch_start_idx
        tokens = self._frames(lambda t, p: fb(t, pos=p).to(dt), tokens, pos)
        f_out = tokens
        b = self.log_b[i].exp()
        bw = b[:, None].expand(-1, zf.shape[0]).contiguous()
        bl = b[:, None].expand(-1, zl.shape[0]).contiguous()
        tokens, lat = _mix_c(g, self.gate[i], tokens, lat, pos_f, pos_l, zf, zl, bw, bl, m_w, m_s, m_r,
                             scale, torch.ones_like(scale), ps, self.P, self.PP, dt)
        if i in layers:
            j = layers.index(i)
            acc = acc + self._frames(lambda t: proj(j, t), torch.cat([f_out[:, ps:], tokens[:, ps:]], -1))
        return tokens.to(dt), lat.to(dt), acc


def head_kv(head, acc, z_frame, frames, gs):
    """Latent64 kv tokens from the trunk's per-layer projection sum: acc (N, gs^2, dim) -> (N*64^2, dim)."""
    nf = z_frame.shape[0]
    t = acc.view(nf, gs, gs, -1).permute(0, 3, 1, 2)
    t = F.interpolate(t.float(), size=(N64, N64), mode="bilinear", align_corners=False).to(acc.dtype)
    s = head.stem(frames.reshape(nf, 1, GRID, GRID).to(t.dtype))
    t = t + s + head.zemb(fourier(z_frame))[:, :, None, None].to(t.dtype)
    return t.flatten(2).transpose(1, 2).reshape(nf * N64 * N64, -1)
