"""Latent trunk (target design): CardioStitch's aggregator with ALL global attention removed.

Input: N = D*K frames (K per native plane, plane-major), each a 518 image at a known z; the
reference plane's frames carry the anchor (index-0) camera/register tokens. Per block i:
  1. frame attention          frame_blocks[i], per frame (pretrained, unchanged)
  2. latent WRITE             per-plane latent (D x 37^2 x 1024) cross-attends the patch tokens of
                              ALL N frames: +-w patch xy window, any z, learned -b_h|dz| bias, logit
                              x log(c K)/log(c n_ref) (log-N), then the block's MLP
  3. latent 3D self-attn      latent -> latent, same window and |dz| bias
  4. frame READ               frames' patch tokens cross-attend the latent, residual x gate_i (0 at init)
Write, self-attn and read all reuse global_blocks[i]'s weights (norm1 / qkv / q,k-norm / RoPE /
proj / ls1; the write also its MLP): a global block is attention over all tokens of all frames, and
these three are that attention factored through the latent, so the trunk keeps the checkpoint's
parameter count while cost becomes linear in N. Latent init = mean of each plane's K frames' patch
tokens + a learned offset. The DPT-depth outputs keep the 2048-d (frame || mixed) layout, so the
E1 Latent64 head's per-layer projections plug in unchanged; they are applied per layer and
summed on the fly (never stacking 4 x (N, 1369, 2048), ~27 GB at N=60, D=20).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint

import latent.model  # noqa: F401  (sets the dynamo recompile limit / fail-on-limit used below)

# dynamic shapes: one compile serves every (D, K); a static compile per shape would need ~370 recompiles
# over training (write/read per (D, K)), past the 256 limit latent.model sets (and fails on). Measured on
# window_mask37 + the |dz| score_mod + scale: outputs and dq bit-identical to the static compile.
_flex = torch.compile(flex_attention, dynamic=True)
from latent.model64 import N as N64
from latent.model import GRID, PATCH, fourier
from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS
from vggt.models.aggregator import slice_expand_and_flatten

P = PATCH * PATCH            # 1369 patch tokens per map
PP = 1408                    # padded to 11 x 128 so a flex block never straddles two maps
BLOCK = 128
NB = PP // BLOCK


def _row_range(b):
    lo = (b * BLOCK) // PATCH
    hi = min(b * BLOCK + BLOCK - 1, P - 1) // PATCH
    return lo, hi


def window_mask37(n_q, n_k, w, dev):
    """BlockMask over padded 37x37 maps: query (map, y, x) sees key (map', y', x') iff
    |y-y'| <= w and |x-x'| <= w (any map'); pad tokens (index >= 1369 within a map) see / are seen by nothing."""
    loc = []
    for b in range(NB):
        lo, hi = _row_range(b)
        loc.append([c for c in range(NB) if _row_range(c)[1] >= lo - w and _row_range(c)[0] <= hi + w])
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
        return ok & ((q // PATCH - k // PATCH).abs() <= w) & ((q % PATCH - k % PATCH).abs() <= w)
    return BlockMask.from_kv_blocks(num, idx, BLOCK_SIZE=BLOCK, mask_mod=mask_mod,
                                    seq_lengths=(n_q * PP, n_k * PP))


def _pad(x):
    """(M, 1369, C) -> (M*1408, C), zero pad tokens."""
    return F.pad(x, (0, 0, 0, PP - P)).reshape(-1, x.shape[-1])


def _unpad(x, m):
    return x.view(m, PP, -1)[:, :P]


def xattn(blk, x, y, pos_x, pos_y, z_x, z_y, b, mask, scale=None):
    """blk.attn's projections as cross-attention: queries from x (Nq, C), keys/values from y (Nk, C)
    (both already normed, padded layout); RoPE on (row, col)+1 like the aggregator; logit
    - b[h, key] |dz| (b pre-expanded per key: fast backward, as model.Attn), x scale (log-N)."""
    a = blk.attn
    H, d = a.num_heads, a.head_dim
    C = H * d
    wq, wk, wv = a.qkv.weight.split(C)
    bq, bk, bv = a.qkv.bias.split(C)

    def split(t):
        return t.view(t.shape[0], H, d).transpose(0, 1)[None]
    def norm_rope(fn, t, pos, step=1 << 18):
        """qk-norm + RoPE per token chunk, back to t's dtype: both promote to fp32 under autocast
        (6.5 GB per copy for the write's keys at N=1200)."""
        return torch.cat([a.rope(fn(t[:, :, i:i + step]).to(t.dtype), pos[None, i:i + step]).to(t.dtype)
                          for i in range(0, t.shape[2], step)], 2)
    v = split(F.linear(y, wv, bv))
    q = norm_rope(a.q_norm, split(F.linear(x, wq, bq)), pos_x)
    k = norm_rope(a.k_norm, split(F.linear(y, wk, bk)), pos_y)
    zx, zy = z_x.float(), z_y.float()

    def score_mod(s, bi, hi, qi, ki):
        return s - b[hi, ki] * (zx[qi] - zy[ki]).abs()
    if scale is not None:
        sc, base = scale.float(), score_mod

        def score_mod(s, bi, hi, qi, ki):
            return base(s, bi, hi, qi, ki) * sc
    o = _flex(q, k, v, score_mod=score_mod, block_mask=mask)
    return a.proj(o[0].transpose(0, 1).reshape(x.shape[0], C))


class LatentTrunk(nn.Module):
    def __init__(self, agg, window=3, n_ref=5, chunk=96, seg=1, chunk_train=32, learn_dz=False, direct_max=0):
        """agg: a loaded CardioStitch Aggregator; its global_blocks become the write/self/read
        weights (moved here, so they are not registered twice). seg: blocks per checkpoint segment."""
        super().__init__()
        self.agg, self.w, self.n_ref, self.chunk, self.seg, self.chunk_train = agg, window, n_ref, chunk, seg, chunk_train
        self.direct_max = direct_max                         # <= this many frames: no inner chunk checkpoint
        self.mix = agg.global_blocks
        del agg.global_blocks
        H = self.mix[0].attn.num_heads
        depth = len(self.mix)
        # |dz| slopes per head, geometric 100 -> 1 (local -> near-global in z). FIXED unless learn_dz: a
        # learned captured slope makes flex's backward the step's largest cost (measured 33% of a step).
        lb = torch.linspace(math.log(100.0), math.log(1.0), H).repeat(depth, 1)
        if learn_dz:
            self.log_b = nn.Parameter(lb)
        else:
            self.register_buffer("log_b", lb)
        self.gate = nn.Parameter(torch.zeros(depth))
        self.lat0 = nn.Parameter(torch.zeros(1, 1, agg.camera_token.shape[-1]))

    def _frames(self, fn, x, *args):
        """Apply a per-frame function in chunks of frames: eval bounds the MLP activations at N=60;
        training checkpoints each chunk of chunk_train frames, so a block's backward recompute holds
        one chunk's activations, not all D*K frames' (measured OOM at D=10, K=8 without it)."""
        if self.training and torch.is_grad_enabled():
            if x.shape[0] <= self.direct_max:                # small steps: no inner recompute
                return fn(x, *args)
            c = self.chunk_train
            return torch.cat([checkpoint(fn, x[i:i + c], *[a[i:i + c] for a in args], use_reentrant=False)
                              for i in range(0, x.shape[0], c)])
        return torch.cat([fn(x[i:i + self.chunk], *[a[i:i + self.chunk] for a in args])
                          for i in range(0, x.shape[0], self.chunk)])

    def embed(self, images, z_idx, is_ref):
        """images (N, 3, 518, 518) in [0,1]; z_idx (N,) the aggregator's z_indices; is_ref (N,) bool
        -> tokens (N, 5+1369, C), pos (N, 5+1369, 2). patch_embed is frozen (no grad)."""
        agg = self.agg

        def pe(im):
            out = agg.patch_embed((im - agg._resnet_mean[0]) / agg._resnet_std[0])
            return out["x_norm_patchtokens"] if isinstance(out, dict) else out
        with torch.no_grad():
            pt = torch.cat([pe(images[i:i + self.chunk]) for i in range(0, images.shape[0], self.chunk)])
        n = images.shape[0]
        sel = is_ref.to(agg.camera_token.dtype)[:, None, None]
        cam = agg.camera_token[0, 0][None] * sel + agg.camera_token[0, 1][None] * (1 - sel)
        cam = cam + agg.z_embedder(z_idx.view(n, 1).to(cam.dtype))
        reg = agg.register_token[0, 0][None] * sel + agg.register_token[0, 1][None] * (1 - sel)
        tokens = torch.cat([cam.to(pt.dtype), reg.to(pt.dtype), pt], 1)
        pos = agg.position_getter(n, PATCH, PATCH, device=images.device) + 1
        pos = torch.cat([torch.zeros(n, agg.patch_start_idx, 2, device=images.device, dtype=pos.dtype), pos], 1)
        return tokens, pos

    def forward(self, images, z_idx, is_ref, z_frame, z_plane, K, proj):
        """images (D*K, 3, 518, 518) plane-major; z_frame (D*K,) / z_plane (D,) physical z_norm for the
        |dz| bias; proj(j, tok2048 (M, 1369, 2048)) -> (M, 1369, c): the head's projection of DPT layer j.
        Returns sum_j proj(j, .) (D*K, 1369, c)."""
        D = z_plane.shape[0]
        n = D * K
        dev = images.device
        tokens, pos = self.embed(images, z_idx, is_ref)
        ps = self.agg.patch_start_idx
        grid = pos[0, ps:]                                                         # (1369, 2)
        pos_f, pos_l = _pad(grid[None].expand(n, -1, -1)).long(), _pad(grid[None].expand(D, -1, -1)).long()
        zf, zl = z_frame.repeat_interleave(PP), z_plane.repeat_interleave(PP)
        m_w, m_s, m_r = (window_mask37(D, n, self.w, dev), window_mask37(D, D, self.w, dev),
                         window_mask37(n, D, self.w, dev))
        c = (2 * self.w + 1) ** 2
        scale = torch.tensor(math.log(c * K) / math.log(c * self.n_ref), device=dev)
        # bf16 between blocks under autocast: 24 stored block inputs at N=160 would be 22 GB in fp32
        self._dt = torch.bfloat16 if torch.is_autocast_enabled("cuda") else torch.float32
        lat = (tokens[:, ps:].view(D, K, P, -1).float().mean(1) + self.lat0).to(self._dt)          # (D, 1369, C)
        tokens = tokens.to(self._dt)
        acc = torch.zeros((), device=dev)
        ckpt = self.training and torch.is_grad_enabled()
        layers = list(DPT_INTERMEDIATE_LAYERS)
        ctx = (pos, pos_f, pos_l, zf, zl, m_w, m_s, m_r, scale, layers, proj)
        for i0 in range(0, len(self.mix), self.seg):
            if ckpt:
                tokens, lat, acc = checkpoint(self._segment, tokens, lat, acc, i0, ctx, use_reentrant=False)
            else:
                tokens, lat, acc = self._segment(tokens, lat, acc, i0, ctx)
        return acc

    def _segment(self, tokens, lat, acc, i0, ctx):
        """Blocks i0 .. i0+seg-1 (one checkpoint segment) + their DPT-layer projections into acc."""
        pos, pos_f, pos_l, zf, zl, m_w, m_s, m_r, scale, layers, proj = ctx
        ps = self.agg.patch_start_idx
        for i in range(i0, min(i0 + self.seg, len(self.mix))):
            tokens, lat, f_out = self._block(tokens, lat, pos, pos_f, pos_l, zf, zl, m_w, m_s, m_r, scale, i)
            if i in layers:
                j = layers.index(i)
                t2 = torch.cat([f_out[:, ps:], tokens[:, ps:]], -1)
                acc = acc + self._frames(lambda t: proj(j, t), t2)
            tokens, lat = tokens.to(self._dt), lat.to(self._dt)
        return tokens, lat, acc

    def _block(self, tokens, lat, pos, pos_f, pos_l, zf, zl, m_w, m_s, m_r, scale, i):
        fb, g = self.agg.frame_blocks[i], self.mix[i]
        ps = self.agg.patch_start_idx
        dt = self._dt                       # fp32 under autocast (LayerScale/LayerNorm promote): 6-7 GB per copy at N=1200
        tokens = self._frames(lambda t, p: fb(t, pos=p).to(dt), tokens, pos)
        f_out = tokens
        n, D = tokens.shape[0], lat.shape[0]
        b = self.log_b[i].exp()
        lat = lat.to(tokens.dtype)
        fp = _pad(g.norm1(tokens[:, ps:]).to(dt))
        lp = _pad(g.norm1(lat).to(dt))
        bw = b[:, None].expand(-1, n * PP).contiguous()
        lat = lat + _unpad(g.ls1(xattn(g, lp, fp, pos_l, pos_f, zl, zf, bw, m_w, scale)), D)       # write
        lat = lat + g.ls2(g.mlp(g.norm2(lat)))
        lp = _pad(g.norm1(lat).to(dt))
        bl = b[:, None].expand(-1, D * PP).contiguous()
        lat = lat + _unpad(g.ls1(xattn(g, lp, lp, pos_l, pos_l, zl, zl, bl, m_s)), D)              # 3D self
        lp = _pad(g.norm1(lat).to(dt))
        if self.training and torch.is_grad_enabled():                                              # read
            rd = _unpad(g.ls1(xattn(g, fp, lp, pos_f, pos_l, zf, zl, bl, m_r)).to(dt), n)
        else:                                       # eval: query frames in chunks (N=1200 would hold ~10 GB of q/out)
            rd = []
            for s in range(0, n, self.chunk):
                c = min(self.chunk, n - s)
                sl = slice(s * PP, (s + c) * PP)
                m = window_mask37(c, D, self.w, tokens.device)
                rd.append(_unpad(g.ls1(xattn(g, fp[sl], lp, pos_f[sl], pos_l, zf[sl], zl, bl, m)).to(dt), c))
            rd = torch.cat(rd)
        tokens = torch.cat([tokens[:, :ps], tokens[:, ps:] + self.gate[i].to(tokens.dtype) * rd], 1)
        return tokens, lat, f_out


def head_kv(head, acc, z_frame, frames):
    """Latent64.tokens after its per-layer projection sum: acc (N, 1369, dim) -> (N*4096, dim)."""
    nf = z_frame.shape[0]
    t = acc.view(nf, PATCH, PATCH, -1).permute(0, 3, 1, 2)
    t = F.interpolate(t.float(), size=(N64, N64), mode="bilinear", align_corners=False).to(acc.dtype)
    s = head.stem(frames.reshape(nf, 1, GRID, GRID).to(t.dtype))
    t = t + s + head.zemb(fourier(z_frame))[:, :, None, None].to(t.dtype)
    return t.flatten(2).transpose(1, 2).reshape(nf * N64 * N64, -1)
