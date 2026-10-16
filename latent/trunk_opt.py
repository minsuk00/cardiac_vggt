"""Faster latent trunk: latent/trunk.py's LatentTrunk with torch.compile'd blocks, same math.

- frame blocks: Module.compile(dynamic=True) (regional compile: one graph serves all 24 blocks and
  every frame count); state_dict keys unchanged, so checkpoints load either way.
- write / 3D self / read of block i: one compiled function (flex calls + norms, qkv, qk-norm, RoPE,
  LayerScale, MLP, gate fused around them), instead of the eager per-op path whose dtype casts and
  elementwise kernels were ~45% of a step (profile: scratchpad profile_trunk2.txt).
Eval with many frames (> eager_above) keeps trunk.py's chunked eager path (its memory bounds were
measured at N=60, D=20).
"""
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from latent.trunk import LatentTrunk, _pad, _unpad


def _xattn(blk, x, y, pos_x, pos_y, zx, zy, b, mask, scale):
    """trunk.xattn without token chunking (compiled: the fp32 promotions fuse instead of materialising)."""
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


def _mix(g, gate, tokens, lat, pos_f, pos_l, zf, zl, bw, bl, m_w, m_s, m_r, scale, one, ps: int, dt: torch.dtype):
    """trunk.LatentTrunk._block after the frame attention: write -> MLP -> 3D self -> read (gated)."""
    n, D = tokens.shape[0], lat.shape[0]
    lat = lat.to(tokens.dtype)
    fp = _pad(g.norm1(tokens[:, ps:]).to(dt))
    lp = _pad(g.norm1(lat).to(dt))
    lat = lat + _unpad(g.ls1(_xattn(g, lp, fp, pos_l, pos_f, zl, zf, bw, m_w, scale)), D)
    lat = lat + g.ls2(g.mlp(g.norm2(lat)))
    lp = _pad(g.norm1(lat).to(dt))
    lat = lat + _unpad(g.ls1(_xattn(g, lp, lp, pos_l, pos_l, zl, zl, bl, m_s, one)), D)
    lp = _pad(g.norm1(lat).to(dt))
    rd = _unpad(g.ls1(_xattn(g, fp, lp, pos_f, pos_l, zf, zl, bl, m_r, one)).to(dt), n)
    return torch.cat([tokens[:, :ps], tokens[:, ps:] + gate.to(tokens.dtype) * rd], 1), lat


_mix_c = torch.compile(_mix, dynamic=True)


class LatentTrunkOpt(LatentTrunk):
    def __init__(self, agg, eager_above=200, **kw):
        super().__init__(agg, **kw)
        self.eager_above = eager_above
        for fb in self.agg.frame_blocks:
            fb.compile(dynamic=True)

    def _block(self, tokens, lat, pos, pos_f, pos_l, zf, zl, m_w, m_s, m_r, scale, i):
        if not (self.training and torch.is_grad_enabled()) and tokens.shape[0] > self.eager_above:
            return super()._block(tokens, lat, pos, pos_f, pos_l, zf, zl, m_w, m_s, m_r, scale, i)
        fb, g = self.agg.frame_blocks[i], self.mix[i]
        dt = self._dt
        tokens = self._frames(lambda t, p: fb(t, pos=p).to(dt), tokens, pos)
        f_out = tokens
        b = self.log_b[i].exp()
        bw = b[:, None].expand(-1, zf.shape[0]).contiguous()
        bl = b[:, None].expand(-1, zl.shape[0]).contiguous()
        tokens, lat = _mix_c(g, self.gate[i], tokens, lat, pos_f, pos_l, zf.float(), zl.float(), bw, bl,
                             m_w, m_s, m_r, scale.float(), torch.ones_like(scale, dtype=torch.float32),
                             self.agg.patch_start_idx, dt)
        return tokens, lat, f_out
