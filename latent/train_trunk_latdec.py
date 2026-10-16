#!/usr/bin/env python
"""latent/train_trunk_seq (224 latent trunk, consecutive-frame acquisition) with the head decoding the TRUNK
LATENT instead of per-frame tokens (docs/135 §11 item 8).

Before: the Latent64 head read every frame's tokens (cat(frame_out, after_read) at blocks 4/11/17/23) + a conv
stem on every frame's raw pixels, and built its own 64^2 latent from them; the trunk latent only reached the
output through the gated read. Here the head reads ONE token map per PLANE: proj_j(cat(latent at block start,
latent after the block's write/self/read)) summed over j = blocks 4/11/17/23 -> (D, 16^2, 256), upsampled to
64^2, + z embedding. The head's 4 stages then attend over D plane maps (not N*D frame maps). Its log-N scale
is turned off (one map per plane, N-free).

LATDEC_FINE=0 (arm A): nothing else -- the pure design (frames -> trunk latent -> decode).
LATDEC_FINE=1 (arm B): + a per-plane pixel fine path: the head's conv stem on each frame's raw pixels
(D, K, 256, 64, 64); every 64^2 cell of a plane attends over THAT plane's K frames at the same cell (query from
the upsampled trunk-latent map, key from the stem features, softmax over K), the weighted stem features go
through a ZERO-INIT output projection and are added to the plane map. At init B == A.

Frame order / count never enter except through softmax sums: frame-permutation invariant; output size is
independent of N. Blind to t and r as before.

    LATDEC_FINE=0 python -m latent.train_trunk_latdec --arm rand --k-range 2,12 --eval-n 12 --out <dir>
"""
import gc
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import latent.train_trunk_seq  # noqa: F401  (224 trunk + consecutive-frame episodes)
import latent.train_trunk as TT
from latent.model import fourier
from latent.model64 import N as N64
from latent.trunk_g import LatentTrunkG, _mix_c

FINE = os.environ.get("LATDEC_FINE", "0") == "1"


class TrunkLat(LatentTrunkG):
    """LatentTrunkG whose head taps are the per-plane LATENT, not the frame tokens: acc (D, P, c)."""

    def _block(self, tokens, lat, acc, i, ctx):
        pos, pos_f, pos_l, zf, zl, (m_w, m_s, m_r), scale, layers, proj = ctx
        fb, g, dt = self.agg.frame_blocks[i], self.mix[i], self._dt
        tokens = self._frames(lambda t, p: fb(t, pos=p).to(dt), tokens, pos)
        lat_in = lat
        b = self.log_b[i].exp()
        bw = b[:, None].expand(-1, zf.shape[0]).contiguous()
        bl = b[:, None].expand(-1, zl.shape[0]).contiguous()
        tokens, lat = _mix_c(g, self.gate[i], tokens, lat, pos_f, pos_l, zf, zl, bw, bl, m_w, m_s, m_r,
                             scale, torch.ones_like(scale), self.agg.patch_start_idx, self.P, self.PP, dt)
        if i in layers:
            acc = acc + proj(layers.index(i), torch.cat([lat_in.to(dt), lat.to(dt)], -1))
        return tokens.to(dt), lat.to(dt), acc


class Fine(nn.Module):
    """Per-plane pixel path: each 64^2 cell softmax-attends over its own plane's K frames at the same cell."""

    def __init__(self, dim=256):
        super().__init__()
        self.q, self.k = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, t, s):
        """t (D, C, 64, 64) plane maps; s (D, K, C, 64, 64) stem features -> (D, C, 64, 64)."""
        C = t.shape[1]
        q = self.q(t.permute(0, 2, 3, 1))                                         # (D, 64, 64, C)
        sv = s.permute(0, 1, 3, 4, 2)                                             # (D, K, 64, 64, C)
        w = torch.einsum("dyxc,dkyxc->dkyx", q, self.k(sv)) / C ** 0.5
        o = torch.einsum("dkyx,dkyxc->dyxc", w.softmax(1), sv)
        return self.out(o).permute(0, 3, 1, 2)


def head_kv(head, acc, z_plane, frames):
    """acc (D, gs^2, dim) -> (D*64^2, dim) plane maps (+ fine path) for Latent64."""
    D, gs = z_plane.shape[0], int(round(acc.shape[1] ** 0.5))
    t = acc.view(D, gs, gs, -1).permute(0, 3, 1, 2)
    t = F.interpolate(t.float(), size=(N64, N64), mode="bilinear", align_corners=False).to(acc.dtype)
    if FINE:
        K = frames.shape[1]
        s = head.stem(frames.reshape(D * K, 1, *frames.shape[2:]).to(t.dtype)).view(D, K, *t.shape[1:])
        t = t + head.fine(t, s).to(t.dtype)
    t = t + head.zemb(fourier(z_plane))[:, :, None, None].to(t.dtype)
    return t.flatten(2).transpose(1, 2).reshape(D * N64 * N64, -1)


def run_model(trunk, head, images, z_idx, is_ref, z_plane, frames):
    K = frames.shape[1]
    z_frame = z_plane.repeat_interleave(K)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        acc = trunk(images, z_idx, is_ref, z_frame, z_plane, K, proj=lambda j, t: head.proj[j](t))
        kv = head_kv(head, acc, z_plane, frames)
        V, _ = head(None, z_plane, z_plane, frames, kv=kv)
    if not trunk.training and K > 16:
        del acc, kv                                                               # as train_trunk.run_model
        torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
    return V.float(), frames


_build = TT.build


def build(dev, head_ckpt=TT.E1_HEAD, window=3):
    trunk, head, cfg = _build(dev, head_ckpt, window)
    trunk.__class__ = TrunkLat                                                    # no new state
    head.log_n = False                                                            # one map per plane
    if FINE:
        head.fine = Fine(head.dim).to(dev)
    return trunk, head, cfg


TT.build = build
TT.run_model = run_model

if __name__ == "__main__":
    print(f"latdec: FINE={FINE}", flush=True)
    sys.exit(TT.main())
