#!/usr/bin/env python
"""Clean decoder for the seq 224 latent trunk (docs/135 §11 item 8, arm C): the output is decoded from the TRUNK
LATENT with a plain CNN -- no head attention, no per-frame re-fusion.

Per plane:
  coarse = Linear(LN(trunk latent after block 23))      (16^2, 1024 -> 256), bilinear-upsampled to 64^2
  fine   = per 64^2 cell, softmax over THIS plane's K frames of the frames' raw-pixel conv features at that cell
           (query from coarse, key from the pixel features; values = the pixel features)
  image  = CNN(LN(coarse + fine))                         64^2 -> 256^2
The pixel conv stem and the CNN decoder are initialised from E1's Latent64 (stem, n_o, res, up); everything
else is new. Frame order / count enter only through softmax sums (permutation invariant, output size N-free).

    python -m latent.train_trunk_clean --arm rand --k-range 2,12 --eval-n 12 --out <dir>
"""
import gc
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import latent.train_trunk_seq  # noqa: F401  (224 trunk + consecutive-frame episodes)
import latent.train_trunk as TT
from latent.model64 import N as N64
from latent.trunk_g import LatentTrunkG, _mix_c


class TrunkFinal(LatentTrunkG):
    """LatentTrunkG that returns the per-plane latent after the last block, (D, P, 1024)."""

    def _block(self, tokens, lat, acc, i, ctx):
        pos, pos_f, pos_l, zf, zl, (m_w, m_s, m_r), scale, _, _ = ctx
        fb, g, dt = self.agg.frame_blocks[i], self.mix[i], self._dt
        tokens = self._frames(lambda t, p: fb(t, pos=p).to(dt), tokens, pos)
        b = self.log_b[i].exp()
        bw = b[:, None].expand(-1, zf.shape[0]).contiguous()
        bl = b[:, None].expand(-1, zl.shape[0]).contiguous()
        tokens, lat = _mix_c(g, self.gate[i], tokens, lat, pos_f, pos_l, zf, zl, bw, bl, m_w, m_s, m_r,
                             scale, torch.ones_like(scale), self.agg.patch_start_idx, self.P, self.PP, dt)
        if i == len(self.mix) - 1:
            acc = lat
        return tokens.to(dt), lat.to(dt), acc


class CleanHead(nn.Module):
    def __init__(self, e1, tok_dim=1024):
        super().__init__()
        dim = e1.dim
        self.proj = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, dim))
        self.q, self.k = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.stem, self.n_o, self.res, self.up = e1.stem, e1.n_o, e1.res, e1.up

    def forward(self, lat, frames):
        """lat (D, gs^2, 1024) trunk latent; frames (D, K, 256, 256) raw input -> (D, 256, 256)."""
        D, K = frames.shape[:2]
        gs = int(round(lat.shape[1] ** 0.5))
        c = self.proj(lat).view(D, gs, gs, -1).permute(0, 3, 1, 2)
        c = F.interpolate(c.float(), size=(N64, N64), mode="bilinear", align_corners=False).to(c.dtype)
        s = self.stem(frames.reshape(D * K, 1, *frames.shape[2:]).to(c.dtype)).view(D, K, -1, N64, N64)
        q = self.q(c.permute(0, 2, 3, 1))                                          # (D, 64, 64, C)
        sv = s.permute(0, 1, 3, 4, 2)                                              # (D, K, 64, 64, C)
        w = torch.einsum("dyxc,dkyxc->dkyx", q, self.k(sv)) / q.shape[-1] ** 0.5
        x = c.permute(0, 2, 3, 1) + torch.einsum("dkyx,dkyxc->dyxc", w.softmax(1), sv)
        x = self.n_o(x).permute(0, 3, 1, 2)
        for blk in self.res:
            x = x + blk(x)
        return self.up(x)[:, 0]


def run_model(trunk, head, images, z_idx, is_ref, z_plane, frames):
    K = frames.shape[1]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lat = trunk(images, z_idx, is_ref, z_plane.repeat_interleave(K), z_plane, K, proj=None)
        V = head(lat, frames)
    if not trunk.training and K > 16:
        del lat                                                                    # as train_trunk.run_model
        torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
    return V.float(), frames


_build = TT.build


def build(dev, head_ckpt=TT.E1_HEAD, window=3):
    trunk, e1, cfg = _build(dev, head_ckpt, window)                                # e1 = Latent64 with E1 weights
    trunk.__class__ = TrunkFinal                                                   # no new state
    return trunk, CleanHead(e1).to(dev), cfg


TT.build = build
TT.run_model = run_model

if __name__ == "__main__":
    sys.exit(TT.main())
