#!/usr/bin/env python
"""latent/train_trunk_g (224 latent trunk) with a physiological acquisition: per plane K CONSECUTIVE
frames (a random window of the 60-frame real-time stream: 12 frames per beat, frame-wise breathing),
instead of K frames drawn at random. The reference plane shows its own K-frame window, which contains
the target frame f_ref; only that one frame carries the anchor (camera/register index 0) token, the
other K-1 are ordinary frames. Target / GT / loss / val subjects are latent.train's (GT = the
unbreathed volume at f_ref's cardiac position). Blind to t and r: no frame order or time is input.

    python -m latent.train_trunk_seq --arm rand --k-range 2,12 --eval-n 12 --out temp/owned1/e2/<name>
"""
import sys

import numpy as np
import torch

import latent.train_trunk_g  # noqa: F401  (patches train_trunk to the 224 trunk)
from latent import train as L
import latent.train_trunk as TT

_episode = L.oracle_episode
_build_inputs = TT.build_inputs


def seq_episode(sample, resp_cfg, rng, dev, n_frames, k, rand=True, ref_clean=False):
    """latent.train.oracle_episode (bundle, f_ref, gt, heart unchanged) with cand = per-plane windows of k
    consecutive frames; the reference plane's window contains f_ref at slot 'tslot'."""
    ep = _episode(sample, resp_cfg, rng, dev, n_frames, k, rand=True, ref_clean=ref_clean)
    D, ref = ep["cand"].shape[0], ep["ref"]
    f_ref = int(ep["cand"][ref, 0])
    start = rng.integers(0, n_frames - k + 1, size=D)
    start[ref] = rng.integers(max(0, f_ref - k + 1), min(f_ref, n_frames - k) + 1)
    ep["cand"] = start[:, None] + np.arange(k)[None]
    ep["tslot"] = f_ref - int(start[ref])
    assert ep["cand"][ref, ep["tslot"]] == f_ref
    return ep


def build_inputs(b, ep, arm, dev):
    """train_trunk.build_inputs with the anchor token on the target frame only (not the whole reference plane)."""
    images, z_idx, is_ref, z_plane, frames = _build_inputs(b, ep, arm, dev)
    if arm != "gtae":
        K = frames.shape[1]
        is_ref = torch.zeros_like(is_ref)
        is_ref[ep["ref"] * K + ep["tslot"]] = True                               # plane-major (D*K,)
    return images, z_idx, is_ref, z_plane, frames


L.oracle_episode = seq_episode
TT.build_inputs = build_inputs

if __name__ == "__main__":
    sys.exit(TT.main())
