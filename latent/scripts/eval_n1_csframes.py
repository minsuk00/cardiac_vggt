"""Trunk at N=1 on CardioStitch's exact csval input: per plane the FIRST frame of the K=8 random draw
(as latent/cs_val224.py / ef_eval csval), reference plane = f_ref. Then runs train_trunk_g --eval-ckpt."""
import sys

import latent.train_trunk_g  # noqa: F401
from latent import train as L
import latent.train_trunk as TT

_rc = L.rand_cand
L.rand_cand = lambda D, n_frames, k, rng: _rc(D, n_frames, 8, rng)[:, :1] if k == 1 else _rc(D, n_frames, k, rng)
sys.exit(TT.main())
