#!/usr/bin/env python
"""docs/142 §11: does ORACLE confidence improve EF / VTC? (frozen R, no training; eval only, labels used only to build
the oracle). latent/eval_vote.py's test protocol (40 af60 / hrv60 bundles, every frame a target, N=60) with R's
confidence replaced by  c' = c - alpha * s,  s = |dphi| (frames to the target phase, from the bundle's own rhythm
pos_per_plane / ref_pos) + noise * std(|dphi|) * N(0,1) per frame (docs/142 §3 calibration: noise 0 / 1 / 2 ->
within-plane rho 1.0 / 0.71 / 0.45, best alpha 4 / 1 / 0.5 on the val probe). Then finalize + nnU-Net EF/VTC as
latent/iter_eval.sh.

    python -m latent.eval_oracle_ef test --noise 0 --alpha 4 --out temp/owned1/iter_eval3/oracle_n0
    python -m latent.eval_oracle_ef finalize --out ...
"""
import argparse
import json
import os
import zlib

import numpy as np
import torch

import latent.eval_vote as EV
import latent.iter_corrector as IC
from latent.splat_v0 import GRID, vote
from latent.train_iter import BASE_R, load_base

T12 = 12.0
CUR = {}
_load_bundle, _inputs = EV.rv.load_bundle, EV.TT.inputs_from_batch


def _rec_bundle(sd, *a, **k):
    CUR["man"] = json.load(open(os.path.join(sd, "manifest.json")))
    CUR["sd"] = sd
    return _load_bundle(sd, *a, **k)


def _rec_inputs(batch, cand, dev):
    CUR["cand"] = np.asarray(cand)
    return _inputs(batch, cand, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "finalize"])
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--max-targets", type=int, default=0)
    a = ap.parse_args()
    EV.NS, a.ref_clean = (60,), False                                # EV.test reads a.ref_clean
    if a.cmd == "finalize":
        return EV.finalize(a)
    EV.rv.load_bundle, EV.TT.inputs_from_batch = _rec_bundle, _rec_inputs
    dev = torch.device("cuda:0")
    trunk, head, cfg = load_base(BASE_R, dev)
    head.eval()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "model_test.json"), "w"))

    @torch.no_grad()
    def pred(images, z_idx, is_ref, z_plane, frames):
        D, K = frames.shape[:2]
        zf = z_plane.repeat_interleave(K)
        zs = float(1.0 / (z_plane[1] - z_plane[0]))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d, c = head(trunk(images, z_idx, is_ref, zf, z_plane, K), images)
        d, c = d.float(), c.float()
        r = CUR["man"]["rhythm"]
        pos = np.asarray(r["pos_per_plane"], dtype=np.float64)                       # (D, F) cardiac position
        cand = CUR["cand"]
        i = int(is_ref.nonzero()[0, 0])
        ref, ts = divmod(i, K)
        target = float(np.asarray(r["ref_pos"], dtype=np.float64)[cand[ref, ts]])
        dd = np.abs(np.take_along_axis(pos, cand, 1) - target) % T12
        s = np.minimum(dd, T12 - dd).reshape(-1)                                      # (D*K,) plane-major
        if a.noise > 0:
            seed = zlib.crc32(f"{CUR['sd']}|{cand[ref, ts]}".encode())
            s = s + a.noise * s.std() * np.random.default_rng(seed).standard_normal(s.shape)
        c = c - a.alpha * torch.as_tensor(s, device=dev, dtype=torch.float32)[:, None, None]
        fr = frames.reshape(D * K, GRID, GRID)
        V, _, cov = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)
        return V, cov

    EV.test(a, pred, cfg, dev)


if __name__ == "__main__":
    main()
