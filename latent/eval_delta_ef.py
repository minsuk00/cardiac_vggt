#!/usr/bin/env python
"""docs/142 §15 Stage A/B (goal 6): EF / VTC of Delta (placement) correction on the test protocol of
latent/eval_oracle_ef.py (40 af60 / hrv60 bundles, every frame a target, N=60, frozen R). Confidence = R's c, or the
rho0.71 oracle anchor (--noise 1 --alpha 1: identical c to temp/owned1/iter_eval3/oracle_n1 = the ZERO arm there).
Delta' = Delta_R + CAP * tanh(up(phi) / CAP), PASSES detached Adam passes on the vote-weighted heart-masked mean
|I_f - Y(p_f(Delta'))| exactly as latent/scripts/probe_delta.py (same G / CAP / PASSES; lr from its tune.json):
  --arm oracle : Y = the GT target volume      --arm self : Y = the current full vote      --passes 0 : ZERO
Heart mask for the loss = mask_heart_pad10 & content (the eval's own ROI). Labels / GT only build the ORACLE residual.

    python -m latent.eval_delta_ef test --arm oracle --noise 1 --alpha 1 --lr 0.2 --out temp/owned1/iter2/delta_ef/oracleD_n1
    python -m latent.eval_delta_ef finalize --out ...
"""
import argparse
import json
import os
import zlib

import numpy as np
import torch
import torch.nn.functional as F

import latent.eval_vote as EV
import latent.iter_corrector as IC
from latent.splat_v0 import GRID, vote
from latent.train_iter import BASE_R, load_base
from vggt.utils.splat import sample_volume

T12, G, CAP = 12.0, 32, 6.0
CUR = {}
_load_bundle, _inputs = EV.rv.load_bundle, EV.TT.inputs_from_batch


def _rec_bundle(sd, F_, kind, *a, **k):
    out = _load_bundle(sd, F_, kind, *a, **k)
    CUR["man"] = json.load(open(os.path.join(sd, "manifest.json")))
    CUR["sd"] = sd
    if kind == "gt":
        CUR["gt"] = out
        man = CUR["man"]
        D, dz = int(man["D"]), float(man["dz_mm"])
        aff, shp = np.diag([EV.rv.INPLANE_MM, EV.rv.INPLANE_MM, dz, 1.0]), (256, 256, D)
        content = EV.P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        heart = EV.P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        CUR["heart"] = heart & content
    return out


def _rec_inputs(batch, cand, dev):
    CUR["cand"] = np.asarray(cand)
    return _inputs(batch, cand, dev)


def refine(arm, lr, passes, fr, zf, zs, D, d0, c, gt, heart):
    """probe_delta.run_arm's update (same objective / parametrisation); returns the refined Delta."""
    if passes == 0:
        return d0
    n, S = fr.shape[0], fr.shape[-1]
    K = n // D
    MM = torch.tensor(IC.MM_PER_NORM, device=fr.device)
    hfr = heart.float().repeat_interleave(K, 0)
    phi = torch.zeros(n, 3, G, G, device=fr.device, requires_grad=True)
    opt = torch.optim.Adam([phi], lr=lr)
    w, fov = IC.vote_weights(fr, c, D)
    m = (w * fov * hfr).detach()
    msum = m.sum().clamp(min=1e-6)

    def delta(p):
        up = F.interpolate(p, size=S, mode="bicubic", align_corners=True)
        return d0 + (CAP * torch.tanh(up / CAP)).permute(0, 2, 3, 1) / MM

    V = None
    for _ in range(passes):
        with torch.no_grad():
            if arm == "self":
                V = vote(fr, zf, delta(phi), c, zs, D, chunk=IC.VOTE_CHUNK)[0]
        with torch.enable_grad():
            d = delta(phi)
            Y = gt if arm == "oracle" else V
            y = sample_volume(Y[None], IC.landing(zf, d).reshape(1, -1, 3), zs).view_as(fr)
            loss = ((fr - y).abs() * m).sum() / msum
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return delta(phi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "finalize"])
    ap.add_argument("--arm", choices=["oracle", "self"], default="oracle")
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0, help="0 = R's own c")
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--max-targets", type=int, default=0)
    a = ap.parse_args()
    EV.NS, a.ref_clean = (60,), False                                # EV.test reads a.ref_clean
    if a.cmd == "finalize":
        return EV.finalize(a)
    EV.rv.load_bundle, EV.TT.inputs_from_batch = _rec_bundle, _rec_inputs
    EV.warm_time = lambda pred, *x, **k: 0.0                                        # timing is not measured here
    dev = torch.device("cuda:0")
    trunk, head, cfg = load_base(BASE_R, dev)
    head.eval()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "model_test.json"), "w"))

    def pred(images, z_idx, is_ref, z_plane, frames):
        D, K = frames.shape[:2]
        zf = z_plane.repeat_interleave(K)
        zs = float(1.0 / (z_plane[1] - z_plane[0]))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d, c = head(trunk(images, z_idx, is_ref, zf, z_plane, K), images)
        d, c = d.float(), c.float()
        cand = CUR["cand"]
        i = int(is_ref.nonzero()[0, 0])
        ref, ts = divmod(i, K)
        t = int(cand[ref, ts])
        if a.alpha > 0:                                                                # == eval_oracle_ef's c
            r = CUR["man"]["rhythm"]
            pos = np.asarray(r["pos_per_plane"], dtype=np.float64)
            target = float(np.asarray(r["ref_pos"], dtype=np.float64)[t])
            dd = np.abs(np.take_along_axis(pos, cand, 1) - target) % T12
            s = np.minimum(dd, T12 - dd).reshape(-1)
            if a.noise > 0:
                seed = zlib.crc32(f"{CUR['sd']}|{t}".encode())
                s = s + a.noise * s.std() * np.random.default_rng(seed).standard_normal(s.shape)
            c = c - a.alpha * torch.as_tensor(s, device=dev, dtype=torch.float32)[:, None, None]
        fr = frames.reshape(D * K, GRID, GRID).float()
        gt = torch.as_tensor(np.asarray(CUR["gt"][t]), device=dev).float()
        heart = torch.as_tensor(CUR["heart"], device=dev)
        d = refine(a.arm, a.lr, a.passes, fr, zf, zs, D, d, c, gt, heart)
        with torch.no_grad():
            V, _, cov = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)
        return V, cov

    EV.test(a, pred, cfg, dev)


if __name__ == "__main__":
    main()
