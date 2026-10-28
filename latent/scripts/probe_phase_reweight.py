"""docs/141 §3.7 follow-up: how many dB is the target-phase information in R's tokens worth? No training of R.
A ridge probe (as latent/scripts/probe_tokens.py: mean-pooled block-11 + 23 tokens -> per-frame |dphi| to the target
phase) is fitted on --n-train train subjects; on the stratified 30 val subjects (train_iter's val episodes, N=60) the
vote is re-run with c' = c0 - alpha * |dphi|_hat (per frame, Delta unchanged), alpha swept; the same with the TRUE |dphi|
is the upper bound. Heart PSNR vs R (alpha = 0).

    python -m latent.scripts.probe_phase_reweight [--n-train 60] --out temp/owned1/iter/probe_phase_reweight
"""
import argparse
import json
import os

import numpy as np
import torch

import latent.iter_corrector as IC
import latent.train_splat as TSP
from latent import train as L
from latent.splat_v0 import vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, base_pass, load_base

ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
ap = argparse.ArgumentParser()
ap.add_argument("--n-train", type=int, default=60)
ap.add_argument("--lam", type=float, default=1.0, help="ridge lambda (probe_tokens picked 1.0 for |dphi|)")
ap.add_argument("--out", default="temp/owned1/iter/probe_phase_reweight")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])

rec = {}
_hrv, _br = L.hrv_positions, L.fd.sample_breathing


def _rec(key, fn):                                            # record the episode's per-frame phase / breathing
    def g(*x):
        rec[key] = fn(*x)
        return rec[key]
    return g


L.hrv_positions = _rec("pos", _hrv)
L.fd.sample_breathing = _rec("disp", _br)


@torch.no_grad()
def episode_pass(b, seed):
    rec.clear()
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(seed), dev, 60, 60, "seq")
    pos, cand, ref = np.asarray(rec["pos"]), ep["cand"], ep["ref"]
    target = float(pos[ref, cand[ref, ep["tslot"]]])
    d = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = torch.tensor(np.minimum(d, L.T12 - d)).flatten().double()
    keep = {}
    out = base_pass(trunk, head, b, ep, dev, keep=keep)
    tok = torch.cat([keep["outs"][1].float().mean(1), keep["outs"][3].float().mean(1)], 1).cpu().double()
    del keep
    return ep, out, tok, dphi


vds, tds = L.make_ds(cfg, "val"), L.make_ds(cfg, "train")
tsub = L.Subjects(tds, len(tds.subjects), seeded=True)
X, y = [], []
for n, i in enumerate(np.random.default_rng(0).choice(len(tds.subjects), a.n_train, replace=False)):
    _, _, tok, dphi = episode_pass(tsub[i], 5000 + int(i))
    X.append(tok); y.append(dphi)
    print(f"train {n + 1}/{a.n_train}", flush=True)
X, y = torch.cat(X), torch.cat(y)
mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
Z = (X - mu) / sd
w = torch.linalg.solve(Z.T @ Z + a.lam * len(Z) * torch.eye(Z.shape[1], dtype=Z.dtype), Z.T @ (y - y.mean()))
del X, Z

vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
rows = []
for n, vi in enumerate(stratified_indices(vds, 6)):
    ep, (fr, zf, zs, D, d0, c0), tok, dphi = episode_pass(vsub[vi], 777 + vi)
    if ep["heart"] is None or not ep["heart"].any():
        continue
    pred = (((tok - mu) / sd) @ w + y.mean()).float().to(dev)
    r = {"subject": int(vi)}
    with torch.no_grad():
        r["base"] = L.heart_psnr(vote(fr, zf, d0, c0, zs, D, chunk=IC.VOTE_CHUNK)[0], ep["gt"], ep["heart"])
        for name, s in (("pred", pred), ("true", dphi.float().to(dev))):
            for al in ALPHAS:
                c = c0 - al * s[:, None, None]
                r[f"{name}_{al}"] = L.heart_psnr(vote(fr, zf, d0, c, zs, D, chunk=IC.VOTE_CHUNK)[0], ep["gt"], ep["heart"])
    rows.append(r)
    print(f"val {n + 1}/30 base {r['base']:.2f} " + " ".join(f"{k}:{v - r['base']:+.2f}" for k, v in r.items()
                                                               if k not in ("subject", "base")), flush=True)
json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)
summ = {}
for k in rows[0]:
    if k in ("subject", "base"):
        continue
    g = np.array([x[k] - x["base"] for x in rows])
    summ[k] = dict(gain=float(g.mean()), n_ge_0p3=int((g >= 0.3).sum()), n=len(g))
    print(f"{k:10s} gain {g.mean():+.3f} dB  >=+0.3: {(g >= 0.3).sum()}/{len(g)}", flush=True)
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
