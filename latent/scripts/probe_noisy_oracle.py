"""docs/141 §6 graded-oracle calibration (frozen R, no training). For each noise std sigma, the oracle feedback
E_sigma = (I - GT(landing) + sigma * smooth noise) * fov (latent/trunk_corrector.feedback, ORACLE_NOISE = sigma) is
scored by the no-training reweight c' = c0 - alpha * |E_sigma| (best alpha) on the stratified 30 val episodes of
latent/scripts/probe_headroom.py. Pick the sigma worth ~ +1-1.5 dB for the graded-oracle training arm.

    python -m latent.scripts.probe_noisy_oracle --out temp/owned1/iter2/noisy_oracle_cal
"""
import argparse
import json
import os

import numpy as np
import torch

import latent.iter_corrector as IC
import latent.train_splat as TSP
import latent.trunk_corrector as TC
from latent import train as L
from latent.splat_v0 import vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, base_pass, load_base

SIGMAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
ALPHAS = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="temp/owned1/iter2/noisy_oracle_cal")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
rows = []
with torch.no_grad():
    for n, vi in enumerate(stratified_indices(vds, 6)):
        b = vsub[vi]
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev)
        psnr = lambda c: L.heart_psnr(vote(fr, zf, d0, c, zs, D, chunk=IC.VOTE_CHUNK)[0], ep["gt"], ep["heart"])  # noqa: E731
        r = {"subject": int(vi), "base": psnr(c0)}
        for s in SIGMAS:
            torch.manual_seed(vi)
            TC.ORACLE_NOISE = s
            E = TC.feedback(fr, zf, d0.float(), c0, zs, D, "oracle", ep["gt"])[:, 0].abs()
            r[f"rms@{s}"] = float(E[E > 0].pow(2).mean().sqrt())
            for al in ALPHAS:
                r[f"{s}@{al}"] = psnr(c0.float() - al * E)
        rows.append(r)
        print(f"val {n + 1}/30 base {r['base']:.2f} " + " ".join(
            f"s{s}:{max(r[f'{s}@{al}'] for al in ALPHAS) - r['base']:+.2f}" for s in SIGMAS), flush=True)
json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)
summ = {}
for s in SIGMAS:
    best = max(ALPHAS, key=lambda al: np.mean([x[f"{s}@{al}"] - x["base"] for x in rows]))
    g = np.array([x[f"{s}@{best}"] - x["base"] for x in rows])
    summ[str(s)] = {"best_alpha": best, "gain": float(g.mean()), "n_ge_0p3": int((g >= 0.3).sum()), "n": len(g),
                    "rms_E": float(np.mean([x[f"rms@{s}"] for x in rows]))}
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
