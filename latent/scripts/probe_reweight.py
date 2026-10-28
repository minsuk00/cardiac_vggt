"""No-training information probe (docs/141): does the leave-one-out disagreement |I - y_hat| carry weighting
information beyond R's own confidence? Frozen R, stratified 30 val subjects at N=60 frames/plane, Delta unchanged;
hand-set reweight c' = c_R - e / tau, e = |I - y_hat| (raw, or box-blurred over BLUR px), re-splat with vote().
  y_hat = 'loo'    : leave-one-out current volume at each frame pixel's landing point (iterated 1 and 3 passes,
                     y_hat recomputed from the reweighted volume each pass)
          'oracle' : the GT target volume at the landing point (the ceiling of this reweight)
Gate (debate 3): LOO >= +0.3 dB heart PSNR in >= 70 % of subjects AND oracle >= +2 dB -> build the head corrector.

    python -m latent.scripts.probe_reweight [--out temp/owned1/iter/probe_reweight]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import latent.iter_corrector as IC
import latent.train_splat as TSP
from latent import train as L
from latent.splat_v0 import GRID, vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, base_pass, load_base
from vggt.utils.splat import sample_volume

TAUS = (0.02, 0.05, 0.1, 0.2)
BLUR = 9

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="temp/owned1/iter/probe_reweight")
ap.add_argument("--n-per-source", type=int, default=6)
ap.add_argument("--eval-n", type=int, default=60)
ap.add_argument("--n-frames", type=int, default=60)
ap.add_argument("--limit", type=int, default=0, help="first N subjects only (smoke)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
idx = stratified_indices(vds, a.n_per_source)
if a.limit:
    idx = idx[:a.limit]


def err_map(fr, yh, fov, blur):
    e = (fr.float() - yh).abs() * fov
    if blur:
        e = F.avg_pool2d(e[:, None], blur, 1, blur // 2, count_include_pad=False)[:, 0]
    return e


rows = []
with torch.no_grad():
    for vi in idx:
        b = vsub[vi]
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, a.n_frames, a.eval_n, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev)
        d0, c0 = d0.float(), c0.float()
        gt, m = ep["gt"], ep["heart"]
        psnr = lambda c: L.heart_psnr(vote(fr, zf, d0, c, zs, D, chunk=IC.VOTE_CHUNK)[0], gt, m)
        _, fov = IC.vote_weights(fr, c0, D)
        r = {"subject": int(vi), "D": D, "base": psnr(c0)}
        y_or = sample_volume(gt[None].float(), IC.landing(zf, d0).reshape(1, -1, 3), zs).view_as(c0)
        y_loo, _ = IC.loo_sim(fr, zf, d0, c0, zs, D)
        for blur in (0, BLUR):
            e_or, e_loo = err_map(fr, y_or, fov, blur), err_map(fr, y_loo, fov, blur)
            for tau in TAUS:
                tag = f"b{blur}_t{tau}"
                r[f"oracle_{tag}"] = psnr(c0 - e_or / tau)
                r[f"loo1_{tag}"] = psnr(c0 - e_loo / tau)
                c = c0
                for _ in range(3):                                     # y_hat from the reweighted volume each pass
                    yh, _ = IC.loo_sim(fr, zf, d0, c, zs, D)
                    c = c0 - err_map(fr, yh, fov, blur) / tau
                r[f"loo3_{tag}"] = psnr(c)
        rows.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))

keys = [k for k in rows[0] if k not in ("subject", "D", "base")]
summ = {"n": len(rows), "base": float(np.mean([x["base"] for x in rows]))}
for k in keys:
    g = np.array([x[k] - x["base"] for x in rows])
    summ[k] = {"gain_db": float(g.mean()), "frac_ge_0.3": float((g >= 0.3).mean()), "frac_gt_0": float((g > 0).mean())}
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
for k in keys:
    print(f"{k:28s} {summ[k]['gain_db']:+.3f} dB  >=0.3: {summ[k]['frac_ge_0.3']:.2f}  >0: {summ[k]['frac_gt_0']:.2f}")
print(f"n={summ['n']} base={summ['base']:.3f}")
