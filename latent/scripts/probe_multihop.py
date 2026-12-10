"""docs/142 §13: multi-hop propagation from the reference plane (frozen, no training), the E1 hand rule
(probe_onehop2.py) applied hop by hop. Same 30 episodes, base CTRL. Hop h = planes at distance h from the reference;
each frame on plane p is scored by its match (heart-centred crop, in-plane Delta sampling, residualised on the frame's
crop-mean c, z-scored) to the SEED = the inward neighbour plane (distance h-1):
  own : the CURRENT reconstruction of the inward neighbour, i.e. already re-voted at hop h-1 (GT-free propagation)
  GT  : the GT target slice of the inward neighbour (per-hop ceiling, nothing propagated)
then c[p] += alpha * score and the whole volume is re-voted before the next hop. Metric: heart PSNR pooled over all
non-reference planes vs base, per subject, and per hop distance. Phase / GT used for measurement and the GT seed only.
Pass (own seed): pooled gain >= +0.3 dB in >= 50 % of subjects (best alpha, chosen once over the cohort).

    python -m latent.scripts.probe_multihop temp/owned1/iter2/multihop temp/owned1/iter2/ctrl_ft:best.pt [n_subjects]
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import latent.iter_corrector as IC
import latent.train_splat as TSP
import latent.trunk_corrector as TC
from latent import train as L
from latent.splat_v0 import GRID, vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, load_base
from vggt.utils.checkpoint_stage import stage_checkpoint_to_local

OUT = sys.argv[1]
NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 30
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
run, ck = sys.argv[2].split(":")
tc = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=json.load(open(os.path.join(run, "args.json")))["kind"]).to(dev).eval()
tc.load_state_dict(torch.load(stage_checkpoint_to_local(os.path.join(run, ck)), map_location=dev, weights_only=False)["model"])
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
ALPHAS = [0.125, 0.25, 0.5, 1, 2]
SEEDS = ["own", "GT"]


def mse_sum(V, gt, m):
    return float(((V - gt) ** 2)[m].sum()), int(m.sum())


def psnr(se, n):
    return float(-10 * np.log10(max(se / max(n, 1), 1e-12)))


def resid(s, x):
    """s minus its least-squares fit on [1, x] (within-plane), then z-scored over K (as probe_onehop2.py)."""
    A = torch.stack([torch.ones_like(x), (x - x.mean()) / x.std().clamp(min=1e-6)], 1)
    r = s - A @ torch.linalg.lstsq(A, s[:, None]).solution[:, 0]
    return (r - r.mean()) / r.std().clamp(min=1e-6)


vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
xs = torch.linspace(-1, 1, GRID, device=dev)
yy, xx = torch.meshgrid(xs, xs, indexing="ij")
crop = torch.zeros(GRID, GRID, dtype=torch.bool, device=dev)
crop[96:160, 96:160] = True
rows = []
for n, vi in enumerate(stratified_indices(vds, 6)[:NMAX]):
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    ref = ep["ref"]
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    zs = float(1.0 / (z_plane[1] - z_plane[0]))
    fr = frames.reshape(D * K, GRID, GRID).float()
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    gt = torch.as_tensor(ep["gt"], device=dev).float()
    fov = (frames.float() > 1e-3).any(1)
    ok = [p for p in range(D) if p != ref and (heart[p] & fov[p]).sum() > 20]
    if not ok:
        continue
    H = max(abs(p - ref) for p in range(D))
    with torch.no_grad():
        _, d, c = TC.iterate(tc, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, 1, "ft")
        d, c = d.float(), c.float()
        cv0 = c.view(D, K, GRID, GRID)
        V0 = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)[0].float()

        def stats(V):
            per = {p: mse_sum(V[p], gt[p], heart[p] & fov[p]) for p in ok}
            se, nn = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
            return psnr(se, nn), {p: psnr(*per[p]) for p in per}

        b_all, b_pl = stats(V0)
        r = {"subject": int(vi), "D": D, "ref": int(ref), "base": b_all, "dist": {str(p): abs(p - ref) for p in ok}}
        for sname in SEEDS:
            r[sname] = {}
            for a in ALPHAS:
                cv, V = cv0.clone(), V0
                for h in range(1, H + 1):
                    for p in (ref - h, ref + h):
                        if not (0 <= p < D) or p not in ok:
                            continue
                        q = p + (1 if p < ref else -1)                       # inward neighbour
                        seed = V[q] if sname == "own" else gt[q]
                        idx = slice(p * K, (p + 1) * K)
                        grid = torch.stack([xx, yy], -1)[None] + d[idx, ..., :2]
                        smp = F.grid_sample(seed[None, None].expand(K, 1, -1, -1), grid, mode="bilinear",
                                            padding_mode="zeros", align_corners=True)[:, 0]
                        m = (crop & fov[p])[None]
                        s = -((fr[idx] - smp).abs() * m).sum((1, 2)) / m.sum().clamp(min=1)
                        cm = (cv0[p] * m).sum((1, 2)) / m.sum().clamp(min=1)
                        cv[p] = cv0[p] + a * resid(s, cm)[:, None, None]
                    V = vote(fr, zf, d, cv.reshape(D * K, GRID, GRID), zs, D, chunk=IC.VOTE_CHUNK)[0].float()
                a_all, a_pl = stats(V)
                r[sname][str(a)] = {"gain": a_all - b_all, "per_plane": {str(p): a_pl[p] - b_pl[p] for p in ok}}
    rows.append(r)
    print(f"val {n + 1}/{NMAX} D {D} " + " | ".join(
        f"{s} " + " ".join(f"{r[s][str(a)]['gain']:+.2f}" for a in ALPHAS) for s in SEEDS), flush=True)
json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"), indent=1)

summ = {"n_subjects": len(rows)}
for s in SEEDS:
    per_a = {}
    for a in ALPHAS:
        g = np.array([x[s][str(a)]["gain"] for x in rows])
        byd = {}
        for x in rows:
            for p, v in x[s][str(a)]["per_plane"].items():
                byd.setdefault(x["dist"][p], []).append(v)
        per_a[str(a)] = {"gain": float(g.mean()), "median": float(np.median(g)), "frac_ge_0.3dB": float((g >= 0.3).mean()),
                         "frac_gt0": float((g > 0).mean()),
                         "by_dist": {str(k): float(np.mean(v)) for k, v in sorted(byd.items())}}
    best = max(per_a, key=lambda a: per_a[a]["gain"])
    summ[s] = {"best_alpha": best, "best": per_a[best], "by_alpha": per_a}
summ["pass_own"] = bool(summ["own"]["best"]["frac_ge_0.3dB"] >= 0.5)
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
