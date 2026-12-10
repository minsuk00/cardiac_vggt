"""docs/142 §7: one outward hop from the reference plane (frozen R, no training), same 30 episodes as probe_conf_dist.
Each frame k on the planes at distance 1 from the reference plane is scored against a SEED slice at its in-plane landing
points (grid + Delta_xy), over a GT-free central 128^2 crop inside the FOV: s_k = -mean |I_k - seed(x + Delta_xy)|.
Seeds: R = R's own reference-plane vote (GT-free, the realistic hop), GT = the GT target slice of the reference plane
(perfect seed, ceiling), self = the GT target slice of the frame's OWN plane (oracle, not a hop; calibration).
Reweight c' = c + alpha * zscore_K(s) on those planes only, re-vote; heart PSNR on each distance-1 plane vs R, paired
per subject; alpha picked per seed on these same 30 (optimistic). Phase labels for measurement only.

    python -m latent.scripts.probe_onehop temp/owned1/iter2/onehop
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import latent.iter_corrector as IC
import latent.train_splat as TSP
from latent import train as L
from latent.splat_v0 import GRID, vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, load_base

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
ALPHAS = [0.25, 0.5, 1, 2, 4, 8]
SEEDS = ["R", "GT", "self"]
rec = {}
_hrv = L.hrv_positions


def _rec(*x):
    rec["pos"] = _hrv(*x)
    return rec["pos"]


L.hrv_positions = _rec


def plane_psnr(V, gt, m):
    return float(-10 * torch.log10(((V - gt) ** 2)[m].mean().clamp(min=1e-12)))


vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
xs = torch.linspace(-1, 1, GRID, device=dev)
yy, xx = torch.meshgrid(xs, xs, indexing="ij")
crop = torch.zeros(GRID, GRID, dtype=torch.bool, device=dev)
crop[64:192, 64:192] = True
rows = []
for n, vi in enumerate(stratified_indices(vds, 6)):
    rec.clear()
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    pos, cand, ref, ts = np.asarray(rec["pos"]), ep["cand"], ep["ref"], ep["tslot"]
    target = float(pos[ref, cand[ref, ts]])
    dd_ = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = np.minimum(dd_, L.T12 - dd_)
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    zs = float(1.0 / (z_plane[1] - z_plane[0]))
    fr = frames.reshape(D * K, GRID, GRID).float()
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    gt = torch.as_tensor(ep["gt"], device=dev).float()
    fov = (frames.float() > 1e-3).any(1)                                       # (D, S, S)
    planes = [p for p in (ref - 1, ref + 1) if 0 <= p < D and (heart[p] & fov[p]).sum() > 20]
    if not planes:
        continue
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d, c = head(trunk(images, z_idx, is_ref, zf, z_plane, K), images)
        d, c = d.float(), c.float()
        V0 = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)[0].float()
        r = {"subject": int(vi), "D": D, "ref": int(ref), "planes": {}}
        base = {p: plane_psnr(V0[p], gt[p], heart[p] & fov[p]) for p in planes}
        seeds = {"R": {p: V0[ref] for p in planes}, "GT": {p: gt[ref] for p in planes}, "self": {p: gt[p] for p in planes}}
        scores = {}
        for sname in SEEDS:
            for p in planes:
                idx = slice(p * K, (p + 1) * K)
                grid = torch.stack([xx, yy], -1)[None] + d[idx, ..., :2]                  # (K, S, S, 2) landing x, y
                smp = F.grid_sample(seeds[sname][p][None, None].expand(K, 1, -1, -1), grid, mode="bilinear",
                                    padding_mode="zeros", align_corners=True)[:, 0]
                m = (crop & fov[p])[None]
                s = -((fr[idx] - smp).abs() * m).sum((1, 2)) / m.sum().clamp(min=1)
                scores[(sname, p)] = (s - s.mean()) / s.std().clamp(min=1e-6)
        for sname in SEEDS:
            r[sname] = {}
            for p in planes:
                s = scores[(sname, p)].cpu().numpy()
                top5 = np.argsort(-s)[:5]
                r["planes"][str(p)] = {"base_psnr": base[p], "unif_near": float((dphi[p] <= 0.5).mean())}
                r[sname][str(p)] = {"top5_near": float((dphi[p][top5] <= 0.5).mean()), "gain": {}}
            for a in ALPHAS:
                cc = c.clone().view(D, K, GRID, GRID)
                for p in planes:
                    cc[p] = cc[p] + a * scores[(sname, p)][:, None, None]
                V = vote(fr, zf, d, cc.view(D * K, GRID, GRID), zs, D, chunk=IC.VOTE_CHUNK)[0].float()
                w = torch.softmax(cc, 1)
                for p in planes:
                    hm = heart[p] & fov[p]
                    near = torch.as_tensor(dphi[p] <= 0.5, device=dev).float()[:, None]
                    r[sname][str(p)]["gain"][str(a)] = {
                        "dpsnr": plane_psnr(V[p], gt[p], hm) - base[p],
                        "mass_near": float((w[p][:, hm] * near).sum(0).mean())}
        w0 = torch.softmax(c.view(D, K, GRID, GRID), 1)
        for p in planes:
            hm = heart[p] & fov[p]
            near = torch.as_tensor(dphi[p] <= 0.5, device=dev).float()[:, None]
            r["planes"][str(p)]["base_mass_near"] = float((w0[p][:, hm] * near).sum(0).mean())
    rows.append(r)
    print(f"val {n + 1}/30 " + " | ".join(
        f"{s} best {max(np.mean([r[s][p]['gain'][str(a)]['dpsnr'] for p in r[s]]) for a in ALPHAS):+.2f}" for s in SEEDS), flush=True)
json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"), indent=1)

summ = {"n_subjects": len(rows), "base_mass_near": float(np.mean([v["base_mass_near"] for x in rows for v in x["planes"].values()])),
        "unif_near": float(np.mean([v["unif_near"] for x in rows for v in x["planes"].values()]))}
for s in SEEDS:
    per_a = {}
    for a in ALPHAS:
        subj = [np.mean([x[s][p]["gain"][str(a)]["dpsnr"] for p in x[s]]) for x in rows]
        mn = [np.mean([x[s][p]["gain"][str(a)]["mass_near"] for p in x[s]]) for x in rows]
        per_a[str(a)] = {"dpsnr": float(np.mean(subj)), "frac_ge_1dB": float(np.mean(np.array(subj) >= 1.0)),
                         "frac_ge_0.3dB": float(np.mean(np.array(subj) >= 0.3)), "mass_near": float(np.mean(mn))}
    best = max(per_a, key=lambda a: per_a[a]["dpsnr"])
    summ[s] = {"top5_near": float(np.mean([v["top5_near"] for x in rows for v in x[s].values()])), "best_alpha": best,
               "best": per_a[best], "by_alpha": per_a}
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
