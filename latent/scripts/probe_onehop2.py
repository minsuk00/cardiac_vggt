"""docs/142 §9 E1: breathing-controlled one-hop from the reference plane (frozen, no training), same 30 episodes as
probe_onehop.py, fixing its confounds (§9): base = CTRL (ctrl_ft best.pt, breathing |dz| 0.17 mm) not R; |dz| logged;
GT-free heart-centred 64^2 crop (rows/cols 96:160) instead of the 128^2 mostly-background crop; the score is
residualised within each plane on the frame's crop-mean c (CTRL's confidence already ranks breathing), then z-scored.
Seeds: own = CTRL's reference-plane vote (GT-free hop), GT = GT target slice of the reference plane (ceiling),
self = GT slice of the frame's own plane (oracle calibration). Phase / dz labels for measurement only.
Pass (GT seed, docs/142 §9): partial rho(score, -|dphi| | |dz|) >= 0.4, distance-1 dPSNR >= +0.5 dB, >= 60 % >= +0.3.

    python -m latent.scripts.probe_onehop2 temp/owned1/iter2/onehop2 temp/owned1/iter2/ctrl_ft:best.pt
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
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
run, ck = sys.argv[2].split(":")
tc = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=json.load(open(os.path.join(run, "args.json")))["kind"]).to(dev).eval()
tc.load_state_dict(torch.load(stage_checkpoint_to_local(os.path.join(run, ck)), map_location=dev, weights_only=False)["model"])
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
ALPHAS = [0.25, 0.5, 1, 2, 4, 8]
SEEDS = ["own", "GT", "self"]
rec = {}
_hrv, _br = L.hrv_positions, L.fd.sample_breathing


def _rec(key, fn):
    def g(*x):
        rec[key] = fn(*x)
        return rec[key]
    return g


L.hrv_positions = _rec("pos", _hrv)
L.fd.sample_breathing = _rec("disp", _br)


def srho(x, y):
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / max(np.linalg.norm(rx) * np.linalg.norm(ry), 1e-9))


def prho(x, y, z):
    """Spearman partial correlation of x and y given z (as latent/scripts/probe_perplane.py)."""
    rxy, rxz, ryz = srho(x, y), srho(x, z), srho(y, z)
    return (rxy - rxz * ryz) / max(np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)), 1e-9)


def plane_psnr(V, gt, m):
    return float(-10 * torch.log10(((V - gt) ** 2)[m].mean().clamp(min=1e-12)))


def resid(s, x):
    """s minus its least-squares fit on [1, x] (within-plane), then z-scored over K."""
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
for n, vi in enumerate(stratified_indices(vds, 6)):
    rec.clear()
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    pos, disp, cand, ref, ts = np.asarray(rec["pos"]), np.asarray(rec["disp"]), ep["cand"], ep["ref"], ep["tslot"]
    target = float(pos[ref, cand[ref, ts]])
    dd_ = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = np.minimum(dd_, L.T12 - dd_)
    dz = np.abs(np.take_along_axis(disp[..., 0], cand, 1))
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    zs = float(1.0 / (z_plane[1] - z_plane[0]))
    fr = frames.reshape(D * K, GRID, GRID).float()
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    gt = torch.as_tensor(ep["gt"], device=dev).float()
    fov = (frames.float() > 1e-3).any(1)
    planes = [p for p in (ref - 1, ref + 1) if 0 <= p < D and (heart[p] & fov[p]).sum() > 20]
    if not planes:
        continue
    with torch.no_grad():
        _, d, c = TC.iterate(tc, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, 1, "ft")
        d, c = d.float(), c.float()
        V0 = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)[0].float()
        cv = c.view(D, K, GRID, GRID)
        r = {"subject": int(vi), "D": D, "ref": int(ref), "planes": {}}
        base = {p: plane_psnr(V0[p], gt[p], heart[p] & fov[p]) for p in planes}
        seeds = {"own": {p: V0[ref] for p in planes}, "GT": {p: gt[ref] for p in planes}, "self": {p: gt[p] for p in planes}}
        w0 = torch.softmax(cv, 1)
        for p in planes:
            hm = heart[p] & fov[p]
            dzt = torch.as_tensor(dz[p], device=dev).float()[:, None]
            near = torch.as_tensor(dphi[p] <= 0.5, device=dev).float()[:, None]
            r["planes"][str(p)] = {"base_psnr": base[p], "unif_near": float((dphi[p] <= 0.5).mean()),
                                   "base_mass_near": float((w0[p][:, hm] * near).sum(0).mean()),
                                   "base_Ew_dz": float((w0[p][:, hm] * dzt).sum(0).mean())}
        scores = {}
        for sname in SEEDS:
            r[sname] = {}
            for p in planes:
                idx = slice(p * K, (p + 1) * K)
                grid = torch.stack([xx, yy], -1)[None] + d[idx, ..., :2]
                smp = F.grid_sample(seeds[sname][p][None, None].expand(K, 1, -1, -1), grid, mode="bilinear",
                                    padding_mode="zeros", align_corners=True)[:, 0]
                m = (crop & fov[p])[None]
                s = -((fr[idx] - smp).abs() * m).sum((1, 2)) / m.sum().clamp(min=1)
                cm = (cv[p] * m).sum((1, 2)) / m.sum().clamp(min=1)
                sr = resid(s, cm)
                scores[(sname, p)] = sr
                srn, sn = sr.cpu().numpy(), s.cpu().numpy()
                top5 = np.argsort(-srn)[:5]
                r[sname][str(p)] = {"top5_near": float((dphi[p][top5] <= 0.5).mean()),
                                    "rho_phi": srho(srn, -dphi[p]), "prho_phi_dz": prho(srn, -dphi[p], -dz[p]),
                                    "rho_dz": srho(srn, -dz[p]), "raw_prho_phi_dz": prho(sn, -dphi[p], -dz[p]),
                                    "raw_rho_dz": srho(sn, -dz[p]), "gain": {}}
            for a in ALPHAS:
                cc = cv.clone()
                for p in planes:
                    cc[p] = cc[p] + a * scores[(sname, p)][:, None, None]
                V = vote(fr, zf, d, cc.view(D * K, GRID, GRID), zs, D, chunk=IC.VOTE_CHUNK)[0].float()
                w = torch.softmax(cc, 1)
                for p in planes:
                    hm = heart[p] & fov[p]
                    near = torch.as_tensor(dphi[p] <= 0.5, device=dev).float()[:, None]
                    dzt = torch.as_tensor(dz[p], device=dev).float()[:, None]
                    r[sname][str(p)]["gain"][str(a)] = {
                        "dpsnr": plane_psnr(V[p], gt[p], hm) - base[p],
                        "mass_near": float((w[p][:, hm] * near).sum(0).mean()),
                        "Ew_dz": float((w[p][:, hm] * dzt).sum(0).mean())}
    rows.append(r)
    print(f"val {n + 1}/30 " + " | ".join(
        f"{s} prho {np.mean([r[s][p]['prho_phi_dz'] for p in r[s]]):+.2f} best "
        f"{max(np.mean([r[s][p]['gain'][str(a)]['dpsnr'] for p in r[s]]) for a in ALPHAS):+.2f}" for s in SEEDS), flush=True)
json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"), indent=1)

pl = [v for x in rows for v in x["planes"].values()]
summ = {"n_subjects": len(rows), **{k: float(np.mean([v[k] for v in pl])) for k in pl[0]}}
for s in SEEDS:
    sp = [v for x in rows for v in x[s].values()]
    per_a = {}
    for a in ALPHAS:
        subj = np.array([np.mean([x[s][p]["gain"][str(a)]["dpsnr"] for p in x[s]]) for x in rows])
        per_a[str(a)] = {"dpsnr": float(subj.mean()), "frac_ge_0.3dB": float((subj >= 0.3).mean()),
                         "frac_ge_1dB": float((subj >= 1.0).mean()),
                         **{k: float(np.mean([v["gain"][str(a)][k] for v in sp])) for k in ("mass_near", "Ew_dz")}}
    best = max(per_a, key=lambda a: per_a[a]["dpsnr"])
    summ[s] = {**{k: float(np.nanmean([v[k] for v in sp])) for k in sp[0] if k != "gain"}, "best_alpha": best,
               "best": per_a[best], "by_alpha": per_a}
    b = per_a[best]
    summ[s]["pass"] = bool(summ[s]["prho_phi_dz"] >= 0.4 and b["dpsnr"] >= 0.5 and b["frac_ge_0.3dB"] >= 0.6)
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
