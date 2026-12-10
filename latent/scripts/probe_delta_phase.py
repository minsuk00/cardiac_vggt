"""docs/142 §10: does R's Delta warp off-phase frames toward the TARGET phase? (frozen R, no training; the same 30 val
episodes as probe_conf_dist.py). Per frame on a non-reference plane, over the plane's heart pixels in FOV:
  e_raw  = mean |I_k(x) - V_gt(x)|            (GT at the frame's own grid, no warp)
  e_warp = mean |I_k(x) - V_gt(x + Delta_k)|  (GT sampled where Delta puts the pixel)
gain = e_raw - e_warp, binned by |dphi| (frames to the target phase). Only frames with |dz| < 1 mm (little breathing), so
a gain that GROWS with |dphi| is phase transport, not breathing correction. Also |Delta_xy| (mm) per bin. Phase / dz
labels for measurement only.

    python -m latent.scripts.probe_delta_phase      # -> temp/owned1/iter2/delta_phase/{rows.json,summary.json}
"""
import json
import os

import numpy as np
import torch

import latent.train_splat as TSP
from latent import train as L
from latent.splat_v0 import GRID
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, load_base
from vggt.utils.splat import sample_volume

OUT = "temp/owned1/iter2/delta_phase"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
MM = torch.tensor(L.rv.MM_PER_NORM, device=dev)
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
rec = {}
_hrv, _br = L.hrv_positions, L.fd.sample_breathing


def _rec(key, fn):
    def g(*x):
        rec[key] = fn(*x)
        return rec[key]
    return g


L.hrv_positions = _rec("pos", _hrv)
L.fd.sample_breathing = _rec("disp", _br)
EDGES = np.arange(0, 6.5, 0.5)

vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
rows = []
for n, vi in enumerate(stratified_indices(vds, 6)):
    rec.clear()
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    pos, disp, cand, ref = np.asarray(rec["pos"]), np.asarray(rec["disp"]), ep["cand"], ep["ref"]
    target = float(pos[ref, cand[ref, ep["tslot"]]])
    d_ = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = np.minimum(d_, L.T12 - d_)
    dz = np.abs(np.take_along_axis(disp[..., 0], cand, 1))
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    zs = float(1.0 / (z_plane[1] - z_plane[0]))
    gt = torch.as_tensor(ep["gt"], device=dev).float()
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    fov = (frames.float() > 1e-3).any(1)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d = head(trunk(images, z_idx, is_ref, zf, z_plane, K), images)[0].float()
        xs = torch.linspace(-1, 1, GRID, device=dev)
        yy, xx = torch.meshgrid(xs, xs, indexing="ij")
        sc = torch.stack([xx.expand(D * K, -1, -1), yy.expand(D * K, -1, -1), zf[:, None, None].float().expand(-1, GRID, GRID)], -1)
        I = frames.float().reshape(D * K, GRID, GRID)
        g_raw = sample_volume(gt[None], sc.reshape(1, -1, 3), zs).view(D * K, GRID, GRID)
        g_warp = sample_volume(gt[None], (sc + d).reshape(1, -1, 3), zs).view(D * K, GRID, GRID)
        dxy = (d[..., :2] * MM[:2]).norm(dim=-1)
        for p in range(D):
            m = heart[p] & fov[p]
            if p == ref or m.sum() <= 20:
                continue
            sl = slice(p * K, (p + 1) * K)
            e_raw = ((I[sl] - g_raw[sl]).abs()[:, m]).mean(1).cpu().numpy()
            e_warp = ((I[sl] - g_warp[sl]).abs()[:, m]).mean(1).cpu().numpy()
            dm = dxy[sl][:, m].mean(1).cpu().numpy()
            for k in range(K):
                rows.append({"subject": int(vi), "plane": p, "dist": abs(p - ref), "dphi": float(dphi[p, k]),
                             "dz": float(dz[p, k]), "e_raw": float(e_raw[k]), "e_warp": float(e_warp[k]),
                             "dxy_mm": float(dm[k])})
    print(f"val {n + 1}/30", flush=True)
json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"))

R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
lo = R["dz"] < 1.0
summ = {"n_frames_lowdz": int(lo.sum()), "by_dphi": []}
for a, b_ in zip(EDGES[:-1], EDGES[1:]):
    m = lo & (R["dphi"] >= a) & (R["dphi"] < b_)
    if m.sum() < 20:
        continue
    g = R["e_raw"][m] - R["e_warp"][m]
    summ["by_dphi"].append({"dphi": f"{a:.1f}-{b_:.1f}", "n": int(m.sum()), "e_raw": float(R["e_raw"][m].mean()),
                            "e_warp": float(R["e_warp"][m].mean()), "gain": float(g.mean()),
                            "rel_gain": float(g.mean() / R["e_raw"][m].mean()), "frac_improved": float((g > 0).mean()),
                            "dxy_mm": float(R["dxy_mm"][m].mean())})
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
