"""Confidence distribution of R and trained in-trunk arms (frozen, no training), stratified 30 val episodes (seed 777+vi,
N=60, seq), same episodes as latent/scripts/probe_headroom.py (docs/142 §1 and the T1 step-500 check). Per heart pixel
(frame grid, plane's heart mask, Delta ignored for the mask): vote weight w = softmax_K(c) * fov. Reports
  n_eff      = 1 / sum_k w^2           (60 = uniform, 1 = one frame)
  w_max      = max_k w
  E_w|dphi|  = sum_k w |dphi_k|        vs uniform mean and vs min_k |dphi_k| (the best frame available)
  mass_near  = sum_k w [|dphi_k| <= 0.5]  vs the uniform fraction of such frames
  same for |dz| (breathing, mm), near = |dz| <= 1 mm
  rho        = within-plane Spearman of the frame-mean c (heart pixels) vs -|dphi| / -|dz|
Arms: name=<run dir>:<ckpt file>, one pass of mode 'ft' (kind from the run's args.json).

    python -m latent.scripts.probe_conf_dist temp/owned1/iter2/conf500 t1=temp/owned1/iter2/t1_xref:step500.pt \
        ctrl=temp/owned1/iter2/ctrl_ft:step500.pt
"""
import json
import os
import sys

import numpy as np
import torch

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
ARMS = {}
for spec in sys.argv[2:]:
    name, path = spec.split("=")
    run, ck = path.split(":")
    kind = json.load(open(os.path.join(run, "args.json")))["kind"]
    tc = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=kind).to(dev).eval()
    tc.load_state_dict(torch.load(stage_checkpoint_to_local(os.path.join(run, ck)), map_location=dev, weights_only=False)["model"])
    ARMS[name] = tc
NAMES = ["R"] + list(ARMS)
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


def spearman_planes(x, y):
    r = lambda t: torch.argsort(torch.argsort(t, -1), -1).double()  # noqa: E731
    p, q = r(x), r(y)
    p, q = p - p.mean(1, keepdim=True), q - q.mean(1, keepdim=True)
    return ((p * q).sum(1) / (p.norm(dim=1) * q.norm(dim=1)).clamp(min=1e-9))


def stats(c, fr, D, K, heart, dphi, dz):
    S = fr.shape[-1]
    fov = (fr.view(D, K, S, S) > 1e-3).any(1, keepdim=True)
    w = torch.softmax(c.float().view(D, K, S, S), 1) * fov
    m = heart.bool() & fov[:, 0]                                    # (D, S, S)
    planes = [p for p in range(D) if m[p].sum() > 20]
    o = {k: [] for k in ("n_eff", "w_max", "Ew_dphi", "unif_dphi", "min_dphi", "mass_near_phi", "unif_near_phi",
                         "Ew_dz", "unif_dz", "min_dz", "mass_near_dz", "unif_near_dz", "rho_phi", "rho_dz")}
    for p in planes:
        wp = w[p][:, m[p]]                                          # (K, P)
        ph, zz = dphi[p].to(dev)[:, None], dz[p].to(dev)[:, None]
        o["n_eff"].append(float((1 / (wp ** 2).sum(0).clamp(min=1e-12)).mean()))
        o["w_max"].append(float(wp.max(0).values.mean()))
        o["Ew_dphi"].append(float((wp * ph).sum(0).mean())); o["unif_dphi"].append(float(ph.mean()))
        o["min_dphi"].append(float(ph.min()))
        o["mass_near_phi"].append(float((wp * (ph <= 0.5)).sum(0).mean())); o["unif_near_phi"].append(float((ph <= 0.5).float().mean()))
        o["Ew_dz"].append(float((wp * zz).sum(0).mean())); o["unif_dz"].append(float(zz.mean()))
        o["min_dz"].append(float(zz.min()))
        o["mass_near_dz"].append(float((wp * (zz <= 1.0)).sum(0).mean())); o["unif_near_dz"].append(float((zz <= 1.0).float().mean()))
    cm = torch.stack([c.float().view(D, K, S, S)[p][:, m[p]].mean(1) for p in planes])     # (P, K) frame-mean c in heart
    o["rho_phi"] = spearman_planes(cm, -dphi[planes].to(dev).float()).tolist()
    o["rho_dz"] = spearman_planes(cm, -dz[planes].to(dev).float()).tolist()
    return {k: float(np.mean(v)) for k, v in o.items()}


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
    d = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = torch.tensor(np.minimum(d, L.T12 - d))
    dz = torch.tensor(np.abs(np.take_along_axis(disp[..., 0], cand, 1)))
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    zs = float(1.0 / (z_plane[1] - z_plane[0]))
    fr = frames.reshape(D * K, GRID, GRID)
    heart = torch.as_tensor(ep["heart"], device=dev)
    r = {"subject": int(vi), "D": D}
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = {"R": head(trunk(images, z_idx, is_ref, zf, z_plane, K), images)}
        for name, tc in ARMS.items():
            out[name] = TC.iterate(tc, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, 1, "ft")[1:]
        for name, (dd, cc) in out.items():
            r[name] = stats(cc, fr, D, K, heart, dphi, dz)
            r[name]["psnr"] = L.heart_psnr(vote(fr, zf, dd, cc, zs, D, chunk=IC.VOTE_CHUNK)[0], ep["gt"], ep["heart"])
    rows.append(r)
    print(f"val {n + 1}/30 " + " | ".join(f"{m} psnr {r[m]['psnr']:.2f} neff {r[m]['n_eff']:.1f} wmax {r[m]['w_max']:.2f} "
                                          f"Ew|dphi| {r[m]['Ew_dphi']:.2f}/{r[m]['unif_dphi']:.2f} rho_phi {r[m]['rho_phi']:.2f} "
                                          f"rho_dz {r[m]['rho_dz']:.2f}" for m in NAMES), flush=True)
json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"), indent=1)
summ = {m: {k: float(np.mean([x[m][k] for x in rows])) for k in rows[0][m]} for m in NAMES}
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
