"""docs/142 §6: per-plane confidence stats vs distance from the reference plane (frozen, no training), + GT-free NCC of the
reference plane's frames to the reference frame. Same 30 episodes as latent/scripts/probe_conf_dist.py. On the reference
plane the anchor frame is excluded (its own weight reported as w_anchor). Phase labels for measurement only.

    python -m latent.scripts.probe_perplane temp/owned1/iter2/perplane t1=temp/owned1/iter2/t1_xref:step1000.pt \
        ctrl=temp/owned1/iter2/ctrl_ft:step1000.pt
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


def srho(x, y):
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / max(np.linalg.norm(rx) * np.linalg.norm(ry), 1e-9))


def prho(x, y, z):
    """Spearman partial correlation of x and y given z."""
    rxy, rxz, ryz = srho(x, y), srho(x, z), srho(y, z)
    return (rxy - rxz * ryz) / max(np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)), 1e-9)


def plane_stats(c, fr, D, K, heart, dphi, dz, ref, ts, V, gt):
    """Per plane; on the reference plane the anchor frame (slot ts) is excluded and w renormalised over the rest,
    and its own weight is reported as w_anchor."""
    S = fr.shape[-1]
    fov = (fr.view(D, K, S, S) > 1e-3).any(1, keepdim=True)
    w = torch.softmax(c.float().view(D, K, S, S), 1) * fov
    m = heart.bool() & fov[:, 0]
    out = []
    for p in range(D):
        if m[p].sum() <= 20:
            continue
        keep = np.ones(K, bool)
        if p == ref:
            keep[ts] = False
        wp = w[p][:, m[p]]
        wa = float(wp[ts].mean()) if p == ref else float("nan")
        wp = wp[torch.as_tensor(keep, device=dev)]
        wp = wp / wp.sum(0, keepdim=True).clamp(min=1e-12)
        phn, zzn = dphi[p].numpy()[keep], dz[p].numpy()[keep]
        ph, zz = torch.as_tensor(phn, device=dev).float()[:, None], torch.as_tensor(zzn, device=dev).float()[:, None]
        cm = c.float().view(D, K, S, S)[p][:, m[p]].mean(1).cpu().numpy()[keep]
        top5 = np.argsort(-cm)[:5]
        mse = float(((V[p] - gt[p]) ** 2)[m[p]].mean())
        out.append({"plane": p, "dist": abs(p - ref), "w_anchor": wa, "Ew_dphi": float((wp * ph).sum(0).mean()),
                    "mass_near": float((wp * (ph <= 0.5)).sum(0).mean()), "unif_near": float((ph <= 0.5).float().mean()),
                    "Ew_dz": float((wp * zz).sum(0).mean()), "rho_phi": srho(cm, -phn), "prho_phi_dz": prho(cm, -phn, -zzn),
                    "rho_dz": srho(cm, -zzn), "top5_near": float((phn[top5] <= 0.5).mean()),
                    "psnr": float(-10 * np.log10(max(mse, 1e-12)))})
    return out


vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
rows = []
for n, vi in enumerate(stratified_indices(vds, 6)):
    rec.clear()
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    pos, disp, cand, ref, ts = np.asarray(rec["pos"]), np.asarray(rec["disp"]), ep["cand"], ep["ref"], ep["tslot"]
    target = float(pos[ref, cand[ref, ts]])
    d = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = torch.tensor(np.minimum(d, L.T12 - d))
    dz = torch.tensor(np.abs(np.take_along_axis(disp[..., 0], cand, 1)))
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    zs = float(1.0 / (z_plane[1] - z_plane[0]))
    fr = frames.reshape(D * K, GRID, GRID)
    heart = torch.as_tensor(ep["heart"], device=dev)
    r = {"subject": int(vi), "D": D, "ref": int(ref)}
    # GT-free NCC to the reference frame on the reference plane, central 128^2 crop (no GT mask)
    rp = frames[ref].float()[:, 64:192, 64:192].reshape(K, -1)
    rp = rp - rp.mean(1, keepdim=True)
    rp = rp / rp.norm(dim=1, keepdim=True).clamp(min=1e-6)
    ncc = (rp @ rp[ts]).cpu().numpy()
    keep = np.arange(K) != ts
    ph = dphi[ref].numpy()
    o = np.argsort(-ncc[keep])[:5]
    zr = dz[ref].numpy()[keep]
    r["ncc"] = {"rho_phi": srho(ncc[keep], -ph[keep]), "rho_dz": srho(ncc[keep], -zr),
                "prho_phi_dz": prho(ncc[keep], -ph[keep], -zr),
                "top5_near": float((ph[keep][o] <= 0.5).mean()), "unif_near": float((ph[keep] <= 0.5).mean())}
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = {"R": head(trunk(images, z_idx, is_ref, zf, z_plane, K), images)}
        for name, tc in ARMS.items():
            out[name] = TC.iterate(tc, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, 1, "ft")[1:]
        gt = torch.as_tensor(ep["gt"], device=dev).float()
        for name, (dd, cc) in out.items():
            V = vote(fr, zf, dd, cc, zs, D, chunk=IC.VOTE_CHUNK)[0].float()
            r[name] = plane_stats(cc, fr, D, K, heart, dphi, dz, ref, ts, V, gt)
    rows.append(r)
    print(f"val {n + 1}/30 ref-plane NCC rho_phi {r['ncc']['rho_phi']:.2f} top5 {r['ncc']['top5_near']:.2f}", flush=True)
json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"), indent=1)

summ = {"ncc_ref_plane": {k: float(np.mean([x["ncc"][k] for x in rows])) for k in rows[0]["ncc"]}}
for m in ["R"] + list(ARMS):
    by = {}
    for x in rows:
        for p in x[m]:
            by.setdefault(min(p["dist"], 4), []).append(p)
    summ[m] = {f"dist{dd}{'+' if dd == 4 else ''}": {k: float(np.nanmean([p[k] for p in v])) for k in v[0] if k not in ("plane", "dist")}
               | {"n": len(v)} for dd, v in sorted(by.items())}
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
