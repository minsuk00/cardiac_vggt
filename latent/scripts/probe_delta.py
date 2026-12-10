"""docs/142 §15 Stage A/B (goal 6): can correcting Delta (placement) help once the confidence c is good? Frozen R, no
training. Same stratified 30 val episodes as probe_anchor.py (seed 777+vi, N=60, seq).
Anchors: c = rho71 oracle anchor (probe_anchor ANCHORS["rho71"]: c0 - 1.0 * (|dphi| + std * noise)) and R's own c0.
Delta' = Delta_R + CAP * tanh(up(phi) / CAP), phi a per-frame 3-ch control grid (G x G, mm, init 0) bicubic-upsampled
to 256 (a smooth field, stand-in for a B-spline grid), CAP 6 mm. Each of PASSES detached passes: re-vote V_k (no grad)
with c fixed, then one Adam step on phi of the vote-weighted, heart-masked mean |I_f - Y(p_f(Delta'))|:
  ZERO     : Delta_R (no passes)
  ORACLE   : Y = the GT volume (ENS-style residual against the truth; the placement ceiling of this residual)
  SELF     : Y = V_k, the current full vote (GT-free)
  SHUF     : SELF with I_f replaced by I_pi(f), pi a fixed within-plane permutation (equal-compute negative control)
  ORACLE_V : extra sanity ceiling: loss = |V(Delta') - GT| on the heart directly (differentiable vote), not a residual
Metric: heart PSNR of the vote at the last pass vs ZERO, paired per subject; also the per-pass trajectory, the ORACLE
GT residual (must fall), mean |Delta' - Delta_R| (mm, per axis, vote-weighted heart pixels), heart holes.
--tune: the first N_TUNE subjects, every lr, anchor rho71 -> tune.json (lr chosen per arm by mean gain).
GATE A (goal 6): ORACLE - ZERO at rho71 >= +1.0 dB in >= 60 % of subjects.

    python -m latent.scripts.probe_delta --out temp/owned1/iter2/delta_probe --tune
    python -m latent.scripts.probe_delta --out temp/owned1/iter2/delta_probe
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import latent.iter_corrector as IC
import latent.train_splat as TSP
from latent import train as L
from latent.splat_v0 import vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, base_pass, load_base
from vggt.utils.splat import sample_volume

ANCHORS = {"rho71": (1.0, 1.0), "R": None}
ARMS = ("ORACLE", "SELF", "SHUF", "ORACLE_V")
LRS = (0.05, 0.2, 0.8)            # mm per Adam step (first draft 0.05/0.1/0.2: ORACLE best at the top edge)
PASSES, G, CAP, N_TUNE = 30, 32, 6.0, 5
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="temp/owned1/iter2/delta_probe")
ap.add_argument("--tune", action="store_true")
ap.add_argument("--n", type=int, default=30)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
MM = torch.tensor(IC.MM_PER_NORM, device=dev)
rec = {}
_hrv = L.hrv_positions


def _pos(*x):
    rec["pos"] = _hrv(*x)
    return rec["pos"]


L.hrv_positions = _pos
if a.tune:
    plan = {"rho71": {arm: LRS for arm in ARMS}}
    n_sub = N_TUNE
else:
    tune = json.load(open(os.path.join(a.out, "tune.json")))
    plan = {an: {arm: (tune["lr"][arm],) for arm in ARMS} for an in ANCHORS}
    n_sub = a.n


def run_arm(arm, lr, fr, frp, zf, zs, D, d0, c, gt, heart, hfr):
    """-> per-pass PSNR list (pass 0 = Delta_R), final stats."""
    n = fr.shape[0]
    phi = torch.zeros(n, 3, G, G, device=dev, requires_grad=True)
    opt = torch.optim.Adam([phi], lr=lr)
    w, fov = IC.vote_weights(fr, c, D)
    m = (w * fov * hfr).detach()                                                     # vote-weighted heart pixels
    msum = m.sum().clamp(min=1e-6)
    I = frp if arm == "SHUF" else fr

    def delta(p):
        up = F.interpolate(p, size=fr.shape[-1], mode="bicubic", align_corners=True)
        return d0 + (CAP * torch.tanh(up / CAP)).permute(0, 2, 3, 1) / MM

    with torch.no_grad():
        V = vote(fr, zf, d0, c, zs, D, chunk=IC.VOTE_CHUNK)[0]
    psnr = [L.heart_psnr(V, gt, heart)]
    gres = []
    for k in range(PASSES):
        d = delta(phi)
        if arm == "ORACLE_V":
            Vg = vote(fr, zf, d, c, zs, D, chunk=None)[0]
            loss = ((Vg - gt).abs() * heart).sum() / heart.sum().clamp(min=1)
        else:
            Y = gt if arm == "ORACLE" else V
            y = sample_volume(Y[None], IC.landing(zf, d).reshape(1, -1, 3), zs).view_as(fr)
            loss = ((I - y).abs() * m).sum() / msum
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            d = delta(phi)
            V = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)[0]
            psnr.append(L.heart_psnr(V, gt, heart))
            yg = sample_volume(gt[None], IC.landing(zf, d).reshape(1, -1, 3), zs).view_as(fr)
            gres.append(float(((fr - yg).abs() * m).sum() / msum))
    with torch.no_grad():
        d = delta(phi)
        dd = ((d - d0) * MM).abs()                                                   # mm
        mv = m[..., None]
        shift = (dd * mv).sum((0, 1, 2)) / msum
        _, _, cov = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)
        holes = float(((cov < 1e-6) & heart).sum() / heart.sum().clamp(min=1))
    return {"psnr": psnr, "gt_res": gres, "shift_mm": [float(s) for s in shift], "holes": holes}


rows = []
vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
for n, vi in enumerate(stratified_indices(vds, 6)[:n_sub]):
    t0 = time.time()
    rec.clear()
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    pos, cand, ref = np.asarray(rec["pos"]), ep["cand"], ep["ref"]
    fp = np.take_along_axis(pos, cand, 1)
    tgt = float(pos[ref, cand[ref, ep["tslot"]]])
    dd_ = np.abs(fp - tgt) % L.T12
    dphi = torch.tensor(np.minimum(dd_, L.T12 - dd_)).flatten().double()
    with torch.no_grad():
        fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev)
    fr, d0, c0 = fr.float(), d0.float().detach(), c0.float().detach()
    K = fr.shape[0] // D
    gt = torch.as_tensor(ep["gt"], device=dev).float()
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    hfr = heart.float().repeat_interleave(K, 0)                                      # frame-grid heart mask
    gp = torch.Generator().manual_seed(int(vi))
    perm = torch.cat([p * K + torch.randperm(K, generator=gp) for p in range(D)]).to(dev)
    frp = fr[perm]
    g = torch.Generator().manual_seed(int(vi))
    noise = torch.randn(len(dphi), generator=g, dtype=dphi.dtype)                   # == probe_anchor's draw
    r = {"subject": int(vi), "D": D, "anchors": {}}
    for an, arms in plan.items():
        if ANCHORS[an] is None:
            c = c0
        else:
            s, al = ANCHORS[an]
            c = c0 - al * (dphi + s * float(dphi.std()) * noise).float().to(dev)[:, None, None]
        o = {}
        for arm, lrs in arms.items():
            for lr in lrs:
                o[f"{arm}@{lr}"] = run_arm(arm, lr, fr, frp, zf, zs, D, d0, c, gt, heart, hfr)
        o["ZERO"] = o[next(iter(o))]["psnr"][0]
        r["anchors"][an] = o
    rows.append(r)
    msg = " | ".join(f"{an} ZERO {o['ZERO']:.2f} " + " ".join(f"{k} {v['psnr'][-1] - o['ZERO']:+.2f}"
                                                               for k, v in o.items() if k != "ZERO")
                     for an, o in r["anchors"].items())
    print(f"val {n + 1}/{n_sub} D {D} {msg} | {time.time() - t0:.0f}s", flush=True)
    json.dump(rows, open(os.path.join(a.out, "tune_rows.json" if a.tune else "rows.json"), "w"), indent=1)


def boot_ci(x, nb=2000, seed=0):
    rs = np.random.default_rng(seed)
    bs = [rs.choice(x, len(x)).mean() for _ in range(nb)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def gains(an, key, k=-1):
    return np.array([x["anchors"][an][key]["psnr"][k] - x["anchors"][an]["ZERO"] for x in rows])


if a.tune:
    lr = {arm: max(LRS, key=lambda v: gains("rho71", f"{arm}@{v}").mean()) for arm in ARMS}
    lr["SHUF"] = lr["SELF"]                                                          # equal-compute control of SELF
    out = {"lr": lr, "mean_gain": {f"{arm}@{v}": float(gains("rho71", f"{arm}@{v}").mean()) for arm in ARMS for v in LRS}}
    json.dump(out, open(os.path.join(a.out, "tune.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
else:
    summ = {"n": len(rows), "lr": tune["lr"], "anchors": {}}
    for an in ANCHORS:
        o = {}
        for arm in ARMS:
            key = f"{arm}@{tune['lr'][arm]}"
            g_ = gains(an, key)
            traj = [float(gains(an, key, k).mean()) for k in range(PASSES + 1)]
            o[arm] = {"gain": float(g_.mean()), "median": float(np.median(g_)), "ci95": boot_ci(g_),
                      "frac_ge_1dB": float((g_ >= 1.0).mean()), "frac_ge_0p3": float((g_ >= 0.3).mean()),
                      "best_pass_mean": max(traj), "traj": traj,
                      "gt_res_first_last": [float(np.mean([x["anchors"][an][key]["gt_res"][0] for x in rows])),
                                            float(np.mean([x["anchors"][an][key]["gt_res"][-1] for x in rows]))],
                      "shift_mm": np.mean([x["anchors"][an][key]["shift_mm"] for x in rows], 0).tolist(),
                      "holes": float(np.mean([x["anchors"][an][key]["holes"] for x in rows]))}
        o["ZERO"] = float(np.mean([x["anchors"][an]["ZERO"] for x in rows]))
        summ["anchors"][an] = o
    ora = summ["anchors"]["rho71"]["ORACLE"]
    summ["gateA_psnr"] = {"pass": ora["frac_ge_1dB"] >= 0.6, "gain": ora["gain"],
                          "frac_ge_1dB": ora["frac_ge_1dB"]}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "anchors"}, indent=1))
    for an, o in summ["anchors"].items():
        print(an, "ZERO", round(o["ZERO"], 2), {arm: (round(o[arm]["gain"], 3), o[arm]["ci95"], o[arm]["frac_ge_1dB"])
                                                for arm in ARMS})
