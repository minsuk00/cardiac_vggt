"""docs/141 §5 steps 1 + 2 (frozen R, no training). Same episodes / ridge as latent/scripts/probe_phase_reweight.py.
Step 1, headroom: per frame two labels, the cardiac phase distance to the target |dphi| and the contraction-state
distance |dLV| = |LV(pos_f) - LV(target)| / (max - min of the subject's LV curve) (nnU-Net per-phase LV volumes,
latent/scripts/dump_phase_lv.py; linear between phases as the frames are rendered). Vote re-run with
c' = c0 - alpha * label (TRUE label = oracle; ridge on R's tokens = R's readout). If the |dLV| oracle keeps most of the
|dphi| oracle's +6.5 dB, the headroom is reachable from contraction state; if not, it needs phase identity that
appearance cannot give (systole vs filling at the same cavity size).
Step 2, calibration: true |dphi| + Gaussian noise at several levels -> (within-plane rho, best-alpha dB) -> rho*.

    python -m latent.scripts.probe_headroom --lv temp/owned1/iter2/lv/lv_curves.json --out temp/owned1/iter2/headroom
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
NOISE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)        # x std(|dphi|) over the episode
ap = argparse.ArgumentParser()
ap.add_argument("--lv", default="temp/owned1/iter2/lv/lv_curves.json")
ap.add_argument("--n-train", type=int, default=60)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--out", default="temp/owned1/iter2/headroom")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
LV = json.load(open(a.lv))

rec = {}
_hrv = L.hrv_positions


def _pos(*x):
    rec["pos"] = _hrv(*x)
    return rec["pos"]


L.hrv_positions = _pos


def lv_at(curve, p):
    lo = np.floor(p).astype(int)
    w = p - lo
    c = np.asarray(curve)
    return (1 - w) * c[lo % L.T12] + w * c[(lo + 1) % L.T12]


def rho_planes(pred, true, D, K):
    r = lambda x: torch.argsort(torch.argsort(x.view(D, K), -1), -1).double()  # noqa: E731
    p, t = r(pred), r(true)
    p, t = p - p.mean(1, keepdim=True), t - t.mean(1, keepdim=True)
    return float(((p * t).sum(1) / (p.norm(dim=1) * t.norm(dim=1)).clamp(min=1e-9)).mean())


@torch.no_grad()
def episode_pass(b, seed, curve):
    rec.clear()
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(seed), dev, 60, 60, "seq")
    pos, cand, ref = np.asarray(rec["pos"]), ep["cand"], ep["ref"]
    fp = np.take_along_axis(pos, cand, 1)
    target = float(pos[ref, cand[ref, ep["tslot"]]])
    d = np.abs(fp - target) % L.T12
    dphi = torch.tensor(np.minimum(d, L.T12 - d)).flatten().double()
    rng_lv = max(max(curve) - min(curve), 1.0)
    dlv = torch.tensor(np.abs(lv_at(curve, fp) - lv_at(curve, np.array(target))) / rng_lv).flatten().double()
    keep = {}
    out = base_pass(trunk, head, b, ep, dev, keep=keep)
    tok = torch.cat([keep["outs"][1].float().mean(1), keep["outs"][3].float().mean(1)], 1).cpu().double()
    del keep
    return ep, out, tok, dphi, dlv


def ridge(X, y):
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Z = (X - mu) / sd
    w = torch.linalg.solve(Z.T @ Z + a.lam * len(Z) * torch.eye(Z.shape[1], dtype=Z.dtype), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


vds, tds = L.make_ds(cfg, "val"), L.make_ds(cfg, "train")
tsub = L.Subjects(tds, len(tds.subjects), seeded=True)
X, yp, yl = [], [], []
for n, i in enumerate(np.random.default_rng(0).choice(len(tds.subjects), a.n_train, replace=False)):
    _, _, tok, dphi, dlv = episode_pass(tsub[i], 5000 + int(i), LV["train"][str(int(i))])
    X.append(tok); yp.append(dphi); yl.append(dlv)
    print(f"train {n + 1}/{a.n_train}", flush=True)
X, yp, yl = torch.cat(X), torch.cat(yp), torch.cat(yl)
f_phi, f_lv = ridge(X, yp), ridge(X, yl)
del X

vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
g = torch.Generator().manual_seed(0)
rows = []
for n, vi in enumerate(stratified_indices(vds, 6)):
    ep, (fr, zf, zs, D, d0, c0), tok, dphi, dlv = episode_pass(vsub[vi], 777 + vi, LV["val"][str(int(vi))])
    if ep["heart"] is None or not ep["heart"].any():
        continue
    K = fr.shape[0] // D
    psnr = lambda c: L.heart_psnr(vote(fr, zf, d0, c, zs, D, chunk=IC.VOTE_CHUNK)[0], ep["gt"], ep["heart"])  # noqa: E731
    r = {"subject": int(vi), "base": psnr(c0)}
    sig = {"phi_true": dphi, "lv_true": 6 * dlv, "phi_tok": f_phi(tok), "lv_tok": 6 * f_lv(tok)}  # dLV x6: |dphi|'s range
    for k in range(len(NOISE)):
        sig[f"phi_noise{NOISE[k]}"] = dphi + NOISE[k] * float(dphi.std()) * torch.randn(len(dphi), generator=g, dtype=dphi.dtype)
    r["rho"] = {"tok_phi|phi": rho_planes(sig["phi_tok"], dphi, D, K), "tok_lv|lv": rho_planes(sig["lv_tok"], dlv, D, K),
                "lv|phi": rho_planes(dlv, dphi, D, K)}
    for name, s in sig.items():
        if name.startswith("phi_noise"):
            r["rho"][name] = rho_planes(s, dphi, D, K)
        s = s.float().to(dev)
        for al in ALPHAS:
            r[f"{name}@{al}"] = psnr(c0 - al * s[:, None, None])
    rows.append(r)
    print(f"val {n + 1}/30 base {r['base']:.2f} phi_true@4 {r['phi_true@4.0'] - r['base']:+.2f} "
          f"lv_true@4 {r['lv_true@4.0'] - r['base']:+.2f} rho {r['rho']}", flush=True)
json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)

summ = {"rho": {k: float(np.mean([x["rho"][k] for x in rows])) for k in rows[0]["rho"]}, "gain": {}}
for name in sorted({k.split("@")[0] for k in rows[0] if "@" in k}):
    best = max(ALPHAS, key=lambda al: np.mean([x[f"{name}@{al}"] - x["base"] for x in rows]))
    gg = np.array([x[f"{name}@{best}"] - x["base"] for x in rows])
    summ["gain"][name] = {"best_alpha": best, "gain": float(gg.mean()), "n_ge_0p3": int((gg >= 0.3).sum()), "n": len(gg),
                          "per_alpha": {al: float(np.mean([x[f"{name}@{al}"] - x["base"] for x in rows])) for al in ALPHAS}}
cal = sorted((summ["rho"][f"phi_noise{s}"], summ["gain"][f"phi_noise{s}"]["gain"]) for s in NOISE)
summ["calibration_rho_db"] = cal
hit = [i for i, (_, gn) in enumerate(cal) if gn >= 0.3]        # rho* = lowest rho reaching +0.3 dB, linear between levels
if not hit:
    summ["rho_star_0p3dB"] = None
elif hit[0] == 0:
    summ["rho_star_0p3dB"] = cal[0][0]
else:
    (r0, g0), (r1, g1) = cal[hit[0] - 1], cal[hit[0]]
    summ["rho_star_0p3dB"] = float(r0 + (0.3 - g0) * (r1 - r0) / (g1 - g0))
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
