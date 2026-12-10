"""docs/142 step 1 (frozen R, no training): can feedback amplify a BETTER anchor? Same stratified 30 val episodes and
labels as latent/scripts/probe_headroom.py (seed 777+vi, N=60, seq; |dphi|, |dLV| from the nnU-Net LV curves).
(a) Anchor probe. Anchor confidence c_a = c0 - alpha_s * (|dphi| + s * std(|dphi|) * noise) per frame, at the noise
    levels s whose within-plane rho is ~0.45 / 0.71 / 0.90 / 1.0 (docs/141 §5 step 2; alpha_s = that level's best
    alpha), plus R itself (c_a = c0). Feedback on the anchor: E_self = (I - FULL vote at the landing points) * fov
    (trunk_corrector.feedback 'self'); c_{k+1} = c_a - beta * |E_self(c_k)| (c_0 = c_a), passes 1..3, beta swept.
    Gain BEYOND the anchor = PSNR(c_k) - PSNR(c_a), paired per subject. Positive control: E from the GT volume.
(b) Direction ceiling. c0 - alpha * (6 |dLV| + b * mismatch), mismatch = 1 if the frame's LV is moving the other way
    than the target's (sign of dLV/dphi), on every plane or only on the 3 most basal heart planes (apex at z0).
(c) At R's anchor, E_self vs leave-one-out E ('iter'): c0 - beta * |E|.
GATE 1 (docs/142): feedback adds >= +0.3 dB beyond the anchor at rho <= 0.71 in >= 70 % of subjects.

    python -m latent.scripts.probe_anchor --out temp/owned1/iter2/anchor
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

ANCHORS = {"R": (None, 0.0), "rho45": (2.0, 0.5), "rho71": (1.0, 1.0), "rho90": (0.5, 2.0), "rho100": (0.0, 4.0)}
BETAS = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
PASSES = 3
ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
BDIR = (1.0, 2.0, 4.0)
N_BASAL = 3
ap = argparse.ArgumentParser()
ap.add_argument("--lv", default="temp/owned1/iter2/lv/lv_curves.json")
ap.add_argument("--out", default="temp/owned1/iter2/anchor")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
LV = json.load(open(a.lv))["val"]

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


rows = []
vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
with torch.no_grad():
    for n, vi in enumerate(stratified_indices(vds, 6)):
        rec.clear()
        b = vsub[vi]
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        pos, cand, ref = np.asarray(rec["pos"]), ep["cand"], ep["ref"]
        fp = np.take_along_axis(pos, cand, 1)                                        # (D, K) frame cycle positions
        tgt = float(pos[ref, cand[ref, ep["tslot"]]])
        dd = np.abs(fp - tgt) % L.T12
        dphi = torch.tensor(np.minimum(dd, L.T12 - dd)).flatten().double()
        curve = LV[str(int(vi))]
        rng_lv = max(max(curve) - min(curve), 1.0)
        dlv = torch.tensor(np.abs(lv_at(curve, fp) - lv_at(curve, np.array(tgt))) / rng_lv).flatten().double()
        slope = lambda p: lv_at(curve, p + 0.25) - lv_at(curve, p - 0.25)          # noqa: E731
        mism = torch.tensor((np.sign(slope(fp)) != np.sign(slope(np.array(tgt)))).astype(float)).flatten().double()
        fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev)
        K = fr.shape[0] // D
        d0, c0 = d0.float(), c0.float()
        hp = [p for p in range(D) if ep["heart"][p].any()]
        basal = torch.zeros(D, K, dtype=torch.float64)
        basal[hp[-N_BASAL:]] = 1.0
        basal = basal.flatten()

        def psnr(c):
            return L.heart_psnr(vote(fr, zf, d0, c, zs, D, chunk=IC.VOTE_CHUNK)[0], ep["gt"], ep["heart"])

        def per_frame(s):
            return s.float().to(dev)[:, None, None]

        g = torch.Generator().manual_seed(int(vi))
        noise = torch.randn(len(dphi), generator=g, dtype=dphi.dtype)
        r = {"subject": int(vi), "base": psnr(c0), "anchor": {}, "dir": {}}
        for name, (s, al) in ANCHORS.items():                                           # (a)
            ca = c0 if s is None else c0 - al * per_frame(dphi + s * float(dphi.std()) * noise)
            o = {"P": psnr(ca)}
            for src in ("self", "oracle"):
                for be in BETAS:
                    c = ca
                    for k in range(1, PASSES + 1):
                        E = TC.feedback(fr, zf, d0, c, zs, D, src, ep["gt"])[:, 0].abs()
                        c = ca - be * E
                        o[f"{src}@{be}@{k}"] = psnr(c)
            r["anchor"][name] = o
        for be in BETAS:                                                                 # (c)
            r[f"loo@{be}"] = psnr(c0 - be * TC.feedback(fr, zf, d0, c0, zs, D, "iter")[:, 0].abs())
        labels = {"phi": dphi, "lv": 6 * dlv}                                            # (b)
        for bd in BDIR:
            labels[f"lvdir{bd}"] = 6 * dlv + bd * mism
            labels[f"lvdir{bd}_basal"] = 6 * dlv + bd * mism * basal
        for lab, s in labels.items():
            for al in ALPHAS:
                r["dir"][f"{lab}@{al}"] = psnr(c0 - al * per_frame(s))
        rows.append(r)
        A = r["anchor"]
        print(f"val {n + 1}/30 base {r['base']:.2f} " + " ".join(
            f"{k}:P{A[k]['P'] - r['base']:+.2f}/fb{max(v for kk, v in A[k].items() if kk.startswith('self@')) - A[k]['P']:+.2f}"
            for k in ANCHORS), flush=True)
json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)


def paired(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "frac_ge_0p3": float((x >= 0.3).mean()), "n": len(x)}


summ = {"anchor": {}, "loo_vs_self_at_R": {}, "dir": {}}
for name in ANCHORS:
    o = {"P_minus_R": paired([x["anchor"][name]["P"] - x["base"] for x in rows])}
    for src in ("self", "oracle"):
        keys = [f"{src}@{be}@{k}" for be in BETAS for k in range(1, PASSES + 1)]
        best = max(keys, key=lambda kk: np.mean([x["anchor"][name][kk] - x["anchor"][name]["P"] for x in rows]))
        o[src] = {"best": best, "beyond_anchor": paired([x["anchor"][name][best] - x["anchor"][name]["P"] for x in rows]),
                  "per_key": {kk: float(np.mean([x["anchor"][name][kk] - x["anchor"][name]["P"] for x in rows])) for kk in keys}}
    summ["anchor"][name] = o
for src, fn in (("loo", lambda x, be: x[f"loo@{be}"]), ("self", lambda x, be: x["anchor"]["R"][f"self@{be}@1"])):
    best = max(BETAS, key=lambda be: np.mean([fn(x, be) - x["base"] for x in rows]))
    summ["loo_vs_self_at_R"][src] = {"best_beta": best, "gain": paired([fn(x, best) - x["base"] for x in rows])}
for lab in sorted({k.split("@")[0] for k in rows[0]["dir"]}):
    best = max(ALPHAS, key=lambda al: np.mean([x["dir"][f"{lab}@{al}"] - x["base"] for x in rows]))
    summ["dir"][lab] = {"best_alpha": best, "gain": paired([x["dir"][f"{lab}@{best}"] - x["base"] for x in rows])}
g71 = summ["anchor"]["rho71"]["self"]["beyond_anchor"]
g45 = summ["anchor"]["rho45"]["self"]["beyond_anchor"]
summ["gate1"] = {"rho45": g45["mean"] >= 0.3 and g45["frac_ge_0p3"] >= 0.7, "rho71": g71["mean"] >= 0.3 and g71["frac_ge_0p3"] >= 0.7}
summ["gate1"]["pass"] = summ["gate1"]["rho45"] or summ["gate1"]["rho71"]
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
