"""docs/141 §6 step 5 gates for the in-trunk feedback arms (latent/iter_eval.sh outputs under --ev2; R / FT60 from §4 --ev).
  PSNR margin : per subject, X - max(X-ZERO, FT, FT60), m60 PSNR; val = all 90, test = 20 subjects x {af60, hrv60} = 40 bundles (not independent);
                GO needs >= +0.3 dB in >= 70 % of val subjects
  EF          : 20 + 20 test bundles (nnU-Net): |dEF| <= R + 0.3 pp, slope in [0.95, 1.05], VTC NMAE <= R
  holes       : val mean hole fraction <= R
Also reports X - X-ZERO and X - FT paired stats (mean, sd, frac > 0) and the best.pt step's training-val iterates.

    python -m latent.scripts.trunk_gates [--ev temp/owned1/iter_eval] [--ev2 temp/owned1/iter_eval2] --out <json>
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ev", default="temp/owned1/iter_eval")
ap.add_argument("--ev2", default="temp/owned1/iter_eval2")
ap.add_argument("--runs", default="temp/owned1/iter2")
ap.add_argument("--out", default="temp/owned1/iter_eval2/gates.json")
a = ap.parse_args()
FAM = {"loop": ("t_iter", "t_zero"), "inter": ("t_inter", "t_inter_zero"), "conf": ("t_conf", "t_conf_zero")}
ARMS = ["R", "ft60", "t_ft"] + [x for f in FAM.values() for x in f]


def d(arm):
    return f"{a.ev}/{arm}" if arm in ("R", "ft60") else f"{a.ev2}/{arm}"


def val(arm):
    return {r["vi"]: r["m60"] for r in (json.load(open(p)) for p in sorted(glob.glob(f"{d(arm)}/val/*.json")))}


def test(arm):
    return {(r["cohort"], r["subject"]): r["mean"]["m60"]
            for r in (json.load(open(p)) for p in sorted(glob.glob(f"{d(arm)}/test/*/*.json")))}


def ef(arm):
    rows = sum((json.load(open(f"{d(arm)}/ef_{rh}/rows.json")) for rh in ("af60", "hrv60")), [])
    ok = [r for r in rows if r["arms"]["m60"].get("ef") is not None]
    g = np.array([r["arms"]["gt"]["ef"] for r in ok]); p = np.array([r["arms"]["m60"]["ef"] for r in ok])
    return {"n": len(ok), "abs_def": float(np.abs(p - g).mean()), "slope": float(np.polyfit(g, p, 1)[0]),
            "nmae": float(np.mean([r["arms"]["m60"]["nmae"] for r in ok]))}


def paired(x):
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "frac_gt0": float((x > 0).mean()),
            "frac_ge_0p3": float((x >= 0.3).mean())}


out = {}
for split, fn in (("val", val), ("test", test)):
    V = {arm: fn(arm) for arm in ARMS}
    keys = sorted(set.intersection(*(set(v) for v in V.values())))
    ps = {arm: np.array([V[arm][k]["psnr"] for k in keys]) for arm in ARMS}
    o = {"n": len(keys), "psnr": {arm: float(x.mean()) for arm, x in ps.items()},
         "hole": {arm: float(np.mean([V[arm][k]["hole"] for k in keys])) for arm in ARMS}}
    for f, (x, z) in FAM.items():
        o[f] = {"margin": paired(ps[x] - np.maximum.reduce([ps[z], ps["t_ft"], ps["ft60"]])),
                "x_minus_zero": paired(ps[x] - ps[z]), "x_minus_ft": paired(ps[x] - ps["t_ft"]),
                "zero_minus_ft": paired(ps[z] - ps["t_ft"]), "x_minus_R": paired(ps[x] - ps["R"])}
    o["ft_minus_ft60"] = paired(ps["t_ft"] - ps["ft60"])
    out[split] = o
out["ef"] = {arm: ef(arm) for arm in ARMS}
out["iterates"] = {}
for arm in ARMS[2:]:
    step = torch.load(f"{a.runs}/{arm}/best.pt", map_location="cpu", weights_only=False)["step"]
    rows = json.load(open(f"{a.runs}/{arm}/val_rows_{step}.json"))
    ks = sorted(k for k in rows[0] if k.startswith("psnr_it"))
    out["iterates"][arm] = {"best_step": step, "psnr_it": [float(np.mean([r[k] for r in rows])) for k in ks]}
R = out["ef"]["R"]
out["gates"] = {}
for f, (x, _) in FAM.items():
    E = out["ef"][x]
    g = {"margin": out["val"][f]["margin"]["frac_ge_0p3"] >= 0.7, "ef_abs": E["abs_def"] <= R["abs_def"] + 0.3,
         "slope": 0.95 <= E["slope"] <= 1.05, "nmae": E["nmae"] <= R["nmae"], "holes": out["val"]["hole"][x] <= out["val"]["hole"]["R"]}
    out["gates"][f] = {**g, "verdict": "GO" if all(g.values()) else "NO-GO"}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))
