"""Goal Step 5 gates (docs/141) from the latent/iter_eval.sh outputs (temp/owned1/iter_eval/<arm>) + training val rows.
  PSNR margin : per val subject (all 90, N=60, heart PSNR) ITER - max(ZERO, FT60), both at the same passes;
                GO needs >= +0.3 dB in >= 70 % of subjects; NO-GO if the mean margin < 0.2 dB
  order       : ITER's psnr_it1..5 at its best.pt step (train_iter val rows, stratified 30) increase
  5 vs 3      : ITER val mean at 5 passes >= 3 passes
  EF          : 20 + 20 test bundles (nnU-Net): |dEF| <= R + 0.3 pp, slope in [0.95, 1.05], VTC NMAE <= R
  holes       : val mean hole fraction <= R

    python -m latent.scripts.iter_gates [--ev temp/owned1/iter_eval] [--runs temp/owned1/iter] --out <json>
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ev", default="temp/owned1/iter_eval")
ap.add_argument("--runs", default="temp/owned1/iter")
ap.add_argument("--out", default="temp/owned1/iter_eval/gates.json")
a = ap.parse_args()


def val(arm):
    return {json.load(open(p))["vi"]: json.load(open(p))["m60"] for p in sorted(glob.glob(f"{a.ev}/{arm}/val/*.json"))}


def ef(arm):
    rows = sum((json.load(open(f"{a.ev}/{arm}/ef_{rh}/rows.json")) for rh in ("af60", "hrv60")), [])
    ok = [r for r in rows if r["arms"]["m60"].get("ef") is not None]
    g = np.array([r["arms"]["gt"]["ef"] for r in ok]); p = np.array([r["arms"]["m60"]["ef"] for r in ok])
    return {"n": len(ok), "abs_def": float(np.abs(p - g).mean()), "slope": float(np.polyfit(g, p, 1)[0]),
            "nmae": float(np.mean([r["arms"]["m60"]["nmae"] for r in ok]))}


V = {arm: val(arm) for arm in ("R", "iter_p3", "iter_p5", "zero_p3", "zero_p5", "ft60")}
subs = sorted(set.intersection(*(set(v) for v in V.values())))
ps = {arm: np.array([V[arm][s]["psnr"] for s in subs]) for arm in V}
out = {"n_val": len(subs), "val_psnr": {arm: float(x.mean()) for arm, x in ps.items()},
       "val_hole": {arm: float(np.mean([V[arm][s]["hole"] for s in subs])) for arm in V}}
for p in (3, 5):
    m = ps[f"iter_p{p}"] - np.maximum(ps[f"zero_p{p}"], ps["ft60"])
    out[f"margin_p{p}"] = {"mean": float(m.mean()), "frac_ge_0p3": float((m >= 0.3).mean()),
                           "iter_minus_R": float((ps[f"iter_p{p}"] - ps["R"]).mean()),
                           "zero_minus_R": float((ps[f"zero_p{p}"] - ps["R"]).mean()), "ft60_minus_R": float((ps["ft60"] - ps["R"]).mean())}
step = torch.load(f"{a.runs}/full_iter/best.pt", map_location="cpu", weights_only=False)["step"]
rows = json.load(open(f"{a.runs}/full_iter/val_rows_{step}.json"))
its = [float(np.mean([r[f"psnr_it{k}"] for r in rows])) for k in range(6)]
out["iterates"] = {"best_step": step, "psnr_it0_5": its, "increasing_1_5": bool(all(np.diff(its[1:]) > 0))}
out["ef"] = {arm: ef(arm) for arm in ("R", "iter_p3", "iter_p5", "zero_p3", "zero_p5", "ft60")}
oracle = sorted(glob.glob(f"{a.runs}/full_oracle/val_rows_*.json"), key=lambda p: int(p.rsplit("_", 1)[1][:-5]))
if oracle:
    r = json.load(open(oracle[-1]))
    out["oracle_last"] = {"file": oracle[-1], "psnr_it0": float(np.mean([x["psnr_it0"] for x in r])),
                          "psnr_it1": float(np.mean([x["psnr_it1"] for x in r]))}
R, I = out["ef"]["R"], out["ef"]["iter_p3"]
g = {"margin": out["margin_p3"]["frac_ge_0p3"] >= 0.7, "order": out["iterates"]["increasing_1_5"],
     "p5_ge_p3": out["val_psnr"]["iter_p5"] >= out["val_psnr"]["iter_p3"],
     "ef_abs": I["abs_def"] <= R["abs_def"] + 0.3, "slope": 0.95 <= I["slope"] <= 1.05, "nmae": I["nmae"] <= R["nmae"],
     "holes": out["val_hole"]["iter_p3"] <= out["val_hole"]["R"]}
out["gates"] = g
out["verdict"] = "GO" if all(g.values()) else ("NO-GO" if out["margin_p3"]["mean"] < 0.2 else "INCONCLUSIVE")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))
