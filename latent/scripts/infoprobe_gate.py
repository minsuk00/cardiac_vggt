"""docs/142 §16 Stage 1 GATE 1 from latent/scripts/infoprobe.py eval_rows.json (seeds averaged per subject).
    python -m latent.scripts.infoprobe_gate --out temp/owned1/iter3/infoprobe
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="temp/owned1/iter3/infoprobe")
a = ap.parse_args()
rows = json.load(open(os.path.join(a.out, "eval_rows.json")))
ARMS = ("SELF", "NOFB", "SHUF", "GT")


def boot(x, nb=10000, seed=0):
    g = np.random.default_rng(seed)
    m = g.choice(x, (nb, len(x))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def per(r, arm, key):
    v = [x[key] for k, x in r["arms"].items() if k.split("_s")[0] == arm]
    return float(np.mean(v)) if v else np.nan


tab = {arm: {k: np.array([per(r, arm, k) for r in rows]) for k in ("ev", "psnr")} for arm in ARMS}
R = np.array([r["R"] for r in rows]); TRUE = np.array([r["TRUE"] for r in rows])
out = {"n": len(rows), "TRUE_gain": float((TRUE - R).mean()), "arms": {}, "pairs": {}}
for arm in ARMS:
    g = tab[arm]["psnr"] - R
    ok = ~np.isnan(g)
    out["arms"][arm] = {"ev": float(np.nanmean(tab[arm]["ev"])), "gain": float(g[ok].mean()), "gain_ci": boot(g[ok]),
                        "frac_gt0": float((g[ok] > 0).mean()), "n": int(ok.sum())}
for x, y in (("SELF", "NOFB"), ("SELF", "SHUF"), ("GT", "NOFB"), ("NOFB", "SHUF")):
    for k in ("ev", "psnr"):
        d = tab[x][k] - tab[y][k]
        d = d[~np.isnan(d)]
        out["pairs"][f"{x}-{y}:{k}"] = {"mean": float(d.mean()), "ci": boot(d), "frac_gt0": float((d > 0).mean()),
                                        "frac_ge_0p3": float((d >= 0.3).mean()), "n": len(d)}
p = out["pairs"]
out["gate1"] = {"ev_gain_ci_gt0": p["SELF-NOFB:ev"]["ci"][0] > 0,
                "psnr_ge_0p3_in_half": p["SELF-NOFB:psnr"]["frac_ge_0p3"] >= 0.5,
                "self_gt_shuf": p["SELF-SHUF:psnr"]["mean"] > 0 and p["SELF-SHUF:ev"]["mean"] > 0,
                "probe_valid_gt_beats_nofb": p["GT-NOFB:psnr"]["ci"][0] > 0.3}
out["gate1"]["pass"] = all(out["gate1"][k] for k in ("ev_gain_ci_gt0", "psnr_ge_0p3_in_half", "self_gt_shuf"))
json.dump(out, open(os.path.join(a.out, "gate1.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
