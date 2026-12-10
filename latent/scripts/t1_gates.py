"""docs/142 §8 step 5: T1 (t1_xref) vs its control CTRL (ctrl_ft), R reference. Same stats as latent/scripts/trunk_gates.py;
test rhythms (af60, hrv60) averaged per subject first.

    python latent/scripts/t1_gates.py      # from the worktree root -> temp/owned1/iter_eval3/gates.json
"""
import glob
import json

import numpy as np

D = {"R": "temp/owned1/iter_eval/R", "t_ft": "temp/owned1/iter_eval2/t_ft",
     "ctrl": "temp/owned1/iter_eval3/ctrl_ft", "t1": "temp/owned1/iter_eval3/t1_xref"}


def val(arm):
    return {r["vi"]: r["m60"] for r in (json.load(open(p)) for p in sorted(glob.glob(f"{D[arm]}/val/*.json")))}


def test(arm):
    out = {}
    for p in sorted(glob.glob(f"{D[arm]}/test/*/*.json")):
        r = json.load(open(p))
        out.setdefault(r["subject"], []).append(r["mean"]["m60"])
    return {k: {"psnr": np.mean([x["psnr"] for x in v]), "hole": np.mean([x.get("hole", 0) for x in v])} for k, v in out.items()}


def ef(arm):
    rows = sum((json.load(open(f"{D[arm]}/ef_{rh}/rows.json")) for rh in ("af60", "hrv60")), [])
    ok = [r for r in rows if r["arms"]["m60"].get("ef") is not None]
    g = np.array([r["arms"]["gt"]["ef"] for r in ok]); p = np.array([r["arms"]["m60"]["ef"] for r in ok])
    return {"n": len(ok), "abs_def": float(np.abs(p - g).mean()), "slope": float(np.polyfit(g, p, 1)[0]),
            "nmae": float(np.mean([r["arms"]["m60"]["nmae"] for r in ok]))}


def paired(x):
    rng = np.random.default_rng(0)
    bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return {"mean": round(float(x.mean()), 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
            "frac_gt0": round(float((x > 0).mean()), 2), "frac_ge_0p3": round(float((x >= 0.3).mean()), 2)}


out = {}
for split, fn in (("val", val), ("test", test)):
    V = {a: fn(a) for a in D}
    keys = sorted(set.intersection(*(set(v) for v in V.values())))
    ps = {a: np.array([V[a][k]["psnr"] for k in keys]) for a in D}
    out[split] = {"n": len(keys), "psnr": {a: round(float(x.mean()), 3) for a, x in ps.items()},
                  "hole": {a: float(np.mean([V[a][k]["hole"] for k in keys])) for a in D},
                  "t1_minus_ctrl": paired(ps["t1"] - ps["ctrl"]), "t1_minus_R": paired(ps["t1"] - ps["R"]),
                  "ctrl_minus_R": paired(ps["ctrl"] - ps["R"]), "ctrl_minus_t_ft": paired(ps["ctrl"] - ps["t_ft"])}
out["ef"] = {a: ef(a) for a in D}
R, E, v = out["ef"]["R"], out["ef"]["t1"], out["val"]
out["gates_t1"] = {"margin": v["t1_minus_ctrl"]["frac_ge_0p3"] >= 0.7, "ef_abs": E["abs_def"] <= R["abs_def"] + 0.3,
                   "slope": 0.95 <= E["slope"] <= 1.05, "nmae": E["nmae"] <= R["nmae"], "holes": v["hole"]["t1"] <= v["hole"]["R"]}
json.dump(out, open("temp/owned1/iter_eval3/gates.json", "w"), indent=1)
print(json.dumps(out, indent=1))
