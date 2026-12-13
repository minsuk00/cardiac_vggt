"""docs/148: paired subject bootstrap of the docs/145 §6 item-2 quantities (EF bias and slope per rhythm), which
phase_compare reports only as point estimates. Resamples subjects (both rhythms kept together), recomputes
bias = mean(pred - gt) and slope = polyfit(gt, pred) for every arm on the same resample, and reports arm - ref.

    python latent/scripts/phase_slope_boot.py --arm R_rerun=... --arm R_seed1=... --arm Pvol=... \
        --cache temp/p146/phase_cmp/motion --out temp/p146/phase_cmp/slope_boot.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_compare as PC  # noqa: E402


def stats(cell, arm, subs, rh):
    pts = np.array([(cell[(s, rh)]["ef_gt"], cell[(s, rh)][arm]["ef"]) for s in subs])
    g, p = pts.T
    return (p - g).mean(), np.polyfit(g, p, 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    arms = dict(x.split("=", 1) for x in a.arm)
    cells = {n: PC.load_arm(n, d, a.cache) for n, d in arms.items()}
    # (cell, arm) to score: m60 for every arm, plus q60 (the sweep) where present
    cols = [(n, "m60") for n in cells] + [(n, "q60") for n, c in cells.items() if any(r.get("q60") for r in c.values())]
    subs = sorted(set.intersection(*[{s for (s, rh), r in cells[n].items() if r.get(arm) and r[arm].get("ef") is not None}
                                     for n, arm in cols]))
    subs = [s for s in subs if all((s, rh) in cells[n] for n, _ in cols for rh in PC.RH)]
    rng = np.random.default_rng(0)
    idx = [np.arange(len(subs))] + [rng.integers(0, len(subs), len(subs)) for _ in range(a.n)]
    vals = {}                                                   # (col, rh) -> array (1 + n, 2): bias, slope
    for n, arm in cols:
        for rh in PC.RH:
            vals[(n, arm, rh)] = np.array([stats(cells[n], arm, [subs[i] for i in ii], rh) for ii in idx])
    res = {"n_subjects": len(subs), "point": {}, "diff": {}}
    for (n, arm, rh), v in vals.items():
        res["point"][f"{n}/{arm}/{rh}"] = dict(bias=float(v[0, 0]), slope=float(v[0, 1]))
    for ref in [n for n in cells if n.startswith("R")]:
        for n, arm in cols:
            if n == ref:
                continue
            for rh in PC.RH:
                d = vals[(n, arm, rh)] - vals[(ref, "m60", rh)]
                dab = np.abs(vals[(n, arm, rh)][:, 0]) - np.abs(vals[(ref, "m60", rh)][:, 0])
                res["diff"][f"{n}/{arm} - {ref}/m60 /{rh}"] = dict(
                    bias=float(d[0, 0]), bias_ci=np.percentile(d[1:, 0], [2.5, 97.5]).tolist(),
                    absbias=float(dab[0]), absbias_ci=np.percentile(dab[1:], [2.5, 97.5]).tolist(),
                    slope=float(d[0, 1]), slope_ci=np.percentile(d[1:, 1], [2.5, 97.5]).tolist())
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["diff"].items():
        print(f"{k:38s} |bias| {v['absbias']:+.2f} [{v['absbias_ci'][0]:+.2f},{v['absbias_ci'][1]:+.2f}]  "
              f"slope {v['slope']:+.3f} [{v['slope_ci'][0]:+.3f},{v['slope_ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
