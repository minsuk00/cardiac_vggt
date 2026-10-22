#!/usr/bin/env python
"""docs/138 §8 tables from the full-test N sweep (latent/eval_vote_full.py outputs).

per_source : PSNR / hole / |dEF| / slope / VTC NMAE per model x rhythm x source x N, from <model>/summary.json.
paired     : per-bundle paired differences model - C2 (and L - R) per N, Wilcoxon. Unit = bundle
             (180 subjects x af60/hrv60 = 360, not independent -> p is optimistic).

    python -m latent.vote_full_tables --root temp/owned1/vote_full
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

MODELS = ("R", "L", "C2")
NS = ("m1", "m6", "m12", "m24", "m60")


def per_source(root):
    S = {m: json.load(open(os.path.join(root, m, "summary.json"))) for m in MODELS}
    for rh in ("af60", "hrv60"):
        srcs = sorted(S["R"]["psnr"][rh]["per_source"])
        for src in ["all"] + srcs:
            print(f"\n== {rh} / {src}   (model: PSNR hole |dEF| slope NMAE)")
            for n in NS:
                cells = []
                for m in MODELS:
                    p = S[m]["psnr"][rh]["all" if src == "all" else "per_source"]
                    p = p[n] if src == "all" else p[src][n]
                    e = S[m]["ef"][rh]["all"] if src == "all" else S[m]["ef"][rh]["per_source"][src]
                    e = e.get(n) or {}
                    h = p.get("hole", float("nan"))
                    cells.append(f"{m} {p['psnr']:5.2f} {h:6.4f} {e.get('abs_def', np.nan):5.2f} "
                                 f"{e.get('slope', np.nan):4.2f} {e.get('vtc_nmae', np.nan):5.2f}")
                print(f"{n:4}  " + " | ".join(cells))


def load(root, m):
    out = {}
    for f in glob.glob(f"{root}/{m}/tasks/*/test/*.json"):
        d = json.load(open(f))
        out[(d["cohort"], d["subject"])] = {n: d["mean"][n]["psnr"] for n in NS}
    for f in glob.glob(f"{root}/{m}/tasks/*/ef/rows.json"):
        coh = f.split("/tasks/")[1].split("/")[0].rsplit("_p", 1)[0]
        for r in json.load(open(f)):
            k, g = (coh, r["subject"]), r["arms"]["gt"]["ef"]
            for n in NS:
                a = r["arms"].get(n) or {}
                out[k][n + "_adef"] = abs(a["ef"] - g) if a.get("ef") is not None else np.nan
                out[k][n + "_nmae"] = a["nmae"] if a.get("nmae") is not None else np.nan
    return out


def paired(root):
    M = {m: load(root, m) for m in MODELS}
    keys = sorted(set.intersection(*[set(v) for v in M.values()]))
    print(f"\npaired n = {len(keys)} bundles")
    for x, y in (("R", "C2"), ("L", "C2"), ("L", "R")):
        print(f"\n== {x} - {y}  (mean diff, bundles where {x} is better, Wilcoxon p)")
        for n in NS:
            row = []
            for met, better in (("", 1), ("_adef", -1), ("_nmae", -1)):
                a = np.array([M[x][k][n + met] for k in keys]); b = np.array([M[y][k][n + met] for k in keys])
                ok = ~(np.isnan(a) | np.isnan(b)); d = (a - b)[ok]
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                row.append(f"{(met or '_psnr')[1:]:5} {d.mean():+6.2f} w{int(((better * d) > 0).sum()):3d}/{ok.sum()} p={p:.1e}")
            print(f"{n:4}  " + " | ".join(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="temp/owned1/vote_full")
    a = ap.parse_args()
    per_source(a.root)
    paired(a.root)


if __name__ == "__main__":
    main()
