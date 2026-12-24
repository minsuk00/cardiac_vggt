#!/usr/bin/env python
"""docs/138 §8 tables from the full-test N sweep (latent/eval_vote_full.py outputs).

per_source : PSNR / hole / |dEF| / slope / VTC NMAE per model x rhythm x source x N, from <model>/summary_v5*.json.
paired     : per-bundle paired differences model - C2 (and L - R) per N, Wilcoxon. Unit = bundle
             (split v5: 144 subjects x af60/hrv60 = 288, not independent -> p is optimistic).

    python -m latent.vote_full_tables --root temp/owned1/vote_full
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))
import paths                                                                      # noqa: E402

MODELS = ("R", "L", "C2")
NS = ("m1", "m6", "m12", "m24", "m60")
EF = "ef"          # per-task EF dir, set by --ef


def per_source(root):
    sfx = "" if EF == "ef" else EF[2:]       # ef_cinema_acdc -> summary_v5_cinema_acdc.json (docs/147 §16)
    S = {m: json.load(open(os.path.join(root, m, f"summary_v5{sfx}.json"))) for m in MODELS}   # eval_vote_full merge, v5 test
    for rh in ("af60", "hrv60"):
        srcs = sorted(S[MODELS[0]]["psnr"][rh]["per_source"])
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
        out[(d["cohort"], d["subject"])] = {**{n: d["mean"][n]["psnr"] for n in NS},
                                            **{n + "_hole": d["mean"][n].get("hole", np.nan) for n in NS},
                                            **{n + "_sec": d["mean"][n].get("sec_wall", np.nan) for n in NS}}
    for f in glob.glob(f"{root}/{m}/tasks/*/{EF}/rows.json"):
        coh = f.split("/tasks/")[1].split("/")[0].rsplit("_p", 1)[0]
        for r in json.load(open(f)):
            k, g = (coh, r["subject"]), r["arms"]["gt"]["ef"]
            for n in NS:
                a = r["arms"].get(n) or {}
                out[k][n + "_adef"] = abs(a["ef"] - g) if a.get("ef") is not None else np.nan
                out[k][n + "_nmae"] = a["nmae"] if a.get("nmae") is not None else np.nan
    qc = paths.qc_excluded()        # -> split v5's test: tasks were run on v2's 180 test subjects
    return {k: v for k, v in out.items() if k[1] not in qc}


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


def by_subject(M):
    """Bundle -> subject unit (docs/139): average a subject's af60 + hrv60 bundles (NaN-aware), so the paired
    test has n = 180 independent subjects instead of 360 correlated bundles."""
    acc = {}
    for (coh, subj), v in M.items():
        acc.setdefault(subj, []).append(v)
    return {s: {k: float(np.nanmean(x)) if np.isfinite(x := [v[k] for v in vs]).any() else np.nan for k in vs[0]}
            for s, vs in acc.items() if len(vs) == 2}


def paired_r3(root, models, ref):
    """docs/139: each model - ref per N, bundle (n = 360) and subject (n = 180) level, Wilcoxon."""
    B = {m: load(root, m) for m in (ref, *models)}
    for unit, M in (("bundle", B), ("subject", {m: by_subject(v) for m, v in B.items()})):
        for x in models:
            keys = sorted(set(M[x]) & set(M[ref]))
            print(f"\n== {x} - {ref}  [{unit}, n = {len(keys)}]  (mean diff, units where {x} is better, Wilcoxon p)")
            for n in NS:
                row = []
                for met, better in (("", 1), ("_adef", -1), ("_nmae", -1), ("_hole", -1)):
                    a = np.array([M[x][k][n + met] for k in keys]); b = np.array([M[ref][k][n + met] for k in keys])
                    ok = ~(np.isnan(a) | np.isnan(b)); d = (a - b)[ok]
                    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                    row.append(f"{(met or '_psnr')[1:]:5} {d.mean():+7.3f} w{int(((better * d) > 0).sum()):3d}/{ok.sum()} p={p:.1e}")
                print(f"{n:4}  " + " | ".join(row))
    print("\n== s/volume (sec_wall, mean over bundles)")
    for m in (ref, *models):
        print(f"{m:9} " + "  ".join(f"{n} {np.nanmean([v[n + '_sec'] for v in B[m].values()]):6.2f}" for n in NS))


def main():
    global MODELS, EF
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="temp/owned1/vote_full")
    ap.add_argument("--ef", default="ef_cinema_acdc", help="per-task EF dir: ef (Task114) | ef_cinema_acdc (CineMA, docs/147 §16; R/L/C2 only)")
    ap.add_argument("--r3", default="", help="docs/139: comma list of models to pair against --ref (e.g. Rref,R224s518)")
    ap.add_argument("--ref", default="R")
    a = ap.parse_args()
    EF = a.ef
    if a.r3:
        models = a.r3.split(",")
        MODELS = (a.ref, *models, "C2")
        per_source(a.root)
        paired_r3(a.root, models, a.ref)
        return
    per_source(a.root)
    paired(a.root)


if __name__ == "__main__":
    main()
