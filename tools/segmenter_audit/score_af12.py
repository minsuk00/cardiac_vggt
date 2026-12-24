"""Segmenter sensitivity of the paper's af12 EF comparison (docs/147 extension).

Pseudo-truth only (no expert labels for CMRx): per subject, LV/RV EF of the GT cine and of each
recon (eval protocol: 12-phase curve max/min; undefined if the structure vanishes), per segmenter.
Task114 = the stored paper values (evaluation/metric_results/test/<cohort>/ef/<arm>.json,
ef_gt / ef_breath); CineMA = seg_cinema_{mnms,acdc}_s0_af12/.
Outputs results/af12_per_subject.csv, results/af12_summary.csv, results/af12_gap.csv.

Usage (svr env): python tools/segmenter_audit/score_af12.py
"""
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
RES = "/home/minsukc/vggt/evaluation/metric_results/test"
ARMS = ["vggt_final518_diff1000_ep300", "fetal_cmr_4d"]
LV, RV = 1, 3


def ef_curve(seg_dir, arm, cohort, sid, L):
    c = []
    for t in range(12):
        p = f"{ROOT}/{seg_dir}/rec_{arm}__{cohort}__{sid}__t{t:02d}.nii.gz"
        if not os.path.exists(p):
            return None
        c.append((np.asarray(nib.load(p).dataobj) == L).sum())
    c = np.array(c, float)
    return float((c.max() - c.min()) / c.max() * 100) if c.min() > 0 else np.nan


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    man = pd.read_csv(f"{ROOT}/inputs_af12_manifest.csv")
    subj = man[["cohort", "id"]].drop_duplicates()
    rows = []
    # Task114 (paper values)
    for arm in ARMS:
        for c in subj.cohort.unique():
            d = json.load(open(f"{RES}/{c}/ef/{arm}.json"))["per_subject"]
            for r in d:
                rows.append({"segmenter": "Task114", "cohort": c, "id": r["subject"], "arm": arm,
                             "lv_ef": r.get("ef_breath"), "lv_ef_gt": r.get("ef_gt"),
                             "rv_ef": r.get("rv_ef_breath"), "rv_ef_gt": r.get("rv_ef_gt")})
    for seg, sd in (("CineMA-mnms", "seg_cinema_mnms_s0_af12"), ("CineMA-acdc", "seg_cinema_acdc_s0_af12")):
        if not os.path.isdir(f"{ROOT}/{sd}"):
            continue
        for _, s in subj.iterrows():
            g = {k: ef_curve(sd, "gt", s.cohort, s.id, L) for k, L in (("lv", LV), ("rv", RV))}
            for arm in ARMS:
                rows.append({"segmenter": seg, "cohort": s.cohort, "id": s.id, "arm": arm,
                             "lv_ef": ef_curve(sd, arm, s.cohort, s.id, LV), "lv_ef_gt": g["lv"],
                             "rv_ef": ef_curve(sd, arm, s.cohort, s.id, RV), "rv_ef_gt": g["rv"]})
    df = pd.DataFrame(rows).astype({"lv_ef": float, "lv_ef_gt": float, "rv_ef": float, "rv_ef_gt": float})
    df.to_csv(f"{ROOT}/results/af12_per_subject.csv", index=False)
    summ, gaps = [], []
    for (seg, arm), g in df.groupby(["segmenter", "arm"]):
        d = {"segmenter": seg, "arm": arm, "n": len(g)}
        for k in ("lv", "rv"):
            e = (g[f"{k}_ef"] - g[f"{k}_ef_gt"])
            d[f"{k}_n_fail"] = int(e.isna().sum())
            d[f"{k}_ef_mae"] = float(e.abs().mean())
            d[f"{k}_ef_bias"] = float(e.mean())
        summ.append(d)
    for seg, g in df.groupby("segmenter"):
        v = g[g.arm == ARMS[0]].set_index("id")
        f = g[g.arm == ARMS[1]].set_index("id")
        for k in ("lv", "rv"):
            ref = v[f"{k}_ef_gt"]
            pen = np.maximum(ref, 100 - ref)
            ev = (v[f"{k}_ef"] - ref).abs().fillna(pen)
            ef_ = (f[f"{k}_ef"] - ref.reindex(f.index)).abs().fillna(pen.reindex(f.index))
            dlt = (ev - ef_.reindex(ev.index)).dropna()
            lo, hi = boot_ci(dlt)
            gaps.append({"segmenter": seg, "struct": k.upper(), "n": len(dlt), "vggt_mae": float(ev.mean()),
                         "fetal_mae": float(ef_.mean()), "gap_vggt_minus_fetal": float(dlt.mean()), "ci_lo": lo,
                         "ci_hi": hi, "p": float(stats.wilcoxon(dlt).pvalue), "vggt_better_frac": float((dlt < 0).mean())})
    pd.DataFrame(summ).to_csv(f"{ROOT}/results/af12_summary.csv", index=False)
    gp = pd.DataFrame(gaps)
    gp.to_csv(f"{ROOT}/results/af12_gap.csv", index=False)
    # inter-segmenter agreement on the af12 GT cines (all 5 sources)
    w = df[df.arm == ARMS[0]].pivot_table(index=["cohort", "id"], columns="segmenter", values="lv_ef_gt")
    ag = []
    for a in w.columns:
        for b in w.columns:
            if a < b:
                dd = (w[a] - w[b]).abs()
                for c, x in dd.groupby(level=0):
                    ag.append({"seg_1": a, "seg_2": b, "cohort": c, "n": int(x.notna().sum()),
                               "gt_lv_ef_abs_diff": float(x.mean())})
    pd.DataFrame(ag).to_csv(f"{ROOT}/results/af12_gt_agreement.csv", index=False)
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(summ).round(2).to_string())
        print(gp.round(3).to_string())
        print(pd.DataFrame(ag).round(2).to_string())


if __name__ == "__main__":
    main()
