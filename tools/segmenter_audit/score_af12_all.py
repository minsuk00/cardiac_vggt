"""docs/147 §11: every arm of the paper af12 table re-scored with CineMA-acdc vs the stored Task114 values.
Does any arm's ranking or its gap to VGGT (diff1000) change with the segmenter?

Task114 = stored paper values (evaluation/metric_results/test/<cohort>/ef/<arm>.json; read only).
CineMA-acdc = seg_cinema_acdc_s0_af12/ (inputs_af12/, build_af12_inputs.py). Pseudo-truth: EF(arm) vs EF(GT cine),
same segmenter, 12-phase curve; a failure (structure vanishes) is penalised max(EF_gt, 100 - EF_gt).
Outputs: results/af12all_{per_subject,summary,vs_vggt,rank}.csv (new files; af12_*.csv untouched).

Usage (svr env): python tools/segmenter_audit/score_af12_all.py
"""
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
RES = "/home/minsukc/vggt/evaluation/metric_results/test"
SEG = f"{ROOT}/seg_cinema_acdc_s0_af12"
REF = "vggt_final518_diff1000_ep300"
LAB = {"lv": 1, "rv": 3}


def ef_curve(arm, cohort, sid):
    c = {k: [] for k in LAB}
    for t in range(12):
        a = np.asarray(nib.load(f"{SEG}/rec_{arm}__{cohort}__{sid}__t{t:02d}.nii.gz").dataobj)
        for k, l in LAB.items():
            c[k].append((a == l).sum())
    return {k: (np.nan if min(v) <= 0 else (max(v) - min(v)) / max(v) * 100) for k, v in c.items()}


def main():
    man = pd.read_csv(f"{ROOT}/inputs_af12_manifest.csv")
    arms = [c[4:] for c in man.cond.unique() if c != "rec_gt"]
    subj = man[["cohort", "id"]].drop_duplicates()
    rows = []
    for arm in arms:
        for c in subj.cohort.unique():
            for r in json.load(open(f"{RES}/{c}/ef/{arm}.json"))["per_subject"]:
                for k, f, g in (("lv", "ef_breath", "ef_gt"), ("rv", "rv_ef_breath", "rv_ef_gt")):
                    rows.append({"segmenter": "Task114", "arm": arm, "cohort": c, "id": r["subject"], "struct": k,
                                 "ef": r.get(f), "ef_gt": r.get(g)})
    for _, s in subj.iterrows():
        g = ef_curve("gt", s.cohort, s.id)
        for arm in arms:
            e = ef_curve(arm, s.cohort, s.id)
            for k in LAB:
                rows.append({"segmenter": "CineMA-acdc", "arm": arm, "cohort": s.cohort, "id": s.id, "struct": k,
                             "ef": e[k], "ef_gt": g[k]})
    df = pd.DataFrame(rows).astype({"ef": float, "ef_gt": float})
    n = df.groupby(["segmenter", "arm", "struct"]).size()
    assert (n == 180).all(), n[n != 180]
    df = df[df.ef_gt.notna()]
    df["fail"] = df.ef.isna()
    df["abs_pen"] = np.where(df.fail, np.maximum(df.ef_gt, 100 - df.ef_gt), (df.ef - df.ef_gt).abs())
    df["err"] = df.ef - df.ef_gt
    df.to_csv(f"{ROOT}/results/af12all_per_subject.csv", index=False)

    s = df.groupby(["segmenter", "struct", "arm"]).agg(n=("id", "size"), fail=("fail", "sum"),
                                                      mae_pen=("abs_pen", "mean"), medae=("abs_pen", "median"),
                                                      bias=("err", "mean")).reset_index()
    s.to_csv(f"{ROOT}/results/af12all_summary.csv", index=False)

    vs = []
    for (seg, st), g in df.groupby(["segmenter", "struct"]):
        p = g.assign(k=g.cohort + "|" + g.id).pivot_table(index="k", columns="arm", values="abs_pen")
        for arm in arms:
            if arm == REF:
                continue
            d = (p[arm] - p[REF]).dropna()
            vs.append({"segmenter": seg, "struct": st, "arm": arm, "n": len(d), "arm_minus_vggt": d.mean(),
                       "p": wilcoxon(d).pvalue})
    vs = pd.DataFrame(vs).sort_values("p")
    m = len(vs)
    vs["p_holm"] = np.minimum(1, np.maximum.accumulate(vs.p.values * (m - np.arange(m))))
    vs = vs.sort_values(["struct", "arm", "segmenter"])
    vs.to_csv(f"{ROOT}/results/af12all_vs_vggt.csv", index=False)

    rk = []
    for st in LAB:
        t = s[s.struct == st].pivot_table(index="arm", columns="segmenter", values="mae_pen")
        rk.append(t.assign(rank_T114=t["Task114"].rank(), rank_CineMA=t["CineMA-acdc"].rank(), struct=st,
                           spearman=spearmanr(t["Task114"], t["CineMA-acdc"]).correlation).reset_index())
    rk = pd.concat(rk)
    rk.to_csv(f"{ROOT}/results/af12all_rank.csv", index=False)

    pd.set_option("display.width", 220)
    print(rk.round(2).to_string(index=False))
    print(vs.pivot_table(index=["struct", "arm"], columns="segmenter", values=["arm_minus_vggt", "p_holm"]).round(3).to_string())


if __name__ == "__main__":
    main()
