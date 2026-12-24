"""docs/147 §11: re-score every latent-fusion vote arm (N = 60) with CineMA-acdc and check whether the ARM RANKING
(docs/138-143, all Task114) changes. Task114 numbers are read from the stored eval masks, never rewritten.

Per arm (extract_vote.sh <ARM> "gt m60" -> /tmp/$USER/vote<ARM>; run_cinema.py --ckpt acdc --set vote<ARM>):
  - gt volumes must be byte-identical to R's (md5, every file) -> R's gt segmentations are reused;
  - Task114 LV EF recomputed from the arm's stored masks must equal its rows.json (720/720);
  - EF / failure-penalised |dEF| vs GT cine, same segmenter, per subject-rhythm (n = 179 x 2, C2J0K3 excluded).
Outputs: results/vote_arms_{per_subject,summary,vs_R,rank}.csv

Usage (svr env): python tools/segmenter_audit/score_vote_arms.py [--volumes]
"""
import argparse
import glob
import hashlib
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
RES = f"{ROOT}/results"
TMP = f"/tmp/{os.environ['USER']}"
ARMS = ["R", "R336", "R518", "C2", "L", "Rref", "R224i518", "R224s518", "R_seed1", "R336_seed1"]
SEGS = ["Task114", "CineMA-acdc"]
LAB = {"lv": 1, "rv": 3}
EXCLUDE = {"MNMs_C2J0K3"}


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def one(r):
    vv = float(np.prod(nib.load(r["inp"]).header.get_zooms()[:3])) / 1000.0
    out = {"case": r["case"], "arm": r["arm"]}
    for seg, p in (("Task114", r["seg114"]), ("CineMA-acdc", r["segc"])):
        a = np.asarray(nib.load(p).dataobj)
        for s, l in LAB.items():
            out[f"{seg}|{s}_ml"] = float((a == l).sum() * vv)
    return out


def volumes():
    rows = []
    for arm in ARMS[1:]:
        man = pd.read_csv(f"{ROOT}/inputs_vote{arm}_manifest.csv")
        assert set(man.n) == {"m60"} and len(man) == 21600, (arm, len(man))
        # gt identity vs R, every file
        for td in sorted(glob.glob(f"{TMP}/vote{arm}/*/")):
            t = os.path.basename(td.rstrip("/"))
            fs = sorted(glob.glob(f"{td}/ef_in/*__gt__*_0000.nii.gz"))
            assert fs, (arm, t)
            for f in fs:
                assert md5(f) == md5(f"{TMP}/voteR/{t}/ef_in/{os.path.basename(f)}"), (arm, f)
        man["arm"] = arm
        man["segc"] = [f"{ROOT}/seg_cinema_acdc_s0_vote{arm}/{t}/{c}.nii.gz" for t, c in zip(man.task, man.case)]
        rows.append(man)
        print(arm, "gt identical to R; m60 rows", len(man), flush=True)
    man = pd.concat(rows)
    with Pool(4) as p:
        out = p.map(one, man.to_dict("records"), chunksize=100)
    df = man[["case", "arm", "task", "cohort", "id", "n", "t"]].merge(pd.DataFrame(out), on=["case", "arm"])
    assert len(df) == len(man)
    df.to_csv(f"{RES}/vote_arms_volumes.csv", index=False)
    print(len(df), "arm volumes scored")


def ef_of(c):
    c = np.asarray(c, float)
    return np.nan if c.min() <= 0 else (c.max() - c.min()) / c.max() * 100.0


def analyse():
    r = pd.read_csv(f"{RES}/vote_R_volumes.csv")
    r["arm"] = "R"
    a = pd.read_csv(f"{RES}/vote_arms_volumes.csv")
    gt = r[r.n == "gt"]
    v = pd.concat([gt.assign(arm="gt"), r[r.n == "m60"], a])
    v = v[~v.id.isin(EXCLUDE)].sort_values(["arm", "cohort", "id", "t"])
    assert (v.groupby(["arm", "cohort", "id"]).size() == 60).all()
    e = []
    for (arm, coh, sid), g in v.groupby(["arm", "cohort", "id"]):
        for seg in SEGS:
            for s in LAB:
                e.append({"arm": arm, "cohort": coh, "rhythm": coh.split("_")[1], "id": sid, "segmenter": seg,
                          "struct": s, "ef": ef_of(g[f"{seg}|{s}_ml"])})
    e = pd.DataFrame(e)

    # verify Task114 LV EF == each arm's stored rows.json
    for arm in ARMS:
        chk = []
        for f in sorted(os.listdir(f"{TMP}/vote{arm}")):
            for row in json.load(open(f"{TMP}/vote{arm}/{f}/rows.json")):
                x = row["arms"]["m60"]["ef"]
                chk.append({"cohort": "_".join(f.split("_")[:2]), "id": row["subject"], "stored": np.nan if x is None else x})
        chk = pd.DataFrame(chk)
        chk = chk[~chk.id.isin(EXCLUDE)].merge(e[(e.arm == arm) & (e.segmenter == "Task114") & (e.struct == "lv")],
                                              on=["cohort", "id"])
        d = (chk.stored - chk.ef).abs().fillna(0)
        assert len(chk) == 358 and (d < 1e-6).all() and (chk.stored.isna() == chk.ef.isna()).all(), (arm, d.max())
    print(f"verify: Task114 LV EF == stored rows.json for all {len(ARMS)} arms (358 each)")

    g = e[e.arm == "gt"].rename(columns={"ef": "ef_gt"}).drop(columns="arm")
    w = e[e.arm != "gt"].merge(g, on=["cohort", "rhythm", "id", "segmenter", "struct"])
    w["fail"] = w.ef.isna() & w.ef_gt.notna()
    w = w[w.ef_gt.notna()]
    w["abs_pen"] = np.where(w.fail, np.maximum(w.ef_gt, 100 - w.ef_gt), (w.ef - w.ef_gt).abs())
    w["err"] = w.ef - w.ef_gt
    w.to_csv(f"{RES}/vote_arms_per_subject.csv", index=False)

    s = w.groupby(["segmenter", "struct", "arm"]).agg(n=("id", "size"), fail=("fail", "sum"), mae_pen=("abs_pen", "mean"),
                                                     medae=("abs_pen", "median"), bias=("err", "mean")).reset_index()
    s.to_csv(f"{RES}/vote_arms_summary.csv", index=False)

    # each arm vs R, under each segmenter: does the sign / significance change?
    vs = []
    for (seg, st), gg in w.groupby(["segmenter", "struct"]):
        p = gg.assign(k=gg.cohort + "|" + gg.id).pivot_table(index="k", columns="arm", values="abs_pen")
        for arm in ARMS[1:]:
            d = (p[arm] - p["R"]).dropna()
            vs.append({"segmenter": seg, "struct": st, "arm": arm, "n": len(d), "delta_vs_R": d.mean(),
                       "p": wilcoxon(p[arm], p["R"]).pvalue})
    vs = pd.DataFrame(vs).sort_values("p")
    m = len(vs)
    vs["p_holm"] = np.minimum(1, np.maximum.accumulate(vs.p.values * (m - np.arange(m))))
    vs = vs.sort_values(["struct", "arm", "segmenter"])
    vs.to_csv(f"{RES}/vote_arms_vs_R.csv", index=False)

    # rank agreement of arms between segmenters
    rk = []
    for st in LAB:
        t = s[s.struct == st].pivot_table(index="arm", columns="segmenter", values="mae_pen")
        rho = spearmanr(t["Task114"], t["CineMA-acdc"]).correlation
        t = t.assign(rank_T114=t["Task114"].rank(), rank_CineMA=t["CineMA-acdc"].rank())
        rk.append(t.reset_index().assign(struct=st, spearman=rho))
    rk = pd.concat(rk)
    rk.to_csv(f"{RES}/vote_arms_rank.csv", index=False)

    pd.set_option("display.width", 220)
    print(rk.round(2).to_string(index=False))
    sv = vs.pivot_table(index=["struct", "arm"], columns="segmenter", values=["delta_vs_R", "p_holm"])
    print(sv.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", action="store_true")
    a = ap.parse_args()
    volumes() if a.volumes else analyse()
