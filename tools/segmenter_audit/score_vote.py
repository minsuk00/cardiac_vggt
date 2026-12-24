"""docs/147 §8: does the latent-fusion vote arm R (all frames, N = 60) keep its EF under a segmenter swap?

Inputs: inputs_voteR_manifest.csv (gt + m60 volumes, 60 phases, 180 test subjects x {af60, hrv60}),
Task114 segs = the stored eval segs (extract_vote.sh), CineMA segs = seg_cinema_{acdc,mnms}_s0_voteR/.
No expert labels exist for these rhythm-warped phases, so the reference is pseudo-truth:
EF(m60) vs EF(gt) under the SAME segmenter (what the vote docs report, with Task114).

Pass 1 (--volumes): per volume x segmenter: LV/MYO/RV mL + pairwise Dice between segmenters
  -> results/vote_R_volumes.csv
Pass 2 (default): EF per (rhythm, subject, n, segmenter, struct) from the 60-phase curve; undefined if the
  structure vanishes at any phase (ef_dice.ef_of rule) -> counted as a failure and penalised
  max(EF_gt, 100 - EF_gt). Verifies Task114 LV EF == the stored rows.json values.
  -> results/vote_R_{per_subject,summary,paired,agreement,dice}.csv

Usage (svr env): python tools/segmenter_audit/score_vote.py --volumes && python tools/segmenter_audit/score_vote.py
"""
import argparse
import itertools
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
RES = f"{ROOT}/results"
SEGS = ["Task114", "CineMA-acdc", "CineMA-mnms"]
CDIR = {"CineMA-acdc": f"{ROOT}/seg_cinema_acdc_s0_voteR", "CineMA-mnms": f"{ROOT}/seg_cinema_mnms_s0_voteR"}
LAB = {"lv": 1, "myo": 2, "rv": 3}
EXCLUDE = {"MNMs_C2J0K3"}      # in Task114's / CineMA-mnms's training data (M&Ms Training), as in §1


def one(r):
    vv = float(np.prod(nib.load(r["inp"]).header.get_zooms()[:3])) / 1000.0
    segs = {"Task114": r["seg114"], **{k: f"{d}/{r['task']}/{r['case']}.nii.gz" for k, d in CDIR.items()}}
    A = {k: np.asarray(nib.load(p).dataobj) for k, p in segs.items()}
    out = {"case": r["case"]}
    for k, a in A.items():
        for s, l in LAB.items():
            out[f"{k}|{s}_ml"] = float((a == l).sum() * vv)
    for x, y in itertools.combinations(SEGS, 2):
        for s, l in LAB.items():
            a, b = A[x] == l, A[y] == l
            den = a.sum() + b.sum()
            out[f"dice|{x}~{y}|{s}"] = 2 * (a & b).sum() / den if den else np.nan
    return out


def volumes():
    man = pd.read_csv(f"{ROOT}/inputs_voteR_manifest.csv")
    with Pool(4) as p:
        rows = p.map(one, man.to_dict("records"), chunksize=50)
    df = man[["case", "task", "cohort", "id", "n", "t"]].merge(pd.DataFrame(rows), on="case")
    assert len(df) == len(man)
    df.to_csv(f"{RES}/vote_R_volumes.csv", index=False)
    print(len(df), "volumes scored")


def ef_of(c):
    c = np.asarray(c, float)
    return np.nan if c.min() <= 0 else (c.max() - c.min()) / c.max() * 100.0


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def analyse():
    v = pd.read_csv(f"{RES}/vote_R_volumes.csv")
    v["rhythm"] = v.cohort.str.split("_").str[1]
    v["source"] = v.cohort.str.split("_").str[0]
    v = v.sort_values(["cohort", "id", "n", "t"])
    assert (v.groupby(["cohort", "id", "n"]).size() == 60).all()

    # per-subject EFs
    rows = []
    for (coh, sid, n), g in v.groupby(["cohort", "id", "n"]):
        for seg in SEGS:
            for s in ("lv", "rv"):
                rows.append({"cohort": coh, "rhythm": coh.split("_")[1], "source": coh.split("_")[0], "id": sid,
                             "n": n, "segmenter": seg, "struct": s, "ef": ef_of(g[f"{seg}|{s}_ml"]),
                             "min_ml": g[f"{seg}|{s}_ml"].min()})
    e = pd.DataFrame(rows)

    # verification: Task114 LV EF must equal the stored eval rows.json (same segs, same rule)
    chk = []
    for f in sorted(os.listdir(f"/tmp/{os.environ['USER']}/voteR")):
        for r in json.load(open(f"/tmp/{os.environ['USER']}/voteR/{f}/rows.json")):
            for n in ("gt", "m60"):
                chk.append({"cohort": "_".join(f.split("_")[:2]), "id": r["subject"], "n": n,
                            "stored": np.nan if r["arms"][n]["ef"] is None else r["arms"][n]["ef"]})
    chk = pd.DataFrame(chk).merge(e[(e.segmenter == "Task114") & (e.struct == "lv")], on=["cohort", "id", "n"])
    d = (chk.stored - chk.ef).abs()
    assert len(chk) == 720 and (d.fillna(0) < 1e-6).all() and (chk.stored.isna() == chk.ef.isna()).all(), d.max()
    print(f"verify: Task114 LV EF == stored rows.json for {len(chk)}/720 (max |d| {d.max():.2e})")

    e = e[~e.id.isin(EXCLUDE)]
    # exact (no cartesian fill-in): one row per (subject-rhythm, segmenter, struct), NaN EF kept as a failure
    w = e.set_index(["cohort", "rhythm", "source", "id", "segmenter", "struct", "n"]).ef.unstack("n").reset_index()
    assert len(w) == 2 * 179 * len(SEGS) * 2, len(w)
    w = w.rename(columns={"gt": "ef_gt", "m60": "ef_m60"})     # "gt" would shadow DataFrame.gt
    w["fail"] = w.ef_m60.isna() & w.ef_gt.notna()
    w["gt_fail"] = w.ef_gt.isna()
    pen = np.maximum(w.ef_gt, 100 - w.ef_gt)
    w["err"] = w.ef_m60 - w.ef_gt
    w["abs_pen"] = np.where(w.fail, pen, w.err.abs())
    w.to_csv(f"{RES}/vote_R_per_subject.csv", index=False)

    summ = []
    for (rh, seg, s), g in w.groupby(["rhythm", "segmenter", "struct"]):
        ok = g[~g.gt_fail]
        lo, hi = boot_ci(ok.abs_pen)
        r = np.corrcoef(ok.ef_gt[~ok.fail], ok.ef_m60[~ok.fail])[0, 1]
        sl = np.polyfit(ok.ef_gt[~ok.fail], ok.ef_m60[~ok.fail], 1)[0]
        summ.append({"rhythm": rh, "segmenter": seg, "struct": s, "n": len(ok), "gt_fail": int(g.gt_fail.sum()),
                     "m60_fail": int(ok.fail.sum()), "gt_ef_mean": ok.ef_gt.mean(), "mae_pen": ok.abs_pen.mean(),
                     "ci_lo": lo, "ci_hi": hi, "medae": ok.abs_pen.median(), "bias": ok.err.mean(),
                     "slope": sl, "r": r, "n_gt15": int((ok.abs_pen > 15).sum())})
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{RES}/vote_R_summary.csv", index=False)

    # paired segmenter comparisons on the same subjects (penalised |err|); Holm over all tests
    pt = []
    for (rh, s), g in w.groupby(["rhythm", "struct"]):
        p = g.pivot_table(index="id", columns="segmenter", values="abs_pen")
        gtf = g[g.gt_fail].id.unique()
        p = p.drop(index=[i for i in gtf if i in p.index]).dropna()
        for a, b in itertools.combinations(SEGS, 2):
            dlt = p[a] - p[b]
            lo, hi = boot_ci(dlt)
            pt.append({"rhythm": rh, "struct": s, "a": a, "b": b, "n": len(dlt), "mean_delta": dlt.mean(),
                       "ci_lo": lo, "ci_hi": hi, "p": wilcoxon(p[a], p[b]).pvalue})
    pt = pd.DataFrame(pt).sort_values("p")
    m = len(pt)
    pt["p_holm"] = np.minimum(1, np.maximum.accumulate(pt.p.values * (m - np.arange(m))))
    pt.sort_values(["rhythm", "struct", "a", "b"]).to_csv(f"{RES}/vote_R_paired.csv", index=False)

    # inter-segmenter EF agreement on the same volumes: gt vs m60 (does the recon make segmenters disagree more?)
    ag = []
    for (rh, n, s), g in e.groupby(["rhythm", "n", "struct"]):
        p = g.pivot_table(index="id", columns="segmenter", values="ef")
        for a, b in itertools.combinations(SEGS, 2):
            dd = (p[a] - p[b]).dropna()
            ag.append({"rhythm": rh, "volume": n, "struct": s, "pair": f"{a} vs {b}", "n": len(dd),
                       "mean_abs_dEF": dd.abs().mean(), "mean_dEF": dd.mean()})
    pd.DataFrame(ag).to_csv(f"{RES}/vote_R_agreement.csv", index=False)

    # per-volume Dice between segmenters, gt vs m60
    vv = v[~v.id.isin(EXCLUDE)]
    dcols = [c for c in vv.columns if c.startswith("dice|")]
    dice = vv.groupby(["rhythm", "n"])[dcols].mean().T
    dice.columns = [f"{rh} {n}" for rh, n in dice.columns]
    dice.index = dice.index.str.removeprefix("dice|")
    dice.index.name = "pair|struct"
    dice.reset_index().to_csv(f"{RES}/vote_R_dice.csv", index=False)

    pd.set_option("display.width", 220)
    print(summ.round(2).to_string(index=False))
    print(pt.round(4).to_string(index=False))
    print(pd.DataFrame(ag).round(2).to_string(index=False))
    print(dice.round(3).to_string())


def figs():
    """figs/vote_R_scatter.png (EF m60 vs gt per segmenter) + figs/vote_R_example_<id>.png (median Task114 LV case,
    af60: gt vs m60 x each segmenter at the gt-curve ED/ES phases, every z-plane)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = pd.read_csv(f"{RES}/vote_R_per_subject.csv")
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    for i, s in enumerate(("lv", "rv")):
        for j, seg in enumerate(SEGS):
            a = ax[i, j]
            for rh, c in (("af60", "#4C72B0"), ("hrv60", "#DD8452")):
                g = w[(w.segmenter == seg) & (w.struct == s) & (w.rhythm == rh)]
                a.scatter(g.ef_gt, g.ef_m60, s=8, alpha=.6, c=c, label=f"{rh}: MAE {g.abs_pen.mean():.1f}")
            a.plot([10, 90], [10, 90], "k--", lw=.8)
            a.set_title(f"{seg} {s.upper()}", fontsize=9); a.legend(fontsize=7)
            a.set_xlabel("EF of GT cine (same segmenter)", fontsize=8); a.set_ylabel("EF of R, N=60", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/vote_R_scatter.png", dpi=110); plt.close(fig)

    v = pd.read_csv(f"{RES}/vote_R_volumes.csv")
    man = pd.read_csv(f"{ROOT}/inputs_voteR_manifest.csv").set_index("case")
    g = w[(w.segmenter == "Task114") & (w.struct == "lv") & (w.rhythm == "af60")].copy()
    g["ae"] = g.abs_pen
    sid = g.sort_values("ae").iloc[len(g) // 2].id
    coh = g[g.id == sid].cohort.iloc[0]
    curve = v[(v.cohort == coh) & (v.id == sid) & (v.n == "gt")].sort_values("t")["Task114|lv_ml"].to_numpy()
    phases = {"ED": int(curve.argmax()), "ES": int(curve.argmin())}
    cols = {1: (0.2, 0.8, 0.2), 2: (1.0, 0.85, 0.1), 3: (0.25, 0.45, 1.0)}
    rowspec = [(fr, n) for fr in phases for n in ("gt", "m60")]
    D = nib.load(man[(man.id == sid) & (man.cohort == coh)].inp.iloc[0]).shape[2]
    fig, ax = plt.subplots(len(rowspec) * (1 + len(SEGS)), D, figsize=(1.3 * D, 1.35 * len(rowspec) * 4))
    k = 0
    for fr, n in rowspec:
        case = man[(man.id == sid) & (man.cohort == coh) & (man.n == n) & (man.t == phases[fr])].index[0]
        r = man.loc[case]
        img = np.asarray(nib.load(r.inp).dataobj, np.float32)
        ys, xs = np.nonzero(img.max(2) > 0)
        box = (slice(max(ys.min() - 4, 0), ys.max() + 5), slice(max(xs.min() - 4, 0), xs.max() + 5))
        segp = {"image": None, "Task114": r.seg114, **{s: f"{CDIR[s]}/{r.task}/{case}.nii.gz" for s in CDIR}}
        for name, p in segp.items():
            lab = None if p is None else np.asarray(nib.load(p).dataobj)
            for z in range(D):
                a = ax[k, z]
                im = img[box[0], box[1], z].T
                a.imshow(im, cmap="gray", vmin=0, vmax=np.percentile(img[img > 0], 99.5) if (img > 0).any() else 1)
                if lab is not None:
                    o = np.zeros(im.shape + (4,))
                    L = lab[box[0], box[1], z].T
                    for l, c in cols.items():
                        o[L == l] = (*c, .45)
                    a.imshow(o)
                a.set_xticks([]); a.set_yticks([])
                if z == 0:
                    a.set_ylabel(f"{fr} {n}\n{name}", fontsize=7)
                if k == 0:
                    a.set_title(f"z{z}", fontsize=7)
            k += 1
    fig.suptitle(f"R (latent fusion vote, N=60) vs GT cine, {coh} {sid} (median Task114 |LV ΔEF|); "
                 f"green LV, yellow MYO, blue RV; apex z0 → base", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/vote_R_example_{sid}.png", dpi=90); plt.close(fig)
    print("figs ->", FIG, sid)


FIG = f"{ROOT}/figs"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", action="store_true")
    ap.add_argument("--figs", action="store_true")
    a = ap.parse_args()
    volumes() if a.volumes else figs() if a.figs else analyse()
