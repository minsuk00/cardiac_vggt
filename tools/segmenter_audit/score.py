"""Score every segmenter x condition against the expert labels (docs/147, step 4).

Reference ("truth") = EXPERT labels:
  * volumes/EF from the NATIVE-grid expert labels (aligned_subjects.csv);
  * Dice/HD95 against the expert labels mapped into the canonical frame (aligned/<id>/lab_*.nii.gz).
GT conditions (gtfull, gtroi, blur*): the segmenter sees the expert-labelled ED and ES frames
  -> EF = (EDV - ESV) / EDV from those two segs.
Recon conditions (rec_<arm>): 12 gated phases, EF = eval protocol (curve max/min, ef_dice.ef_of);
  Dice at t00 (= expert ED frame) always, at ES only when ES lies on the 12-grid.
Also: the paper-style pseudo-truth error EF(rec_arm) - EF(rec_gt) with the SAME segmenter, and
inter-segmenter agreement on recons.

Usage (svr env): python tools/segmenter_audit/score.py
"""
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
SEGS = {"Task114": "seg_task114_3d_fullres", "CineMA-mnms": "seg_cinema_mnms_s0",
        "CineMA-acdc": "seg_cinema_acdc_s0",
        # controls: CineMA's own crop centring on the EXPERT ED LV bbox (not deployable; gtfull/gtroi only)
        "CineMA-mnms-LVc": "seg_cinema_mnms_s0_lvcenter", "CineMA-acdc-LVc": "seg_cinema_acdc_s0_lvcenter"}
LV, MYO, RV = 1, 2, 3
NAMES = {LV: "LV", MYO: "MYO", RV: "RV"}
GT_CONDS = ["gtfull", "gtroi", "blurip1", "blurip2", "blurip3", "blurtp1", "blurtp2"]
REC_ARMS = ["gt", "vggt_final518_diff1000_ep300", "fetal_cmr_4d", "svrtk3d_scatter"]
NEAR_EMPTY = 0.10   # LV/RV seg < 10 % of the expert volume at that frame


def load(p):
    im = nib.load(p)
    return np.asarray(im.dataobj), float(np.prod(im.header.get_zooms()[:3]))


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else np.nan


def hd95(a, b, sp):
    if not a.any() or not b.any():
        return np.nan
    sa, sb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    da = distance_transform_edt(~sb, sampling=sp)[sa]
    db = distance_transform_edt(~sa, sampling=sp)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def ef(edv, esv):
    """EF %, NaN when the structure vanishes (ESV <= 0) — same rule as ef_dice.ef_of."""
    if esv is None or not edv or edv <= 0 or esv <= 0:
        return np.nan
    return float((edv - esv) / edv * 100)


def gt_rows(subs, seg_name, seg_dir):
    rows = []
    for _, r in subs.iterrows():
        exp_lab = {fr: np.asarray(nib.load(f"{ROOT}/aligned/{r.id}/lab_{fr}.nii.gz").dataobj) for fr in ("ED", "ES")}
        sp = nib.load(f"{ROOT}/aligned/{r.id}/lab_ED.nii.gz").header.get_zooms()[:3]
        for cond in GT_CONDS:
            row = {"segmenter": seg_name, "cond": cond, "id": r.id, "source": r.source}
            ok = True
            vols = {}
            for fr in ("ED", "ES"):
                p = f"{ROOT}/{seg_dir}/{cond}__{r.id}__{fr}.nii.gz"
                if not os.path.exists(p):
                    ok = False
                    break
                s, vox = load(p)
                for L in (LV, MYO, RV):
                    n = NAMES[L]
                    vols[(n, fr)] = (s == L).sum() * vox / 1000
                    row[f"dice_{n}_{fr}"] = dice(s == L, exp_lab[fr] == L)
                    row[f"hd95_{n}_{fr}"] = hd95(s == L, exp_lab[fr] == L, sp)
                for n, k in (("LV", "lv"), ("RV", "rv")):
                    row[f"near_empty_{n}_{fr}"] = vols[(n, fr)] < NEAR_EMPTY * r[f"{k}_{fr.lower()}_native_ml"]
            if not ok:
                continue
            for n, k in (("LV", "lv"), ("RV", "rv")):
                row[f"{k}_edv"], row[f"{k}_esv"] = vols[(n, "ED")], vols[(n, "ES")]
                row[f"{k}_ef"] = ef(vols[(n, "ED")], vols[(n, "ES")])
                row[f"{k}_ef_exp"] = ef(r[f"{k}_ed_native_ml"], r[f"{k}_es_native_ml"])
                row[f"{k}_edv_exp"], row[f"{k}_esv_exp"] = r[f"{k}_ed_native_ml"], r[f"{k}_es_native_ml"]
            rows.append(row)
    return rows


def rec_rows(subs, seg_name, seg_dir):
    rows = []
    for _, r in subs.iterrows():
        exp_lab = {fr: np.asarray(nib.load(f"{ROOT}/aligned/{r.id}/lab_{fr}.nii.gz").dataobj) for fr in ("ED", "ES")}
        sp = nib.load(f"{ROOT}/aligned/{r.id}/lab_ED.nii.gz").header.get_zooms()[:3]
        for arm in REC_ARMS:
            paths = [f"{ROOT}/{seg_dir}/rec_{arm}__{r.id}__t{t:02d}.nii.gz" for t in range(12)]
            if not all(os.path.exists(p) for p in paths):
                continue
            segs = [load(p) for p in paths]
            vox = segs[0][1]
            row = {"segmenter": seg_name, "cond": f"rec_{arm}", "id": r.id, "source": r.source,
                   "es_on_grid": bool(r.es_on_grid)}
            for n, L, k in (("LV", LV, "lv"), ("RV", RV, "rv")):
                c = np.array([(s == L).sum() for s, _ in segs], float) * vox / 1000
                row[f"{k}_curve"] = json.dumps(np.round(c, 2).tolist())
                row[f"{k}_edv"], row[f"{k}_esv"] = float(c.max()), float(c.min())
                row[f"{k}_ef"] = ef(c.max(), c.min()) if c.min() > 0 else np.nan
                row[f"{k}_ef_exp"] = ef(r[f"{k}_ed_native_ml"], r[f"{k}_es_native_ml"])
                row[f"{k}_edv_exp"], row[f"{k}_esv_exp"] = r[f"{k}_ed_native_ml"], r[f"{k}_es_native_ml"]
                row[f"near_empty_{n}_any"] = bool(c.min() < NEAR_EMPTY * r[f"{k}_es_native_ml"])
            for L in (LV, MYO, RV):
                n = NAMES[L]
                row[f"dice_{n}_ED"] = dice(segs[0][0] == L, exp_lab["ED"] == L)
                row[f"hd95_{n}_ED"] = hd95(segs[0][0] == L, exp_lab["ED"] == L, sp)
                if r.es_on_grid:
                    j = int(r.es_j)
                    row[f"dice_{n}_ES"] = dice(segs[j][0] == L, exp_lab["ES"] == L)
                    row[f"hd95_{n}_ES"] = hd95(segs[j][0] == L, exp_lab["ES"] == L, sp)
            rows.append(row)
    return rows


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def add_penalised(df):
    """|EF err| with failures (EF undefined: structure vanished) counted, not dropped: the
    penalty is the worst error a 0 %- or 100 %-EF reading could give, max(exp, 100 - exp)."""
    for k in ("lv", "rv"):
        a = (df[f"{k}_ef"] - df[f"{k}_ef_exp"]).abs()
        pen = np.maximum(df[f"{k}_ef_exp"], 100 - df[f"{k}_ef_exp"])
        df[f"{k}_abs_pen"] = a.where(a.notna(), pen)
    return df


def summarise(df, by_source=False):
    out = []
    keys = ["segmenter", "cond"] + (["source"] if by_source else [])
    for key, g in df.groupby(keys):
        d = dict(zip(keys, key), n=len(g))
        for k in ("lv", "rv"):
            e = g[f"{k}_ef"] - g[f"{k}_ef_exp"]
            d[f"{k}_ef_n"] = int(e.notna().sum())
            d[f"{k}_ef_n_fail"] = int(e.isna().sum())          # structure vanished -> EF undefined
            d[f"{k}_ef_mae_pen"] = float(g[f"{k}_abs_pen"].mean())
            d[f"{k}_ef_mae_pen_lo"], d[f"{k}_ef_mae_pen_hi"] = boot_ci(g[f"{k}_abs_pen"])
            d[f"{k}_ef_mae"] = float(e.abs().mean())
            d[f"{k}_ef_medae"] = float(e.abs().median())
            d[f"{k}_ef_mae_lo"], d[f"{k}_ef_mae_hi"] = boot_ci(e.abs())
            d[f"{k}_ef_bias"] = float(e.mean())
            d[f"{k}_ef_gt15"] = int((e.abs() > 15).sum())       # gross failures (|err| > 15 pp)
            # volume biases only where the structure is present at both frames (= ef_dice.vols_of)
            v = g[(g[f"{k}_esv"] > 0) & (g[f"{k}_edv"] > 0)]
            d[f"{k}_vol_n"] = len(v)
            d[f"{k}_edv_bias_ml"] = float((v[f"{k}_edv"] - v[f"{k}_edv_exp"]).mean())
            d[f"{k}_esv_bias_ml"] = float((v[f"{k}_esv"] - v[f"{k}_esv_exp"]).mean())
            d[f"{k}_esv_bias_pct"] = float(((v[f"{k}_esv"] - v[f"{k}_esv_exp"]) / v[f"{k}_esv_exp"] * 100).mean())
            d[f"{k}_edv_bias_pct"] = float(((v[f"{k}_edv"] - v[f"{k}_edv_exp"]) / v[f"{k}_edv_exp"] * 100).mean())
        for n in ("LV", "MYO", "RV"):
            for fr in ("ED", "ES"):
                c = f"dice_{n}_{fr}"
                if c in g:
                    d[c] = float(g[c].mean())
                    d[f"hd95_{n}_{fr}"] = float(g[f"hd95_{n}_{fr}"].mean())
        ne = [c for c in g.columns if c.startswith("near_empty")]
        d["n_near_empty_any"] = int(g[ne].astype("boolean").fillna(False).any(axis=1).sum())
        out.append(d)
    return pd.DataFrame(out)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def paired_tests(df):
    """Paired Wilcoxon on the FAILURE-PENALISED |EF err| (so n never differs between arms):
    (a) every segmenter pair within a condition, (b) each GT condition vs gtroi within a segmenter,
    (c) recon method pairs within a segmenter (expert reference). Holm over the whole family.
    Also reports the unpenalised (failures dropped) delta for comparison."""
    rows = []
    main_segs = [s for s in df.segmenter.unique() if not s.endswith("LVc")]

    def test(a, b, label, k, family):
        m = a.merge(b, on="id", suffixes=("_a", "_b"))
        mp = m[[f"{k}_abs_pen_a", f"{k}_abs_pen_b"]].dropna()
        if len(mp) < 5:
            return
        dlt = mp[f"{k}_abs_pen_a"] - mp[f"{k}_abs_pen_b"]
        p = stats.wilcoxon(dlt).pvalue if (dlt != 0).any() else 1.0
        lo, hi = boot_ci(dlt)
        raw = (m[f"{k}_abs_a"] - m[f"{k}_abs_b"]).dropna()
        rows.append({"family": family, "comparison": label, "struct": k.upper(), "n": len(mp),
                     "n_fail_a": int(m[f"{k}_abs_a"].isna().sum()), "n_fail_b": int(m[f"{k}_abs_b"].isna().sum()),
                     "mean_delta": float(dlt.mean()), "median_delta": float(dlt.median()), "ci_lo": lo, "ci_hi": hi,
                     "a_better_frac": float((dlt < 0).mean()), "p": float(p),
                     "mean_delta_failures_dropped": float(raw.mean())})

    err = df.copy()
    for k in ("lv", "rv"):
        err[f"{k}_abs"] = (err[f"{k}_ef"] - err[f"{k}_ef_exp"]).abs()
    cols = lambda k: ["id", f"{k}_abs", f"{k}_abs_pen"]
    sel = lambda s, c: err[(err.segmenter == s) & (err.cond == c)]
    for cond in df.cond.unique():
        segs = [s for s in err.segmenter.unique() if len(sel(s, cond))]
        for i, s1 in enumerate(segs):
            for s2 in segs[i + 1:]:
                for k in ("lv", "rv"):
                    test(sel(s2, cond)[cols(k)], sel(s1, cond)[cols(k)], f"{s2} vs {s1} @ {cond}", k, "segmenter")
    for seg in err.segmenter.unique():
        # GT conditions only: rec_* EFs use the 12-phase curve protocol, not the expert frames.
        for cond in [c for c in err.cond.unique() if not c.startswith("rec_") and c != "gtroi"]:
            if len(sel(seg, cond)):
                for k in ("lv", "rv"):
                    test(sel(seg, cond)[cols(k)], sel(seg, "gtroi")[cols(k)], f"{seg}: {cond} vs gtroi", k, "condition")
    arms = [f"rec_{a}" for a in REC_ARMS[1:]]
    for seg in main_segs:
        for i, a1 in enumerate(arms):
            for a2 in arms[i + 1:]:
                for k in ("lv", "rv"):
                    test(sel(seg, a2)[cols(k)], sel(seg, a1)[cols(k)], f"{seg}: {a2} vs {a1} (expert ref)", k, "method")
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def pseudo_truth(df):
    """Paper-style error EF(rec_arm) - EF(rec_gt) [same segmenter] next to the expert-referenced
    error, per arm; plus inter-segmenter |EF| disagreement on each recon."""
    rows = []
    for seg in df.segmenter.unique():
        g = df[df.segmenter == seg].set_index(["cond", "id"])
        if "rec_gt" not in g.index.get_level_values(0):
            continue
        gt = g.loc["rec_gt"]
        for arm in REC_ARMS[1:]:
            c = f"rec_{arm}"
            if c not in g.index.get_level_values(0):
                continue
            a = g.loc[c].join(gt, rsuffix="_gt")
            r = {"segmenter": seg, "arm": arm}
            for k in ("lv", "rv"):
                # SAME subject set for both references: rows where all three EFs are defined
                m = a[[f"{k}_ef", f"{k}_ef_gt", f"{k}_ef_exp"]].dropna()
                pe, ee = m[f"{k}_ef"] - m[f"{k}_ef_gt"], m[f"{k}_ef"] - m[f"{k}_ef_exp"]
                r.update({f"{k}_n": len(m),
                          f"{k}_ef_mae_vs_pseudo_gt": float(pe.abs().mean()),
                          f"{k}_ef_mae_vs_expert": float(ee.abs().mean()),
                          f"{k}_ef_bias_vs_pseudo_gt": float(pe.mean()),
                          f"{k}_ef_bias_vs_expert": float(ee.mean()),
                          f"{k}_gt_ef_mae_vs_expert": float((m[f"{k}_ef_gt"] - m[f"{k}_ef_exp"]).abs().mean())})
            rows.append(r)
    # method gap (VGGT minus each other arm), failure-penalised, under BOTH references
    gaps = []
    for seg in df.segmenter.unique():
        g = df[df.segmenter == seg]
        gt = g[g.cond == "rec_gt"].set_index("id")
        if gt.empty:
            continue
        v = g[g.cond == "rec_vggt_final518_diff1000_ep300"].set_index("id")
        for arm in REC_ARMS[2:]:
            o = g[g.cond == f"rec_{arm}"].set_index("id")
            if o.empty or v.empty:
                continue
            for k in ("lv", "rv"):
                for ref, refcol, refsrc in (("expert", f"{k}_ef_exp", None), ("pseudo_gt", f"{k}_ef", gt)):
                    r_ = (refsrc[refcol] if refsrc is not None else v[refcol])
                    pen = np.maximum(r_, 100 - r_)
                    ev = (v[f"{k}_ef"] - r_).abs().fillna(pen)
                    eo = (o[f"{k}_ef"] - r_.reindex(o.index)).abs().fillna(pen.reindex(o.index))
                    d = (ev - eo.reindex(ev.index)).dropna()
                    lo, hi = boot_ci(d)
                    p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
                    gaps.append({"segmenter": seg, "struct": k.upper(), "reference": ref,
                                 "comparison": f"|err| vggt - |err| {arm}", "n": len(d),
                                 "mean_gap": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "p": float(p)})
    agree = []
    segs = list(df.segmenter.unique())
    for c in [x for x in df.cond.unique() if x.startswith("rec_")]:
        for i, s1 in enumerate(segs):
            for s2 in segs[i + 1:]:
                a = df[(df.segmenter == s1) & (df.cond == c)].set_index("id")
                b = df[(df.segmenter == s2) & (df.cond == c)].set_index("id")
                j = a.join(b, lsuffix="_1", rsuffix="_2", how="inner")
                if len(j):
                    dl, dr = (j.lv_ef_1 - j.lv_ef_2).dropna(), (j.rv_ef_1 - j.rv_ef_2).dropna()
                    agree.append({"cond": c, "seg_1": s1, "seg_2": s2, "lv_n": len(dl), "rv_n": len(dr),
                                  "lv_ef_abs_diff": float(dl.abs().mean()),
                                  "rv_ef_abs_diff": float(dr.abs().mean())})
    return pd.DataFrame(rows), pd.DataFrame(agree), pd.DataFrame(gaps)


# MNMs_C2J0K3 comes from M&Ms-1 Training/Labeled (manifest source_file) = the training set of
# Task114 and of CineMA's mnms checkpoint. Kept in per_case.csv, excluded from every statistic.
EXCLUDE = {"MNMs_C2J0K3"}


def main():
    import sys
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    if "--analysis-only" in sys.argv:
        df = pd.read_csv(f"{ROOT}/results/per_case.csv")
    else:
        subs = pd.read_csv(f"{ROOT}/aligned_subjects.csv")
        rows = []
        for name, d in SEGS.items():
            if not os.path.isdir(f"{ROOT}/{d}"):
                print(f"skip {name}: {d} missing")
                continue
            rows += gt_rows(subs, name, d) + rec_rows(subs, name, d)
            print(f"{name}: scored", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(f"{ROOT}/results/per_case.csv", index=False)
    df = add_penalised(df[~df.id.isin(EXCLUDE)].copy())
    print(f"analysis set: {df.id.nunique()} subjects (excluded {sorted(EXCLUDE)})")
    s = summarise(df)
    s.to_csv(f"{ROOT}/results/summary.csv", index=False)
    summarise(df, by_source=True).to_csv(f"{ROOT}/results/summary_by_source.csv", index=False)
    t = paired_tests(df)
    t.to_csv(f"{ROOT}/results/paired_tests.csv", index=False)
    pt, ag, gp = pseudo_truth(df)
    pt.to_csv(f"{ROOT}/results/pseudo_truth.csv", index=False)
    ag.to_csv(f"{ROOT}/results/inter_segmenter.csv", index=False)
    gp.to_csv(f"{ROOT}/results/method_gaps.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(s[["segmenter", "cond", "n", "lv_ef_n", "lv_ef_mae", "lv_ef_mae_lo", "lv_ef_mae_hi", "lv_ef_bias",
                 "lv_esv_bias_pct", "rv_ef_mae", "dice_LV_ED", "dice_MYO_ED", "dice_RV_ED", "dice_LV_ES",
                 "n_near_empty_any"]].round(2).to_string())
        print(pt.round(2).to_string())
    counts = df.groupby(["segmenter", "cond"]).size().unstack(0)
    print(counts.to_string())


if __name__ == "__main__":
    main()
