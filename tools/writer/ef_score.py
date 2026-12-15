#!/usr/bin/env python
"""EF / volume-time-curve step 3 for the writer evaluation (docs/134 §9b): score the nnU-Net
Task114 segs of tools/writer/ef_dump.py's inputs with evaluation/src/score/ef_dice.py's own
helpers (curve / ef_of / vols_of / dice / hd95 — imported, not copied), per bundle and per arm:
  LV & RV EF (%) over the 12 targets and |EF - EF_gt|, EDV/ESV (mL), LV curve NMAE (% of GT EDV,
  target-by-target), Dice LV/MYO/RV and HD95 LV at the GT's ED/ES targets.
Statistics as eval_summary2.py: af60 + hrv60 of a subject averaged (n = 20), paired Wilcoxon on
per-subject deltas, Holm over the primary comparisons. Also renders the LV volume-time curves of
every bundle (GT vs selector vs writer vs oracle pick) and an EF scatter.

    python tools/writer/ef_score.py --in scratch/writer/ef_final/in --seg scratch/writer/ef_final/seg \
        --out temp/writer/ef_final      # <in>/shard*/ and <seg>/shard*/
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "score"), os.path.join(ROOT, "evaluation", "src")]
import ef_dice as E                                                              # noqa: E402

PRIMARY = [("sel_writer", "sel_anchor", "writer vs current selector"),
           ("sel_writer", "sel_control", "writer vs duplicate control"),
           ("sel_writer", "sel_pass4", "writer vs 4-pass frozen model"),
           ("sel_2pass", "sel_writer", "2-pass vs 1-pass"),
           ("patch_writer", "sel_writer", "per-patch vs per-frame")]
REPORT = [("sel_writer", "orc_anchor", "writer vs ORACLE pick"), ("sel_untrained", "sel_anchor", "untrained vs selector")]
METRICS = ["ef_abs_err", "lv_curve_nmae", "ef", "rv_ef_abs_err", "dice_LV_ED", "dice_LV_ES", "dice_MYO_ED", "dice_MYO_ES",
           "dice_RV_ED", "dice_RV_ES", "hd95_LV_ED", "hd95_LV_ES", "edv", "esv"]


def holm(ps):
    order = np.argsort(ps); n = len(ps); adj = np.zeros(n); run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (n - rank) * ps[idx]); adj[idx] = min(1.0, run)
    return adj


def score_bundle(seg_dir, m):
    c, sidx, T = m["cohort"], m["sidx"], m["T"]
    gt, gtvox = E.curve(seg_dir, c, sidx, "gt", T)
    if gt is None:
        return None
    gt_rv, _ = E.curve(seg_dir, c, sidx, "gt", T, lab=E.RV)
    ed, es = int(gt.argmax()), int(gt.argmin())
    r = {"cohort": c, "subject": m["subject"], "targets": m["targets"], "ed_target": ed, "es_target": es,
         "gt": {"ef": E.ef_of(gt), "lv_curve": (gt * gtvox / 1000.0).tolist(),
                "rv_ef": E.ef_of(gt_rv) if gt_rv is not None else None}, "arms": {}}
    r["gt"]["edv"], r["gt"]["esv"] = E.vols_of(gt, gtvox)
    for arm in m["arms"]:
        cur, vox = E.curve(seg_dir, c, sidx, arm, T)
        a = {}
        if cur is not None:
            a["ef"] = E.ef_of(cur)
            a["ef_abs_err"] = abs(a["ef"] - r["gt"]["ef"]) if a["ef"] is not None and r["gt"]["ef"] is not None else None
            a["edv"], a["esv"] = E.vols_of(cur, vox)
            lv = cur * vox / 1000.0
            a["lv_curve"] = lv.tolist()
            a["lv_curve_nmae"] = float(np.mean(np.abs(lv - gt * gtvox / 1000.0)) / r["gt"]["edv"] * 100.0)
        rv, rvvox = E.curve(seg_dir, c, sidx, arm, T, lab=E.RV)
        if rv is not None and gt_rv is not None:
            a["rv_ef"] = E.ef_of(rv)
            a["rv_ef_abs_err"] = (abs(a["rv_ef"] - r["gt"]["rv_ef"]) if a["rv_ef"] is not None and r["gt"]["rv_ef"] is not None else None)
        if all(os.path.isfile(E.seg_path(seg_dir, c, sidx, arm, t)) for t in {ed, es}):
            for name, lab in [("LV", E.LV), ("MYO", E.MYO), ("RV", E.RV)]:
                a[f"dice_{name}_ED"] = E.dice(seg_dir, c, sidx, arm, ed, ed, lab)
                a[f"dice_{name}_ES"] = E.dice(seg_dir, c, sidx, arm, es, es, lab)
            a["hd95_LV_ED"] = E.hd95(seg_dir, c, sidx, arm, ed, ed, E.LV)
            a["hd95_LV_ES"] = E.hd95(seg_dir, c, sidx, arm, es, es, E.LV)
        r["arms"][arm] = a
    return r


def per_subject(rows, flt=None):
    acc = {}
    for r in rows:
        if flt and not r["cohort"].endswith(flt):
            continue
        acc.setdefault((r["cohort"].rsplit("_", 1)[0], r["subject"]), []).append(r)
    S = {}
    for key, rs in acc.items():
        S[key] = {"gt": {k: _mean([r["gt"].get(k) for r in rs]) for k in ("ef", "edv", "esv", "rv_ef")}}
        for arm in rs[0]["arms"]:
            S[key][arm] = {k: _mean([r["arms"].get(arm, {}).get(k) for r in rs]) for k in METRICS}
    return S


def _mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else None


def compare(S, x, y, k):
    from scipy.stats import wilcoxon
    d = np.array([S[s][x][k] - S[s][y][k] for s in S if x in S[s] and y in S[s]
                  and S[s][x].get(k) is not None and S[s][y].get(k) is not None])
    p = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else float("nan")
    return d, p


def report(S, title, f):
    arms = [a for a in next(iter(S.values())) if a != "gt"]
    pr = lambda *x: print(*x, file=f)                                             # noqa: E731
    pr(f"\n==== {title}  n={len(S)} subjects")
    pr(f"GT: EF {_mean([S[s]['gt']['ef'] for s in S]):.1f}%  EDV {_mean([S[s]['gt']['edv'] for s in S]):.0f} mL  "
       f"ESV {_mean([S[s]['gt']['esv'] for s in S]):.0f} mL  RV EF {_mean([S[s]['gt']['rv_ef'] for s in S]):.1f}%")
    cols = ["ef", "ef_abs_err", "rv_ef_abs_err", "lv_curve_nmae", "edv", "esv", "dice_LV_ED", "dice_LV_ES", "dice_MYO_ES",
            "dice_RV_ES", "hd95_LV_ES"]
    pr(f"{'arm':14}" + "".join(f"{c:>14}" for c in cols))
    for a in arms:
        pr(f"{a:14}" + "".join(f"{(_mean([S[s][a].get(c) for s in S]) if True else 0) or float('nan'):14.3f}" for c in cols))
    for k, lab in [("ef_abs_err", "|EF err| (points, lower better)"), ("lv_curve_nmae", "LV curve NMAE (% EDV, lower better)"),
                   ("dice_LV_ES", "Dice LV at ES (higher better)"), ("dice_MYO_ES", "Dice MYO at ES"), ("hd95_LV_ES", "HD95 LV at ES mm (lower)")]:
        pr(f"\n{lab}:")
        rows, ps = [], []
        for x, y, name in PRIMARY:
            if x in arms and y in arms:
                d, p = compare(S, x, y, k); rows.append((name, d, p)); ps.append(p if np.isfinite(p) else 1.0)
        for (name, d, p), pa in zip(rows, holm(np.array(ps)) if ps else []):
            pr(f"  {name:32} {d.mean():+.3f} (median {np.median(d):+.3f}, {np.mean(d < 0):.0%} <0, n={len(d)}) p={p:.1e} holm={pa:.1e}")
        for x, y, name in REPORT:
            if x in arms and y in arms:
                d, p = compare(S, x, y, k)
                pr(f"  [report] {name:23} {d.mean():+.3f} ({np.mean(d < 0):.0%} <0) p={p:.1e}")
    # EF agreement: slope / correlation of predicted EF vs GT EF per arm
    pr("\nEF vs GT EF (per subject): slope, r, mean bias")
    for a in arms:
        pts = [(S[s]["gt"]["ef"], S[s][a].get("ef")) for s in S if S[s]["gt"]["ef"] is not None and S[s][a].get("ef") is not None]
        if len(pts) >= 3:
            g, p_ = np.array(pts).T
            slope = np.polyfit(g, p_, 1)[0]; r = np.corrcoef(g, p_)[0, 1]
            pr(f"  {a:14} slope {slope:.2f}  r {r:.2f}  bias {np.mean(p_ - g):+.1f}  (n={len(pts)})")


def figures(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["cohort"], r["subject"]))
    n = len(rows); ncol = 5; nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    for ax, r in zip(axs.flat, rows):
        ax.plot(r["gt"]["lv_curve"], "k-o", ms=3, label="GT")
        for arm, st in [("sel_anchor", "r--"), ("sel_writer", "b-"), ("orc_anchor", "g:"), ("sel_pass4", "c-.")]:
            if arm in r["arms"] and "lv_curve" in r["arms"][arm]:
                ax.plot(r["arms"][arm]["lv_curve"], st, ms=3, label=arm)
        ax.set_title(f"{r['cohort']}/{r['subject']}", fontsize=8); ax.set_xlabel("target #", fontsize=7); ax.set_ylabel("LV mL", fontsize=7)
        ax.tick_params(labelsize=7)
    axs.flat[0].legend(fontsize=6)
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(f"{out}/vtc_all_bundles.png", dpi=110); plt.close(fig)
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    for ax, arm in zip(axs, ["sel_anchor", "sel_writer", "sel_pass4", "orc_anchor"]):
        g = [r["gt"]["ef"] for r in rows if r["gt"]["ef"] is not None and r["arms"].get(arm, {}).get("ef") is not None]
        p = [r["arms"][arm]["ef"] for r in rows if r["gt"]["ef"] is not None and r["arms"].get(arm, {}).get("ef") is not None]
        ax.scatter(g, p, s=14); ax.plot([0, 80], [0, 80], "k:"); ax.set_xlabel("GT EF %"); ax.set_ylabel("pred EF %"); ax.set_title(arm)
        if len(g) >= 3:
            ax.text(0.05, 0.9, f"slope {np.polyfit(g, p, 1)[0]:.2f}", transform=ax.transAxes)
    fig.tight_layout(); fig.savefig(f"{out}/ef_scatter.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--seg", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for ind in sorted(glob.glob(f"{a.inp}/shard*")):
        k = os.path.basename(ind)
        man = json.load(open(f"{ind}/ef_manifest.json"))
        seg = f"{a.seg}/{k}"
        sid = open(f"{seg}/ef_dump_id").read().strip() if os.path.isfile(f"{seg}/ef_dump_id") else None
        assert sid == man["meta"]["dump_id"], f"{seg}: dump id {sid} != manifest {man['meta']['dump_id']}"
        for m in man["subjects"]:
            r = score_bundle(seg, m)
            if r is None:
                print(f"!! {m['cohort']}/{m['subject']}: GT LV seg missing/empty — dropped", file=sys.stderr)
                continue
            rows.append(r)
    json.dump(rows, open(f"{a.out}/ef_rows.json", "w"), indent=1)
    with open(f"{a.out}/summary.txt", "w") as f:
        for flt, title in ((None, "BOTH rhythms averaged per subject"), ("af60", "af60 only"), ("hrv60", "hrv60 only")):
            S = per_subject(rows, flt)
            if S:
                report(S, title, f)
    print(open(f"{a.out}/summary.txt").read())
    figures(rows, f"{a.out}/figs")


if __name__ == "__main__":
    main()
