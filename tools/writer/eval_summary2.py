#!/usr/bin/env python
"""Summarise tools/writer/eval_writer2.py results with the goal's statistics (2026-10-04):
af60 and hrv60 are the SAME subjects, so the unit is the SUBJECT (af60+hrv60 averaged, n=20),
paired Wilcoxon on per-subject deltas, Holm correction over the listed primary comparisons.
Each rhythm arm is also reported separately (robustness). Per-source means are descriptive only.

    python tools/writer/eval_summary2.py temp/writer/eval2_<tag> [--patch-dir temp/writer/eval2_<patchtag>]
"""
import argparse
import glob
import json

import numpy as np
from scipy.stats import wilcoxon

METRICS = ("psnr", "ssim", "sharp", "hole", "psnr_holes", "share")
NAIVE = ("sel_untrained", "sel_equal16", "sel_pass4")
PRIMARY = [("sel_writer", "sel_anchor", "writer vs current selector"),
           ("sel_writer", "sel_control", "writer vs duplicate control"),
           ("sel_writer", "NAIVE", "writer vs best naive baseline"),
           ("sel_2pass", "sel_writer", "2-pass anchor vs 1-pass"),
           ("PATCH:sel_writer", "sel_writer", "per-patch vs per-frame score")]
REPORT = [("sel_writer", "orc_anchor", "writer vs ORACLE phase+rest pick (true breathing)"),
          ("sel_writer", "sel_writer_dup", "writer real cands vs copies (new frames, same weights)"),
          ("sel_writer", "sel_fill05", "writer vs fill-only (replace part of the gain)"),
          ("sel_fill05", "sel_anchor", "fill-only vs anchors (fill part of the gain)"),
          ("sel_untrained", "sel_anchor", "untrained hole filling vs anchors"),
          ("sel_2pass", "orc_anchor", "2-pass vs ORACLE pick"),
          ("orc_writer", "orc_anchor", "writer on oracle anchors vs oracle anchors")]


def load(d):
    R = {}
    for p in sorted(glob.glob(f"{d}/*/*.json")):
        r = json.load(open(p))
        R[(r["cohort"], r["subject"])] = r
    sigs = {(r.get("run"), r.get("control_run"), tuple(sorted(r["arms"]))) for r in R.values()}
    assert len(sigs) == 1, f"{d}: mixed invocations / arm sets across files: {sigs}"
    return R


def per_subject(R, arm_filter=None):
    """{subject: {arm: {metric: value}}}, averaging the rhythm arms of the same subject."""
    acc = {}
    for (coh, subj), r in R.items():
        if arm_filter and not coh.endswith(arm_filter):
            continue
        src = coh.rsplit("_", 1)[0]
        acc.setdefault((src, subj), []).append(r)
    out = {}
    for key, rs in acc.items():
        out[key] = {}
        for arm in rs[0]["arms"]:
            out[key][arm] = {m: (None if any(r["arms"][arm].get(m) is None for r in rs)
                                 else float(np.mean([r["arms"][arm][m] for r in rs]))) for m in METRICS}
        out[key]["_anchors"] = {n: {m: float(np.mean([r["anchors"][n][m] for r in rs])) for m in ("dphi", "dz_mm")}
                                for n in rs[0]["anchors"]}
    return out


def holm(ps):
    order = np.argsort(ps); n = len(ps); adj = np.zeros(n); run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (n - rank) * ps[idx]); adj[idx] = min(1.0, run)
    return adj


def compare(S, x, y, metric="psnr"):
    d = np.array([S[s][x][metric] - S[s][y][metric] for s in S if x in S[s] and y in S[s]
                  and S[s][x][metric] is not None and S[s][y][metric] is not None])
    p = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else float("nan")
    return d, p


def report(S, patch=None, title=""):
    print(f"\n==== {title}  n={len(S)} subjects")
    arms = [a for a in next(iter(S.values())) if not a.startswith("_")]
    print(f"{'arm':18}" + "".join(f"{m:>11}" for m in METRICS))
    for a in arms:
        v = [np.mean([S[s][a][m] for s in S if S[s][a][m] is not None]) if any(S[s][a][m] is not None for s in S) else np.nan
             for m in METRICS]
        print(f"{a:18}" + "".join(f"{x:11.3f}" for x in v))
    print("anchor sets (mean phase err /12, mean |dz| mm):",
          {n: (round(np.mean([S[s]["_anchors"][n]["dphi"] for s in S]), 2), round(np.mean([S[s]["_anchors"][n]["dz_mm"] for s in S]), 2))
           for n in next(iter(S.values()))["_anchors"]})
    naive = [a for a in NAIVE if a in arms]
    best_naive = max(naive, key=lambda a: np.mean([S[s][a]["psnr"] for s in S])) if naive else None
    rows, ps = [], []
    for x, y, lab in PRIMARY:
        if y == "NAIVE":
            y = best_naive; lab += f" ({y})"
        if x.startswith("PATCH:"):
            if patch is None:
                continue
            x = x[6:]
            common = [s for s in S if s in patch]
            d = np.array([patch[s][x]["psnr"] - S[s][y]["psnr"] for s in common])
            p = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else float("nan")
        elif x in arms and y in arms:
            d, p = compare(S, x, y)
        else:
            continue
        rows.append((lab, d, p)); ps.append(p if np.isfinite(p) else 1.0)
    adj = holm(np.array(ps)) if ps else []
    print("\nPRIMARY (heart PSNR dB; Holm-adjusted p):")
    for (lab, d, p), pa in zip(rows, adj):
        print(f"  {lab:48} {d.mean():+.2f} (median {np.median(d):+.2f}, {np.mean(d > 0):.0%} >0) p={p:.1e} holm={pa:.1e}")
    print("REPORT-ONLY:")
    for x, y, lab in REPORT:
        if x in arms and y in arms:
            d, p = compare(S, x, y)
            print(f"  {lab:56} {d.mean():+.2f} (median {np.median(d):+.2f}, {np.mean(d > 0):.0%} >0) p={p:.1e}")
    for m in ("ssim", "sharp", "hole", "psnr_holes"):
        for x, y in (("sel_writer", "sel_anchor"), ("sel_writer", "sel_control"), ("sel_writer", best_naive)):
            if y and x in arms and y in arms:
                d, p = compare(S, x, y, m)
                if len(d):
                    print(f"  {m:10} {x} - {y}: {d.mean():+.4f} ({np.mean(d > 0):.0%} >0) p={p:.1e}")
    srcs = sorted(set(s[0] for s in S))
    print("per source (n subjects): writer - selector / writer - control / writer - oracle pick  [descriptive only]")
    for src in srcs:
        ss = [s for s in S if s[0] == src]
        f = lambda y: np.mean([S[s]["sel_writer"]["psnr"] - S[s][y]["psnr"] for s in ss]) if y in arms else np.nan   # noqa: E731
        print(f"  {src:10} (n={len(ss)}): {f('sel_anchor'):+.2f} / {f('sel_control'):+.2f} / {f('orc_anchor'):+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--patch-dir", default=None)
    a = ap.parse_args()
    R = load(a.dir)
    Rp = load(a.patch_dir) if a.patch_dir else None
    for flt, title in ((None, "BOTH rhythms averaged per subject (THE verdict unit)"), ("af60", "af60 only"), ("hrv60", "hrv60 only")):
        S = per_subject(R, flt)
        if S:
            report(S, per_subject(Rp, flt) if Rp else None, title)


if __name__ == "__main__":
    main()
