#!/usr/bin/env python
"""Summarise tools/writer/eval_writer.py results per rhythm arm: mean heart PSNR / hole fraction /
sharpness per method, and the paired comparisons the success criteria use (Wilcoxon over bundles):
  writer (selector anchors) vs current selector one-frame;  writer vs ORACLE phase+rest one-frame.
    python tools/writer/eval_summary.py temp/writer/eval_<name>
"""
import glob
import json
import sys

import numpy as np
from scipy.stats import wilcoxon

PAIRS = [("sel_writer", "sel_anchor"), ("sel_writer", "orc_anchor"), ("orc_writer", "orc_anchor"),
         ("orc_anchor", "sel_anchor")]


def main(d):
    R = [json.load(open(p)) for p in sorted(glob.glob(f"{d}/*/*.json"))]
    for arm in ("af60", "hrv60", None):
        rows = [r for r in R if arm is None or r["cohort"].endswith(arm)]
        if not rows:
            continue
        print(f"\n== {arm or 'both'}  n={len(rows)} bundles")
        print(f"{'method':12} {'PSNR':>7} {'hole':>7} {'sharp':>6} {'share':>6}")
        for n in rows[0]["arms"]:
            v = {k: np.mean([r["arms"][n][k] for r in rows if r["arms"][n][k] is not None] or [np.nan])
                 for k in ("psnr", "hole", "sharp", "share")}
            print(f"{n:12} {v['psnr']:7.2f} {v['hole']:7.4f} {v['sharp']:6.3f} {v['share']:6.3f}")
        for x, y in PAIRS:
            dlt = np.array([r["arms"][x]["psnr"] - r["arms"][y]["psnr"] for r in rows])
            p = wilcoxon(dlt).pvalue if len(dlt) > 5 else float("nan")
            print(f"  {x} - {y}: {dlt.mean():+.2f} dB (median {np.median(dlt):+.2f}, {np.mean(dlt > 0):.0%} >0, p={p:.1e})")
        by_src = {}
        for r in rows:
            by_src.setdefault(r["cohort"].rsplit("_", 1)[0], []).append(r)
        print("  per source, writer - selector / writer - oracle pick:",
              {s: (round(np.mean([r["arms"]["sel_writer"]["psnr"] - r["arms"]["sel_anchor"]["psnr"] for r in v]), 2),
                   round(np.mean([r["arms"]["sel_writer"]["psnr"] - r["arms"]["orc_anchor"]["psnr"] for r in v]), 2))
               for s, v in by_src.items()})


if __name__ == "__main__":
    main(sys.argv[1])
