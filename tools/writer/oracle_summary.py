#!/usr/bin/env python
"""Summarise tools/writer/oracle_probe.py results: per-arm mean heart PSNR / hole fraction / sharpness
(recon/GT), per rhythm arm, and the step-3 gate (multi-frame vs best single frame, paired Wilcoxon).
    python tools/writer/oracle_summary.py [--dir temp/writer/oracle_probe]
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PAIRS = [("NM_top4", "N1_phrest"), ("NP_top4_pix", "NM_top4"), ("NM_all_avg", "NM_top4"),
         ("N1_phrest", "N1_phase"), ("Mm_top4", "M_phrest"), ("Mm_top4_avg", "M_phrest"),
         ("M_phrest", "M_phase"), ("N1_phrest", "N1_phrest_negshift")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "temp", "writer", "oracle_probe"))
    a = ap.parse_args()
    R = [json.load(open(p)) for p in sorted(glob.glob(f"{a.dir}/*/*.json"))]
    for rh in ("af60", "hrv60", None):
        rows = [r for r in R if rh is None or r["cohort"].endswith(rh)]
        if not rows:
            continue
        print(f"\n== {rh or 'both'}  n={len(rows)}")
        arms = list(rows[0]["arms"])
        print(f"{'arm':20} {'PSNR':>7} {'hole':>7} {'sharp':>7}")
        for n in arms:
            v = {k: np.mean([r["arms"][n][k] for r in rows]) for k in ("psnr", "hole", "sharp")}
            print(f"{n:20} {v['psnr']:7.2f} {v['hole']:7.4f} {v['sharp']:7.3f}")
        for x, y in PAIRS:
            if x in arms and y in arms:
                d = np.array([r["arms"][x]["psnr"] - r["arms"][y]["psnr"] for r in rows])
                p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d) else float("nan")
                print(f"  {x} - {y}: {d.mean():+.2f} dB (median {np.median(d):+.2f}, {np.mean(d > 0):.0%} >0, p={p:.1e})")
        for nm in ("phase", "phrest"):
            pe = np.mean([np.mean(r["phase_err"][nm]) for r in rows]); dz = np.mean([np.mean(r["dz_mm"][nm]) for r in rows])
            print(f"  pick {nm:7}: phase err {pe:.2f} /12, |dz| {dz:.2f} mm")


if __name__ == "__main__":
    main()
