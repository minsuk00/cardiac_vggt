#!/usr/bin/env python
"""Sanity checks for the af60/hrv60 bundles built by tools/writer/build_eval60.py.

1. Prefix identity: wherever the same subject exists in eval48 (af48/hrv48), frames 0..47 of the
   60-frame bundle must be bit-identical (per-plane RNG streams do not depend on n_frames), and
   rhythm.pos_per_plane[:, :48] must match.
2. Coverage: every plane spans >= 1 breath (60 frames * DT / T_BREATH) and the breathing shift of
   each plane reaches near-rest (min |d| over its frames) -- reported, not asserted.
    python tools/writer/check_eval60.py
"""
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "analysis", "motion_epe"), ROOT]
import common                                                                     # noqa: E402

E60 = os.path.join(ROOT, "scratch", "interp", "eval60")
E48 = os.path.join(ROOT, "scratch", "interp", "eval48")


def frames(d, n):
    return [np.asarray(nib.load(f"{d}/breath/stack_t{f:02d}.nii.gz").dataobj) for f in range(n)]


def main():
    bad, rows = 0, []
    for d60 in sorted(glob.glob(f"{E60}/*_*60/out/*")):
        coh, subj = d60.split("/")[-3], d60.split("/")[-1]
        man = json.load(open(f"{d60}/manifest.json"))
        pos = np.asarray(man["rhythm"]["pos_per_plane"])
        D, F = pos.shape
        sl = [(z, f) for z in range(D) for f in range(F)]
        dz = np.abs(common.applied(man, sl)[:, 0]).reshape(D, F)
        rows.append((coh, subj, F, float(dz.min(1).mean()), float(dz.mean())))
        d48 = f"{E48}/{coh.replace('60', '48')}/out/{subj}"
        if os.path.exists(f"{d48}/manifest.json"):
            p48 = np.asarray(json.load(open(f"{d48}/manifest.json"))["rhythm"]["pos_per_plane"])
            same_pos = np.array_equal(p48, pos[:, :48])
            same_px = all(np.array_equal(a, b) for a, b in zip(frames(d48, 48), frames(d60, 48)))
            ok = same_pos and same_px
            bad += not ok
            print(f"{coh}/{subj}: prefix vs 48-frame bundle  pos={same_pos} pixels={same_px}")
    for coh, subj, F, mn, mean in rows:
        print(f"{coh:16} {subj:44} F={F}  mean|dz| {mean:5.2f} mm  per-plane min|dz| (avg) {mn:5.2f} mm")
    print(f"n={len(rows)} bundles, prefix mismatches={bad}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
