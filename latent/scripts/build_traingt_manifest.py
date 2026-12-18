"""Manifest for CineMA-acdc on the TRAIN GT cines (docs/148 §8f future TODO): the 628 train subjects of
pooled_curated_v2 (= v3 train) x 12 on-disk phases, the same inputs and crop centre as the val run
(vggt-cinema tools/segmenter_audit/build_valgt_manifest.py, docs/147 §14). Writes a NEW file only:
scratch/eval/_segmenter_audit/inputs_traingt_manifest.csv, read by run_cinema.py --set traingt.
"""
import os
import sys

import nibabel as nib
import pandas as pd

REPO = "/home/minsukc/vggt"
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "train"          # train | test (v2 test = v3 test + 17 QC drops)
OUT = f"{REPO}/scratch/eval/_segmenter_audit/inputs_{SPLIT}gt_manifest.csv"

# v3 lives on exp/cinema-eval (not main yet); its train section is v2's, unchanged (checked: identical lists)
lines = open(f"{REPO}/training/splits/pooled_curated_v2.txt").read().split(f"[{SPLIT}]")[1].split("[")[0].split()
assert len(lines) == {"train": 628, "test": 180}[SPLIT], len(lines)
assert not os.path.exists(OUT), f"{OUT} exists (never overwritten)"
rows = []
for rel in lines:
    sid = os.path.basename(rel)
    d = f"{REPO}/scratch/data/{rel}/sax"
    roi = f"{d}/heart_roi.nii.gz"
    shp = nib.load(roi).shape
    for t in range(12):
        inp = f"{d}/3d_recon/sax_frame_{t:02d}.nii.gz"
        assert nib.load(inp).shape == shp, (inp, shp)
        rows.append({"task": rel.split("/")[0], "case": f"{sid}__t{t:02d}", "cohort": SPLIT, "id": sid,
                     "t": t, "inp": inp, "roi": roi})
pd.DataFrame(rows).to_csv(OUT, index=False)
print(len(rows), "rows ->", OUT)
