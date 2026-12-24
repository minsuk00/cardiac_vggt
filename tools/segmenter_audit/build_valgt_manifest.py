"""Manifest for CineMA on the VAL GT cines (docs/147 §14): the 90 pooled_curated_v2 val subjects x 12
on-disk native phases (`<subj>/sax/3d_recon/sax_frame_XX.nii.gz`), i.e. exactly the inputs the Task114
reference `scratch/data/whs/cardiac_phase.csv` was computed from (tools/nnunet_mnms_eval/
compute_cardiac_phase.py, via the 4D sibling `heart_seg.nii.gz`). Crop centre = the sibling
`heart_roi.nii.gz`. Writes the vote-style manifest run_cinema.py reads with `--set valgt`.
"""
import os

import nibabel as nib
import pandas as pd

REPO = "/home/minsukc/vggt"
OUT = f"{REPO}/scratch/eval/_segmenter_audit/inputs_valgt_manifest.csv"

lines = open(f"{REPO}/training/splits/pooled_curated_v2.txt").read().split("[val]")[1].split("[")[0].split()
assert len(lines) == 90, len(lines)
rows = []
for rel in lines:
    sid = os.path.basename(rel)
    d = f"{REPO}/scratch/data/{rel}/sax"
    roi = f"{d}/heart_roi.nii.gz"
    shp = nib.load(roi).shape
    for t in range(12):
        inp = f"{d}/3d_recon/sax_frame_{t:02d}.nii.gz"
        assert nib.load(inp).shape == shp, (inp, shp)
        rows.append({"task": rel.split("/")[0], "case": f"{sid}__t{t:02d}", "cohort": "val", "id": sid,
                     "t": t, "inp": inp, "roi": roi})
pd.DataFrame(rows).to_csv(OUT, index=False)
print(len(rows), "rows ->", OUT)
