"""LV volume curve per curated-v2 subject (12 phases, nnU-Net Task114 `sax/heart_seg.nii.gz`, label 1) ->
latent/phase_lv_curves.json {rel_path: [12 LV volumes in mL]}: the input of latent/phase_label.py (docs/145).

    python -m latent.scripts.build_phase_table
"""
import csv
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "latent", "phase_lv_curves.json")


def one(r):
    im = nib.load(os.path.join(ROOT, "scratch", "data", r["rel_path"], "sax", "heart_seg.nii.gz"))
    a = np.asarray(im.dataobj)
    assert a.ndim == 4 and a.shape[-1] == 12, (r["rel_path"], a.shape)
    ml = float(np.prod(im.header.get_zooms()[:3])) / 1000.0
    return r["rel_path"], [float((a[..., t] == 1).sum() * ml) for t in range(12)]


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "training", "splits", "manifest.csv")))
            if r["split_curated_v2"] in ("train", "val", "test")]
    with Pool(8) as p:
        table = dict(p.map(one, rows, chunksize=4))
    json.dump(table, open(OUT, "w"), indent=0)
    print(len(table), OUT)
