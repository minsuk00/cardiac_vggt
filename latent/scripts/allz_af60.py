"""All-z ghosting check on the af60/hrv60 test outputs: GT / frame / trunk8 / trunkall / |trunkall-GT| for every
z plane, read from the heart-ROI NIfTIs that eval_af60_seq already wrote to ef_in. Read-only.
argv: ef_in out_dir prefix[:t] ...   e.g. acdc_af60__s000:t01"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

efd, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for spec in sys.argv[3:]:
    pre, t = spec.split(":")
    ld = lambda arm: np.asarray(nib.load(f"{efd}/{pre}__{arm}__{t}_0000.nii.gz").dataobj, dtype=np.float32).transpose(2, 1, 0)
    gt = ld("gt")
    rows = [("GT", gt)] + [(a, ld(a)) for a in ("frame", "trunk8", "trunkall")]
    rows.append(("|all-GT|", np.abs(rows[-1][1] - gt)))
    ys, xs = np.where(gt.any(0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    D = gt.shape[0]
    vmax = np.percentile(gt[gt > 0], 99.5)
    fig, axs = plt.subplots(len(rows), D, figsize=(1.6 * D, 1.7 * len(rows)), squeeze=False)
    for r, (name, vol) in enumerate(rows):
        for z in range(D):
            ax = axs[r, z]
            ax.imshow(vol[z, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax * (0.5 if name.startswith("|") else 1))
            ax.set_xticks([]); ax.set_yticks([])
            if z == 0:
                ax.set_ylabel(name, fontsize=8)
            if r == 0:
                ax.set_title(f"z{z}", fontsize=8)
    fig.suptitle(f"{pre} {t}"); fig.tight_layout()
    fig.savefig(f"{out}/allz_{pre}_{t}.png", dpi=80); plt.close(fig)
    print("saved", f"{out}/allz_{pre}_{t}.png")
