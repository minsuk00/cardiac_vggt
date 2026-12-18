"""Full-FOV check for the train QC (latent/scripts/traingt_qc.py crops to heart_roi, so labels outside it are not
visible there). Per subject: the phase with the largest LV fraction outside heart_roi, every z-plane, uncropped,
CineMA LV red / MYO yellow / RV cyan, heart_roi outline white dashed.
    python latent/scripts/traingt_fullfov.py <objective.csv> <out_dir> [ids...]   (default ids: out_lv > 0.02)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
SEG = f"{ROOT}/seg_cinema_acdc_s0_traingt"
COL = {1: "r", 2: "y", 3: "c"}


def main():
    obj, out = pd.read_csv(sys.argv[1], index_col=0), sys.argv[2]
    ids = sys.argv[3:] or list(obj[obj.out_lv > 0.02].index)
    os.makedirs(out, exist_ok=True)
    m = pd.read_csv(f"{ROOT}/inputs_traingt_manifest.csv")
    for sid in ids:
        g = m[m.id == sid].sort_values("t")
        roi = np.asarray(nib.load(g.roi.iloc[0]).dataobj) > 0
        best, sg, im = -1, None, None
        for _, r in g.iterrows():
            s = np.asarray(nib.load(f"{SEG}/{r.task}/{r.case}.nii.gz").dataobj)
            f = ((s == 1) & ~roi).sum() / max((s == 1).sum(), 1)
            if f > best:
                best, sg, t, img = f, s, r.t, r.inp
        im = np.asarray(nib.load(img).dataobj, float)
        Z = im.shape[2]
        fig, ax = plt.subplots(1, Z, figsize=(2.2 * Z, 2.6), squeeze=False)
        lo, hi = np.percentile(im[im > 0], [1, 99.5]) if (im > 0).any() else (0, 1)
        for z in range(Z):
            a = ax[0, z]
            a.imshow(im[:, :, z].T, cmap="gray", vmin=lo, vmax=hi)
            for l, c in COL.items():
                mk = sg[:, :, z] == l
                if mk.any():
                    a.contour(mk.T, [0.5], colors=c, linewidths=0.8)
            if roi[:, :, z].any():
                a.contour(roi[:, :, z].T, [0.5], colors="w", linewidths=0.6, linestyles="--")
            a.set_xticks([]); a.set_yticks([]); a.set_title(f"z{z}", fontsize=8)
        fig.suptitle(f"{sid}  t{t}  LV outside ROI {best:.0%}  (white dashed = heart_roi)", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{out}/{sid}.png", dpi=80)
        plt.close(fig)
    print(len(ids), "figs ->", out)


if __name__ == "__main__":
    main()
