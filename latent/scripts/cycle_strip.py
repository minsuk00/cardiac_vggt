"""Filmstrip of all 12 on-disk phases (t0..t11, then t0 again) for 3 z-planes (apical / mid / basal third) of a
train subject, heart-ROI cropped, no segmentation: shows directly whether the cine closes into one cycle.
    python latent/scripts/cycle_strip.py <out.png> <id> [<id> ...]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"


def main():
    out, ids = sys.argv[1], sys.argv[2:]
    m = pd.read_csv(f"{ROOT}/inputs_traingt_manifest.csv")
    rows = []
    for sid in ids:
        g = m[m.id == sid].sort_values("t")
        roi = np.asarray(nib.load(g.roi.iloc[0]).dataobj) > 0
        nz = np.nonzero(roi)
        x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
        zs = sorted(set(nz[2]))
        zs = [zs[len(zs) // 5], zs[len(zs) // 2], zs[4 * len(zs) // 5]]
        I = [np.asarray(nib.load(p).dataobj, float) for p in g.inp]
        lo, hi = np.percentile(np.stack(I)[:, roi], [1, 99.5])
        for z in zs:
            rows.append((f"{sid}\nz{z}", [im[x0:x1, y0:y1, z].T for im in I + I[:1]], lo, hi))
    vol = pd.read_csv(f"{ROOT}/results/traingt_volumes.csv")
    fig, ax = plt.subplots(len(rows), 14, figsize=(14 * 1.3, len(rows) * 1.45), squeeze=False,
                           gridspec_kw={"width_ratios": [1] * 13 + [2]})
    for r in range(len(rows)):                          # last column: the CineMA LV curve, t0..t11 then t0 again
        a = ax[r, 13]
        if r % 3:
            a.axis("off"); continue
        sid = ids[r // 3]
        v = vol[vol.id == sid].sort_values("t").lv_ml.to_numpy()
        a.plot(range(13), np.r_[v, v[:1]], "o-", ms=3)
        a.set_xticks([0, 6, 11, 12], ["t0", "t6", "t11", "t0"], fontsize=6); a.tick_params(labelsize=6)
        a.set_title("LV mL (CineMA)", fontsize=7)
    for r, (lab, ims, lo, hi) in enumerate(rows):
        for c, im in enumerate(ims):
            a = ax[r, c]
            a.imshow(im, cmap="gray", vmin=lo, vmax=hi)
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(f"t{c % 12}" + (" (=t0)" if c == 12 else ""), fontsize=8)
        ax[r, 0].set_ylabel(lab, fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=90)


if __name__ == "__main__":
    main()
