"""Label<->image alignment check + fault injection (docs/147, step 1).

Score per (subject, frame): blood-pool contrast
    C = (mean I[LV] - mean I[MYO]) / std I[heart labels]
CMR bSSFP blood is bright, myocardium dark, so a correctly placed LV/MYO label gives C >> 0.
The same score is computed for deliberately broken copies of every label
(z-flip, in-plane shift by 4 px, x-flip). The check "catches" a fault when the broken
label scores below the 1st percentile of the correctly aligned labels.

Also renders, per subject, ED + ES overlays on ALL z-planes -> figs/align/<id>.png.

Usage (svr env): python tools/segmenter_audit/check_alignment.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
LV, MYO, RV = 1, 2, 3
COL = {LV: (0.2, 0.9, 0.2), MYO: (1.0, 0.8, 0.1), RV: (0.3, 0.5, 1.0)}


def contrast(img, lab):
    lv, myo = lab == LV, lab == MYO
    if lv.sum() == 0 or myo.sum() == 0:
        return np.nan
    h = img[lab > 0]
    return float((img[lv].mean() - img[myo].mean()) / (h.std() + 1e-6))


FAULTS = {
    "zflip": lambda l: l[:, :, ::-1],
    "shift4px": lambda l: np.roll(l, 4, axis=0),
    "xflip": lambda l: l[::-1, :, :],
}


def overlay(ax, img, lab, title):
    ax.imshow(img.T, cmap="gray", vmin=0, vmax=1, origin="lower")
    rgba = np.zeros(lab.T.shape + (4,))
    for L, c in COL.items():
        e = (lab.T == L)
        rgba[e, :3] = c
        rgba[e, 3] = 0.45
    ax.imshow(rgba, origin="lower")
    ax.set_title(title, fontsize=6)
    ax.axis("off")


def bbox(lab, pad=20):
    ys, xs = np.nonzero((lab > 0).any(axis=2))
    if len(xs) == 0:
        return slice(None), slice(None)
    return (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))


def main():
    subs = pd.read_csv(f"{ROOT}/aligned_subjects.csv")
    os.makedirs(f"{ROOT}/figs/align", exist_ok=True)
    rows = []
    for _, r in subs.iterrows():
        d = f"{ROOT}/aligned/{r.id}"
        ims, labs = {}, {}
        for fr in ("ED", "ES"):
            img = np.asarray(nib.load(f"{d}/img_{fr}.nii.gz").dataobj, np.float32)
            lab = np.asarray(nib.load(f"{d}/lab_{fr}.nii.gz").dataobj)
            ims[fr], labs[fr] = img, lab
            row = {"id": r.id, "frame": fr, "C_aligned": contrast(img, lab)}
            for k, f in FAULTS.items():
                row[f"C_{k}"] = contrast(img, np.ascontiguousarray(f(lab)))
            rows.append(row)
        # overlay figure: rows = ED, ES ; cols = z planes
        D = ims["ED"].shape[2]
        sl = bbox(labs["ED"])
        fig, axes = plt.subplots(2, D, figsize=(1.3 * D, 2.9), squeeze=False)
        for i, fr in enumerate(("ED", "ES")):
            for z in range(D):
                overlay(axes[i, z], ims[fr][sl[0], sl[1], z], labs[fr][sl[0], sl[1], z], f"{fr} z{z}")
        fig.suptitle(f"{r.id} expert labels on canonical image (green LV, yellow MYO, blue RV)", fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{ROOT}/figs/align/{r.id}.png", dpi=110)
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(f"{ROOT}/alignment_check.csv", index=False)
    thr = np.nanpercentile(df.C_aligned, 1)
    print(f"aligned C: min {df.C_aligned.min():.2f}  p1 {thr:.2f}  median {df.C_aligned.median():.2f}")
    for k in FAULTS:
        c = df[f"C_{k}"]
        caught = (c < thr).mean()
        print(f"fault {k:<9} median C {np.nanmedian(c):.2f}  caught (C < aligned p1) {caught * 100:.0f}%  "
              f"(fault lowers C vs aligned in {(c < df.C_aligned).mean() * 100:.0f}% of pairs)")


if __name__ == "__main__":
    main()
