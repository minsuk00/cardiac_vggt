"""docs/147 §13: visual QC of the CineMA-acdc segmentation of every GT cine (vote-R af60 bundles; 179 subjects).

Per subject, 3 rows x all content z-planes (cropped to the heart ROI): ED (LV max), LV-ES (LV min), RV-ES (RV min).
Contours: LV red, MYO yellow, RV cyan. Image = eval GT cine x mask_heart_pad10 (= the segmenter's input).
Light (reads 3 phases per subject from the eval bundles + the GPFS CineMA masks); safe on a login node.

    python tools/segmenter_audit/render_gt_qc.py   -> scratch/eval/_segmenter_audit/figs/gt_qc/sheet_XX.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
BUNDLES = "/home/minsukc/vggt-latent-fusion/temp/owned1/eval60_full"
OUT = f"{ROOT}/figs/gt_qc"
PER_SHEET = 3
COL = {1: "r", 2: "y", 3: "c"}


def load(path):
    return np.asarray(nib.load(path).dataobj)


def main(ids=None):
    """ids: optional subject ids -> one larger sheet per subject (figs/gt_qc/subj_<id>.png), no index.csv."""
    global PER_SHEET
    os.makedirs(OUT, exist_ok=True)
    man = pd.read_csv(f"{ROOT}/inputs_voteR_manifest.csv")
    man = man[(man.n == "gt") & man.cohort.str.endswith("af60")]
    if ids:
        man = man[man.id.isin(ids)]
        PER_SHEET = 1
    vol = pd.read_csv(f"{ROOT}/results/vote_R_volumes.csv")
    vol = vol[(vol.n == "gt") & vol.cohort.str.endswith("af60")]
    subs = man[["cohort", "id", "task"]].drop_duplicates().sort_values(["cohort", "id"]).to_numpy()
    index = []
    for k0 in range(0, len(subs), PER_SHEET):
        chunk = subs[k0:k0 + PER_SHEET]
        panels = []
        for coh, sid, task in chunk:
            g = vol[(vol.id == sid) & (vol.cohort == coh)].sort_values("t")
            lv, rv = g["CineMA-acdc|lv_ml"].to_numpy(), g["CineMA-acdc|rv_ml"].to_numpy()
            ts = g.t.to_numpy()
            roi = load(f"{BUNDLES}/{coh}/out/{sid}/mask_heart_pad10.nii.gz") > 0
            rows = []
            for lab, t in (("ED", ts[lv.argmax()]), ("LV-ES", ts[lv.argmin()]), ("RV-ES", ts[rv.argmin()])):
                im = load(f"{BUNDLES}/{coh}/out/{sid}/gt/gt_t{t:02d}.nii.gz").astype(float) * roi
                case = man[(man.id == sid) & (man.t == t)].case.item()
                sg = load(f"{ROOT}/seg_cinema_acdc_s0_voteR/{task}/{case}.nii.gz")
                i = int(np.where(ts == t)[0][0])
                rows.append((f"{lab} t{t}\nLV {lv[i]:.0f} RV {rv[i]:.0f}", im, sg))
            ef_l = (lv.max() - lv.min()) / lv.max() * 100
            ef_r = (rv.max() - rv.min()) / rv.max() * 100 if rv.max() > 0 else np.nan
            panels.append((f"{sid}  (CineMA GT EF: LV {ef_l:.0f} / RV {ef_r:.0f})", roi, rows))
            index.append({"sheet": k0 // PER_SHEET, "id": sid, "cohort": coh, "ef_lv": ef_l, "ef_rv": ef_r})
        Z = max(int(np.any(p[1], axis=(0, 1)).sum()) for p in panels)
        fig, ax = plt.subplots(3 * len(panels), Z, figsize=(1.35 * Z, 1.45 * 3 * len(panels)), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for pi, (title, roi, rows) in enumerate(panels):
            nz = np.nonzero(roi)
            x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
            zs = sorted(set(nz[2]))
            for ri, (lab, im, sg) in enumerate(rows):
                r = 3 * pi + ri
                vals = im[roi]
                lo, hi = np.percentile(vals, [1, 99.5])
                for k, z in enumerate(zs):
                    a = ax[r, k]
                    a.imshow(im[x0:x1, y0:y1, z].T, cmap="gray", vmin=lo, vmax=hi)
                    for l, c in COL.items():
                        m = sg[x0:x1, y0:y1, z] == l
                        if m.any():
                            a.contour(m.T, [0.5], colors=c, linewidths=0.6)
                    if ri == 0:
                        a.set_title(f"z{z}", fontsize=6)
                ax[r, 0].text(-0.08, 0.5, lab, transform=ax[r, 0].transAxes, fontsize=6, ha="right", va="center")
            ax[3 * pi, 0].text(0, 1.35, title, transform=ax[3 * pi, 0].transAxes, fontsize=8, weight="bold")
        fig.subplots_adjust(left=0.07, right=0.995, top=0.95, bottom=0.01, wspace=0.03, hspace=0.25)
        name = f"subj_{chunk[0][1]}" if ids else f"sheet_{k0 // PER_SHEET:02d}"
        fig.savefig(f"{OUT}/{name}.png", dpi=130 if ids else 80)
        plt.close(fig)
        print(name, [c[1] for c in chunk], flush=True)
    if not ids:
        pd.DataFrame(index).to_csv(f"{OUT}/index.csv", index=False)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
