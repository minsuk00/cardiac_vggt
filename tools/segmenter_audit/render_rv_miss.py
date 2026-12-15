"""docs/147 §12: render GT-cine RV masks (CineMA-acdc red, Task114 cyan) at CineMA's RV-ES phase, every z-plane,
for subjects where CineMA's GT-cine RV EF > 80 %. Inputs must be pre-extracted from the vote-R tars:
    python tools/segmenter_audit/render_rv_miss.py <extract_dir>
<extract_dir>/<task>/ef_in|ef_seg/... (tar layout). Output: scratch/eval/_segmenter_audit/figs/rv_miss_<id>.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
CASES = {  # id: (task, subject tag)
    "CMRx24_Train_P038": ("cmrx2024_af60_p1", "s013"),
    "CMRx25_R1test_Center005_Siemens_30T_Vida_P001": ("cmrx2025_af60_p0", "s003"),
    "CMRx25_R2val_Center004_Siemens_15T_Aera_P041": ("cmrx2025_af60_p0", "s033"),
    "CMRx25_R1test_Center006_UIH_30T_umr790_P017": ("cmrx2025_af60_p1", "s004"),
}


def main(ext):
    v = pd.read_csv(f"{ROOT}/results/vote_R_volumes.csv")
    for sid, (task, tag) in CASES.items():
        g = v[(v.id == sid) & (v.n == "gt") & v.cohort.str.endswith("af60")].sort_values("t")
        tc = int(g.t.iloc[g["CineMA-acdc|rv_ml"].argmin()])
        tt = int(g.t.iloc[g["Task114|rv_ml"].argmin()])
        rows = []
        for lab, t in (("CineMA ES", tc), ("Task114 ES", tt)):
            case = f"{task.rsplit('_', 1)[0]}__{tag}__gt__t{t:02d}"
            im = np.asarray(nib.load(f"{ext}/{task}/ef_in/{case}_0000.nii.gz").dataobj, float)
            sc = np.asarray(nib.load(f"{ROOT}/seg_cinema_acdc_s0_voteR/{task}/{case}.nii.gz").dataobj)
            st = np.asarray(nib.load(f"{ext}/{task}/ef_seg/{case}.nii.gz").dataobj)
            vc = g.loc[g.t == t, "CineMA-acdc|rv_ml"].item()
            vt = g.loc[g.t == t, "Task114|rv_ml"].item()
            rows.append((f"{lab} t={t}: RV CineMA {vc:.0f} mL / T114 {vt:.0f} mL", im, sc, st))
        nz = np.nonzero(rows[0][1])  # crop to the content (ROI-masked input), all z-planes with content
        x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
        zs = sorted(set(nz[2]))
        Z = len(zs)
        fig, ax = plt.subplots(2, Z, figsize=(2.4 * Z, 5.4))
        for i, (title, im, sc, st) in enumerate(rows):
            lo, hi = np.percentile(im[im > 0], [1, 99.5])
            for k, z in enumerate(zs):
                a = ax[i, k]
                a.imshow(im[x0:x1, y0:y1, z].T, cmap="gray", vmin=lo, vmax=hi)
                if (sc[x0:x1, y0:y1, z] == 3).any():
                    a.contour((sc[x0:x1, y0:y1, z] == 3).T, [0.5], colors="r", linewidths=1.2)
                if (st[x0:x1, y0:y1, z] == 3).any():
                    a.contour((st[x0:x1, y0:y1, z] == 3).T, [0.5], colors="c", linewidths=1.2)
                a.set_xticks([]); a.set_yticks([])
                a.set_title(f"z{z}", fontsize=8)
            ax[i, 0].set_ylabel(title.replace(": ", ":\n"), fontsize=8)
        fig.suptitle(f"{sid} GT cine (af60) — RV: CineMA-acdc red, Task114 cyan", fontsize=9)
        fig.tight_layout()
        out = f"{ROOT}/figs/rv_miss_{sid}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(out, "tc", tc, "tt", tt)


if __name__ == "__main__":
    main(sys.argv[1])
