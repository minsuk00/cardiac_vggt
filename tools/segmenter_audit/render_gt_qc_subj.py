"""docs/147 §13: per-subject visual QC figure of a segmenter's masks on the GT cine (vote-R af60 bundles, 180 subjects).

One PNG per subject: 3 rows (ED = LV max, LV-ES = LV min, RV-ES = RV min, under THIS segmenter's own curve)
x all content z-planes, cropped to the heart ROI. Contours: LV red, MYO yellow, RV cyan.
Image = eval GT cine x mask_heart_pad10 (= the segmenter's input).

    python tools/segmenter_audit/render_gt_qc_subj.py {cinema|task114} [--procs N] [ids...]
    -> scratch/eval/_segmenter_audit/figs/gt_qc_{cinema,task114}/<id>.png
Masks: CineMA = seg_cinema_acdc_s0_voteR/<task>/<case>; Task114 = seg_task114_voteR_gt/<task>/<case>
(extracted from the vote-R ef_nifti.tar ef_seg by rescore job, see docs/147 §13). Run on a compute node.
"""
import argparse
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
BUNDLES = "/home/minsukc/vggt-latent-fusion/temp/owned1/eval60_full"
SEG = {"cinema": ("CineMA-acdc", f"{ROOT}/seg_cinema_acdc_s0_voteR"),
       "task114": ("Task114", f"{ROOT}/seg_task114_voteR_gt")}
COL = {1: "r", 2: "y", 3: "c"}


def load(path):
    return np.asarray(nib.load(path).dataobj)


def render(job):
    seg, coh, sid, task, cases, g = job
    col, segdir = SEG[seg]
    out = f"{ROOT}/figs/gt_qc_{seg}/{sid}.png"
    lv, rv, ts = g[f"{col}|lv_ml"].to_numpy(), g[f"{col}|rv_ml"].to_numpy(), g.t.to_numpy()
    roi = load(f"{BUNDLES}/{coh}/out/{sid}/mask_heart_pad10.nii.gz") > 0
    nz = np.nonzero(roi)
    x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
    zs = sorted(set(nz[2]))
    fig, ax = plt.subplots(3, len(zs), figsize=(2.0 * len(zs), 6.6), squeeze=False)
    for ri, (lab, i) in enumerate((("ED", lv.argmax()), ("LV-ES", lv.argmin()), ("RV-ES", rv.argmin()))):
        t = int(ts[i])
        im = load(f"{BUNDLES}/{coh}/out/{sid}/gt/gt_t{t:02d}.nii.gz").astype(float) * roi
        sg = load(f"{segdir}/{task}/{cases[t]}.nii.gz")
        lo, hi = np.percentile(im[roi], [1, 99.5])
        for k, z in enumerate(zs):
            a = ax[ri, k]
            a.imshow(im[x0:x1, y0:y1, z].T, cmap="gray", vmin=lo, vmax=hi)
            for l, c in COL.items():
                m = sg[x0:x1, y0:y1, z] == l
                if m.any():
                    a.contour(m.T, [0.5], colors=c, linewidths=0.9)
            a.set_xticks([]); a.set_yticks([])
            if ri == 0:
                a.set_title(f"z{z}", fontsize=8)
        ax[ri, 0].set_ylabel(f"{lab} t{t}\nLV {lv[i]:.0f} RV {rv[i]:.0f} mL", fontsize=8)
    efl = (lv.max() - lv.min()) / lv.max() * 100
    efr = (rv.max() - rv.min()) / rv.max() * 100 if rv.max() > 0 else float("nan")
    fig.suptitle(f"{sid} — {col} on GT cine — EF LV {efl:.0f} / RV {efr:.0f} — LV red, MYO yellow, RV cyan",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg", choices=list(SEG))
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    os.makedirs(f"{ROOT}/figs/gt_qc_{a.seg}", exist_ok=True)
    man = pd.read_csv(f"{ROOT}/inputs_voteR_manifest.csv")
    man = man[(man.n == "gt") & man.cohort.str.endswith("af60")]
    vol = pd.read_csv(f"{ROOT}/results/vote_R_volumes.csv")
    vol = vol[(vol.n == "gt") & vol.cohort.str.endswith("af60")]
    if a.ids:
        man = man[man.id.isin(a.ids)]
    jobs = []
    for (coh, sid, task), m in man.groupby(["cohort", "id", "task"]):
        g = vol[(vol.id == sid) & (vol.cohort == coh)].sort_values("t")
        jobs.append((a.seg, coh, sid, task, dict(zip(m.t, m.case)), g))
    with Pool(a.procs) as p:
        for sid in p.imap_unordered(render, jobs):
            print(sid, flush=True)
    print("rendered", len(jobs))


if __name__ == "__main__":
    main()
