"""Blinded visual review of whether a cine closes into one cardiac cycle (docs/148 v4 split): per subject one PNG,
IMAGES ONLY (no segmentation, no LV curve, no refill value, file named by an opaque code), so a grader judges the
t11 -> t0 join from the pixels alone. Rows = 3 z-planes (apical / mid / basal third of the heart ROI), columns =
t0..t11 then t0 again, with a red bar between t11 and the repeated t0.
    python latent/scripts/cycle_review.py <out_dir> <key.csv> --procs 8 <id> [<id> ...]
key.csv (NEW file) maps code -> id; the ids are shuffled with a fixed seed before coding.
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
MANS = [f"{ROOT}/inputs_{s}gt_manifest.csv" for s in ("train", "val", "test")]


def render(job):
    code, g, out = job
    g = g.sort_values("t")
    roi = np.asarray(nib.load(g.roi.iloc[0]).dataobj) > 0
    nz = np.nonzero(roi)
    x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
    zs = sorted(set(nz[2]))
    zs = [zs[len(zs) // 5], zs[len(zs) // 2], zs[4 * len(zs) // 5]]
    I = [np.asarray(nib.load(p).dataobj, float) for p in g.inp]
    lo, hi = np.percentile(np.stack(I)[:, roi], [1, 99.5])
    fig, ax = plt.subplots(3, 13, figsize=(13 * 1.2, 3 * 1.3))
    for r, z in enumerate(zs):
        for c, im in enumerate(I + I[:1]):
            a = ax[r, c]
            a.imshow(im[x0:x1, y0:y1, z].T, cmap="gray", vmin=lo, vmax=hi)
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(f"t{c % 12}" + (" (=t0)" if c == 12 else ""), fontsize=8)
        ax[r, 0].set_ylabel(["apical", "mid", "basal"][r], fontsize=7)
    fig.suptitle(code, fontsize=9)
    fig.tight_layout()
    b = ax[0, 12].get_position()
    fig.add_artist(plt.Line2D([b.x0 - 0.004] * 2, [0.02, 0.92], color="r", lw=2))
    fig.savefig(f"{out}/{code}.png", dpi=80)
    plt.close(fig)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("key")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("ids", nargs="+")
    a = ap.parse_args()
    assert not os.path.exists(a.key), f"{a.key} exists (never overwritten)"
    m = pd.concat([pd.read_csv(p) for p in MANS if os.path.exists(p)])
    ids = list(dict.fromkeys(a.ids))
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    key = pd.DataFrame({"code": [f"S{i:03d}" for i in range(len(ids))], "id": ids})
    missing = set(ids) - set(m.id)
    assert not missing, sorted(missing)[:5]
    os.makedirs(a.out, exist_ok=True)
    key.to_csv(a.key, index=False)
    jobs = [(c, m[m.id == s], a.out) for c, s in zip(key.code, key.id)]
    with Pool(a.procs) as p:
        n = sum(1 for _ in p.imap_unordered(render, jobs))
    print(n, "figures ->", a.out)


if __name__ == "__main__":
    main()
