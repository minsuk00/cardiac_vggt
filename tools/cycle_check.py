#!/usr/bin/env python
"""Does each split-v3 GT cine close into ONE cardiac cycle (t11 -> t0)? Measurement behind split v4 (docs/149).
Per subject, from the 12 on-disk GT phases (inputs_{train,val,test}gt_manifest.csv of the segmenter audit) and their
CineMA-acdc segmentations (seg_cinema_acdc_s0_{split}gt/):
  lv0..lv11 = CineMA LV volume (mL) per phase; ed = argmax, es = argmin
  refill    = (LV_t11 - min) / (max - min)                         (1 = t11 back at ED)
  img_far   = D(t11, t0) / max_k D(tk, t0);  img_jump = D(t11, t0) / median_k D(tk, tk+1)
              D = mean |a - b| of per-frame, per-slice z-scored intensities inside the dilated LV+MYO union over all
              phases (the segmentation fixes WHERE to look, never WHEN) -- a segmentation-free cross-check.
  d0_0..d0_11 = D(t0, tk)
The v4 rule itself (wrap = |f(t11) - f(t0)| >= 0.6) is applied in tools/build_curated_split_v4.py.
    python tools/cycle_check.py metrics <out.csv> --procs 8
    python tools/cycle_check.py --metrics <metrics.csv> --procs 8 render <out_dir> <id> [<id> ...]
Figure: rows = up to 5 LV planes (apex -> base), cols = ES, t8..t11 | t0..t2 (t0 framed red), LV contour red;
right panel = CineMA LV curve and image distance to t0. Writes only new paths. Needs scratch/ (repo symlink).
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
from scipy.ndimage import binary_dilation, find_objects

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(ROOT, "scratch", "eval", "_segmenter_audit")
SPLIT = os.path.join(ROOT, "training", "splits", "pooled_curated_v3.txt")


def v3():
    sp, cur = {}, None
    for l in open(SPLIT):
        l = l.strip()
        if not l or l.startswith("#"):
            continue
        if l.startswith("["):
            cur = l[1:-1]
            continue
        sp[l.split("/")[-1]] = cur
    return sp


def manifest():
    m = pd.concat([pd.read_csv(f"{AUD}/inputs_{s}gt_manifest.csv").assign(split=s) for s in ("train", "val", "test")])
    sp = v3()
    m = m[m.id.isin(sp) & (m.split == m.id.map(sp))]
    assert m.id.nunique() == len(sp) == 875, (m.id.nunique(), len(sp))
    return m


def load(g):
    g = g.sort_values("t")
    s = g.split.iloc[0]
    I = np.stack([np.asarray(nib.load(p).dataobj, np.float32) for p in g.inp])                       # (12, X, Y, Z)
    S = np.stack([np.asarray(nib.load(f"{AUD}/seg_cinema_acdc_s0_{s}gt/{r.task}/{r.case}.nii.gz").dataobj)
                  for r in g.itertuples()])
    vox = float(np.prod(nib.load(g.inp.iloc[0]).header.get_zooms()[:3])) / 1000.0
    return I, S, vox


def dist(I, S):
    """(12, 12) image distance matrix inside the dilated LV+MYO union, per-frame per-slice z-scored."""
    mask = binary_dilation(np.isin(S, (1, 2)).any(0), np.ones((11, 11, 1), bool))
    zs = [z for z in range(I.shape[3]) if mask[..., z].sum() > 50]
    F = []
    for t in range(12):
        v = []
        for z in zs:
            x = I[t][..., z][mask[..., z]]
            v.append((x - x.mean()) / (x.std() + 1e-6))
        F.append(np.concatenate(v))
    F = np.stack(F)
    return np.abs(F[:, None] - F[None]).mean(-1)


def metric_one(job):
    sid, g = job
    I, S, vox = load(g)
    lv = (S == 1).sum((1, 2, 3)) * vox
    D = dist(I, S)
    steps = [D[k, k + 1] for k in range(11)]
    return {"id": sid, "split": g.split.iloc[0],
            "refill": float((lv[11] - lv.min()) / (lv.max() - lv.min())),
            "es": int(lv.argmin()), "ed": int(lv.argmax()),
            "img_far": float(D[11, 0] / D[0].max()), "img_jump": float(D[11, 0] / np.median(steps)),
            **{f"lv{t}": float(lv[t]) for t in range(12)}, **{f"d0_{t}": float(D[0, t]) for t in range(12)}}


def render_one(job):
    sid, g, row, out = job
    I, S, _ = load(g)
    es = int(row.es)
    lvz = [z for z in range(I.shape[3]) if (S[:, ..., z] == 1).any(0).sum() > 30]
    zs = sorted(set(lvz[int(round(i))] for i in np.linspace(0, len(lvz) - 1, min(5, len(lvz)))))
    sl = find_objects(np.isin(S, (1, 2, 3)).any(0).astype(int))[0]
    pad = 12
    x0, x1 = max(sl[0].start - pad, 0), sl[0].stop + pad
    y0, y1 = max(sl[1].start - pad, 0), sl[1].stop + pad
    cols = [es, 8, 9, 10, 11, 0, 1, 2]
    fig = plt.figure(figsize=(len(cols) * 1.9 + 4.2, len(zs) * 1.9 + 0.6))
    gs = fig.add_gridspec(len(zs), len(cols) + 2, width_ratios=[1] * len(cols) + [0.15, 2.2])
    for r, z in enumerate(zs):
        lo, hi = np.percentile(I[:, x0:x1, y0:y1, z], [1, 99.5])
        for c, t in enumerate(cols):
            a = fig.add_subplot(gs[r, c])
            a.imshow(I[t, x0:x1, y0:y1, z].T, cmap="gray", vmin=lo, vmax=hi)
            a.contour((S[t, x0:x1, y0:y1, z] == 1).T, [0.5], colors="r", linewidths=0.6)
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(f"ES=t{t}" if c == 0 else f"t{t}", fontsize=9, color="r" if t == 0 else "k")
            if c == 0:
                a.set_ylabel(f"z{z}" + (" apex" if r == 0 else " base" if r == len(zs) - 1 else ""), fontsize=8)
            if t == 0:
                for s in a.spines.values():
                    s.set_edgecolor("r"); s.set_linewidth(2)
    a = fig.add_subplot(gs[:, -1])
    lv = np.array([row[f"lv{t}"] for t in range(12)])
    d0 = np.array([row[f"d0_{t}"] for t in range(12)])
    tt = np.arange(13)
    a.plot(tt, np.r_[lv, lv[0]], "o-", color="r", label="CineMA LV (mL)")
    a.set_xlabel("frame (12 = t0 again)"); a.set_xticks(tt)
    a2 = a.twinx()
    a2.plot(tt, np.r_[d0, d0[0]], "s--", color="b", label="image dist to t0")
    a.legend(loc="upper left", fontsize=7); a2.legend(loc="upper right", fontsize=7)
    fig.suptitle(f"{sid}  [{row.split}]  refill={row.refill:.2f}  img_far={row.img_far:.2f}  "
                 f"img_jump={row.img_jump:.1f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/{sid}.png", dpi=70)
    plt.close(fig)
    return sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "render"])
    ap.add_argument("out")
    ap.add_argument("--metrics")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    m = manifest()
    if a.cmd == "metrics":
        assert not os.path.exists(a.out), f"{a.out} exists (never overwritten)"
        with Pool(a.procs) as p:
            rows = list(p.imap_unordered(metric_one, list(m.groupby("id")), chunksize=4))
        pd.DataFrame(rows).sort_values("id").to_csv(a.out, index=False)
        print(len(rows), "subjects ->", a.out)
    else:
        d = pd.read_csv(a.metrics).set_index("id")
        os.makedirs(a.out, exist_ok=True)
        jobs = [(s, m[m.id == s], d.loc[s], a.out) for s in dict.fromkeys(a.ids)]
        with Pool(a.procs) as p:
            n = sum(1 for _ in p.imap_unordered(render_one, jobs))
        print(n, "figures ->", a.out)


if __name__ == "__main__":
    main()
