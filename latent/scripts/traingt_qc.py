"""CineMA-acdc on the 628 TRAIN GT cines (latent/scripts/traingt_cinema.sh): volumes, automatic flags and QC figures,
for the visual QC that builds split v4 (docs/148 §8f TODO). Val/test were QC'd the same way in docs/147 §13-§14.
Writes only NEW paths under scratch/eval/_segmenter_audit/:
    python latent/scripts/traingt_qc.py score    -> results/traingt_volumes.csv (per subject x phase, LV/MYO/RV mL)
                                                     results/traingt_flags.csv  (per subject, automatic flags)
    python latent/scripts/traingt_qc.py render --procs 8 [ids...] -> figs/traingt_qc_cinema/<id>.png
Figure = the val layout (rows ED / LV-ES / RV-ES over every z-plane, LV red, MYO yellow, RV cyan) plus a 4th row:
the 12-phase LV and RV curves, so a backward phi run or a dropped phase is visible.
Flags (CineMA LV, label 1): back = largest backward run of the vol label in f units (docs/148 §8d);
blank = z-planes whose image is all zero at some phase; lvdrop = (phase, z) where LV is 0 but the plane's
median LV over phases is > 50 voxels; ef = LV EF %.
"""
import argparse
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
RES = f"{ROOT}/results"
SET = "train"                                          # --set; SEG/FIG follow it (main)
SEG = f"{ROOT}/seg_cinema_acdc_s0_traingt"
FIG = f"{ROOT}/figs/traingt_qc_cinema"
LAB = {"lv": 1, "myo": 2, "rv": 3}
COL = {1: "r", 2: "y", 3: "c"}


N_SUBJ = {"train": 628, "val": 90, "test": 180}      # v2 lists (val/test = v3 + the docs/147 QC drops)


def man():
    m = pd.read_csv(f"{ROOT}/inputs_{SET}gt_manifest.csv")
    assert len(m) == 12 * N_SUBJ[SET] and m.id.nunique() == N_SUBJ[SET], (SET, len(m))
    return m


def backward(v):
    """Largest backward run of the vol label over one cycle from ED, in f units."""
    v = np.asarray(v, float)
    ed, es = int(v.argmax()), int(v.argmin())
    Ls = (es - ed) % 12
    f = (v - v.min()) / (v.max() - v.min())
    fr = f[[(ed + i) % 12 for i in range(12)] + [ed]]
    sy, di = fr[:Ls + 1], fr[Ls:]
    return float(max((sy - np.minimum.accumulate(sy)).max(), (np.maximum.accumulate(di) - di).max()))


def score_one(g):
    rows, blank, lvz = [], set(), []
    for _, r in g.sort_values("t").iterrows():
        im = nib.load(r.inp)
        img = np.asarray(im.dataobj, np.float32)
        s = np.asarray(nib.load(f"{SEG}/{r.task}/{r.case}.nii.gz").dataobj)
        vox = float(np.prod(im.header.get_zooms()[:3])) / 1000.0
        rows.append({"id": r.id, "task": r.task, "t": r.t, **{f"{k}_ml": float((s == l).sum()) * vox for k, l in LAB.items()}})
        blank |= {z for z in range(img.shape[2]) if not img[..., z].any()}
        lvz.append((s == 1).sum((0, 1)))
    lvz = np.stack(lvz, 1)                                                  # (Z, 12)
    med = np.median(lvz, 1)
    drop = [(t, z) for z in range(lvz.shape[0]) for t in range(12) if lvz[z, t] == 0 and med[z] > 50]
    lv = np.array([r["lv_ml"] for r in rows])
    flag = {"id": g.id.iloc[0], "task": g.task.iloc[0], "back": round(backward(lv), 3) if lv.max() > lv.min() else 1.0,
            "blank": " ".join(map(str, sorted(blank))), "lvdrop": " ".join(f"t{t}z{z}" for t, z in drop),
            "ef": round(100 * (lv.max() - lv.min()) / lv.max(), 1) if lv.max() > 0 else 0.0,
            "edv_ml": round(lv.max(), 1)}
    return rows, flag


def render(job):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sid, g, m, fl = job
    lv, rv, ts = g.lv_ml.to_numpy(), g.rv_ml.to_numpy(), g.t.to_numpy()
    r0 = m.iloc[0]
    roi = np.asarray(nib.load(r0.roi).dataobj) > 0
    nz = np.nonzero(roi)
    x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
    zs = sorted(set(nz[2]))
    fig = plt.figure(figsize=(2.0 * len(zs), 8.6))
    gs = fig.add_gridspec(4, len(zs), height_ratios=[1, 1, 1, 0.9])
    for ri, (lab, i) in enumerate((("ED", lv.argmax()), ("LV-ES", lv.argmin()), ("RV-ES", rv.argmin()))):
        t = int(ts[i])
        r = m[m.t == t].iloc[0]
        im = np.asarray(nib.load(r.inp).dataobj, float) * roi
        sg = np.asarray(nib.load(f"{SEG}/{r.task}/{r.case}.nii.gz").dataobj)
        lo, hi = np.percentile(im[roi], [1, 99.5])
        for k, z in enumerate(zs):
            a = fig.add_subplot(gs[ri, k])
            a.imshow(im[x0:x1, y0:y1, z].T, cmap="gray", vmin=lo, vmax=hi)
            for l, c in COL.items():
                mk = sg[x0:x1, y0:y1, z] == l
                if mk.any():
                    a.contour(mk.T, [0.5], colors=c, linewidths=0.9)
            a.set_xticks([]); a.set_yticks([])
            if ri == 0:
                a.set_title(f"z{z}", fontsize=8)
            if k == 0:
                a.set_ylabel(f"{lab} t{t}\nLV {lv[i]:.0f} RV {rv[i]:.0f} mL", fontsize=8)
    a = fig.add_subplot(gs[3, :])
    a.plot(ts, lv, "o-", color="r", ms=3, label="LV"); a.plot(ts, rv, "o-", color="c", ms=3, label="RV")
    a.set_xticks(range(12)); a.set_xlabel("phase", fontsize=8); a.set_ylabel("mL", fontsize=8)
    a.legend(fontsize=7, frameon=False); a.tick_params(labelsize=7)
    efr = (rv.max() - rv.min()) / rv.max() * 100 if rv.max() > 0 else float("nan")
    fig.suptitle(f"{sid} — CineMA-acdc on TRAIN GT cine — EF LV {fl.ef:.0f} / RV {efr:.0f} — back {fl.back:.2f}"
                 f" — blank z [{fl.blank}] — LV drop [{fl.lvdrop}] — LV red, MYO yellow, RV cyan", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIG}/{sid}.png", dpi=100)
    plt.close(fig)
    return sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["score", "render"])
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--set", default="train", choices=list(N_SUBJ), help="val/test: same recipe on those GT cines")
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    global SET, SEG, FIG                                 # read by the Pool workers (fork)
    SET, SEG, FIG = a.set, f"{ROOT}/seg_cinema_acdc_s0_{a.set}gt", f"{ROOT}/figs/{a.set}gt_qc_cinema"
    m = man()
    if a.mode == "score":
        out = [f"{RES}/{SET}gt_volumes.csv", f"{RES}/{SET}gt_flags.csv"]
        assert not any(os.path.exists(p) for p in out), f"{out} exist (never overwritten)"
        with Pool(a.procs) as p:
            res = p.map(score_one, [g for _, g in m.groupby("id")])
        pd.DataFrame([r for rr, _ in res for r in rr]).to_csv(out[0], index=False)
        f = pd.DataFrame([fl for _, fl in res]).sort_values("back", ascending=False)
        f.to_csv(out[1], index=False)
        print(f"{len(f)} subjects; back>0.05 {int((f.back > 0.05).sum())}, blank {int((f.blank != '').sum())}, "
              f"lvdrop {int((f.lvdrop != '').sum())}")
        return
    os.makedirs(FIG, exist_ok=True)
    v = pd.read_csv(f"{RES}/{SET}gt_volumes.csv")
    fl = pd.read_csv(f"{RES}/{SET}gt_flags.csv", keep_default_na=False).set_index("id")
    ids = a.ids or sorted(m.id.unique())
    jobs = [(s, v[v.id == s].sort_values("t"), m[m.id == s], fl.loc[s]) for s in ids]
    with Pool(a.procs) as p:
        for i, s in enumerate(p.imap_unordered(render, jobs)):
            if i % 100 == 0:
                print(i, s, flush=True)
    print("figs", len(os.listdir(FIG)))


if __name__ == "__main__":
    main()
