"""Prove the label-alignment check catches deliberately misaligned labels (docs/147, step 1).

Detector: LV Dice between an independent segmentation of the SAME image (CineMA-mnms and
Task114 on GT x ROI, per frame) and the expert label. A label passes if, at BOTH ED and ES,
the Dice is >= the threshold = the minimum Dice over all 69 correctly aligned subjects for that
segmenter/frame. So there are, by construction, 0 false alarms on the aligned set.
A label is flagged if either segmenter puts it below threshold.

Faults injected on every subject (in memory):
  zflip     label z-order reversed       (apex/base swap)
  xflip     label x reversed             (L/R)
  shift4px  label rolled 4 px (5.6 mm) along x
  shift2px  label rolled 2 px (2.8 mm) along x   (subtle)
  zshift1   label rolled 1 slice along z (off-by-one plane)
  edswap    ED label used for the ES frame and vice versa (wrong frame)
plus the on-disk fault from `align_labels.py --inject-fault ACDC_patient102` (aligned_FAULT/).

Usage (svr env): python tools/segmenter_audit/fault_injection.py
"""
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
SEGS = {"Task114": "seg_task114_3d_fullres", "CineMA-mnms": "seg_cinema_mnms_s0"}
EXCLUDE = {"MNMs_C2J0K3"}
FAULTS = {
    "zflip": lambda L, O: L[:, :, ::-1],
    "xflip": lambda L, O: L[::-1, :, :],
    "shift4px": lambda L, O: np.roll(L, 4, axis=0),
    "shift2px": lambda L, O: np.roll(L, 2, axis=0),
    "zshift1": lambda L, O: np.roll(L, 1, axis=2),
    "edswap": lambda L, O: O,            # the OTHER frame's label
}


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * np.logical_and(a, b).sum() / s if s else 0.0


def main():
    subs = [s for s in pd.read_csv(f"{ROOT}/aligned_subjects.csv").id if s not in EXCLUDE]
    rows = []
    for sid in subs:
        lab = {f: np.asarray(nib.load(f"{ROOT}/aligned/{sid}/lab_{f}.nii.gz").dataobj) for f in ("ED", "ES")}
        segs = {s: {f: np.asarray(nib.load(f"{ROOT}/{d}/gtroi__{sid}__{f}.nii.gz").dataobj) for f in ("ED", "ES")}
                for s, d in SEGS.items()}
        variants = {"aligned": lab}
        for k, fn in FAULTS.items():
            variants[k] = {"ED": fn(lab["ED"], lab["ES"]), "ES": fn(lab["ES"], lab["ED"])}
        if sid == "ACDC_patient102":
            variants["disk_FAULT"] = {f: np.asarray(nib.load(f"{ROOT}/aligned_FAULT/{sid}/lab_{f}.nii.gz").dataobj)
                                      for f in ("ED", "ES")}
        for v, L in variants.items():
            r = {"id": sid, "variant": v}
            for s in SEGS:
                for f in ("ED", "ES"):
                    r[f"{s}_{f}"] = dice(segs[s][f] == 1, L[f] == 1)
            rows.append(r)
    df = pd.DataFrame(rows)
    al = df[df.variant == "aligned"]
    thr = {c: al[c].min() for c in df.columns if c not in ("id", "variant")}
    flag = np.zeros(len(df), bool)
    for c, t in thr.items():
        flag |= (df[c] < t).to_numpy()
    df["flagged"] = flag
    df.to_csv(f"{ROOT}/fault_injection.csv", index=False)
    print("thresholds (min aligned LV Dice):", {k: round(v, 3) for k, v in thr.items()})
    print(df.groupby("variant").flagged.agg(["sum", "count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
