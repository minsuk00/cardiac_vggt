"""Frame-correctness check for the aligned expert labels (docs/147; closes the gap that the
contrast check in check_alignment.py is blind to an ED/ES frame mix-up).

For every subject, a segmenter run on the ED (resp. ES) image must agree better with the expert
label of the SAME frame than with the other frame's label:
    Dice(seg(img_ED), lab_ED) > Dice(seg(img_ED), lab_ES)   and the ES analogue (LV, MYO).
A frame swap makes the inequality flip. Fault injection: swapping lab_ED/lab_ES must make it fail.

Usage (svr env): python tools/segmenter_audit/check_frames.py [seg_dir=seg_task114_3d_fullres]
"""
import sys

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * np.logical_and(a, b).sum() / s if s else np.nan


def main():
    seg_dir = sys.argv[1] if len(sys.argv) > 1 else "seg_task114_3d_fullres"
    subs = pd.read_csv(f"{ROOT}/aligned_subjects.csv")
    rows = []
    for sid in subs.id:
        lab = {f: np.asarray(nib.load(f"{ROOT}/aligned/{sid}/lab_{f}.nii.gz").dataobj) for f in ("ED", "ES")}
        seg = {f: np.asarray(nib.load(f"{ROOT}/{seg_dir}/gtroi__{sid}__{f}.nii.gz").dataobj) for f in ("ED", "ES")}
        r = {"id": sid}
        for L, n in ((1, "LV"), (2, "MYO")):
            for f, o in (("ED", "ES"), ("ES", "ED")):
                r[f"{n}_{f}_same"] = dice(seg[f] == L, lab[f] == L)
                r[f"{n}_{f}_other"] = dice(seg[f] == L, lab[o] == L)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{ROOT}/frame_check_{seg_dir}.csv", index=False)
    for n in ("LV", "MYO"):
        for f in ("ED", "ES"):
            ok = (df[f"{n}_{f}_same"] > df[f"{n}_{f}_other"])
            print(f"{n} {f}: same-frame label wins in {ok.sum()}/{len(df)}  "
                  f"(median Dice same {df[f'{n}_{f}_same'].median():.3f} vs other {df[f'{n}_{f}_other'].median():.3f}); "
                  f"swapped-label fault caught in {ok.sum()}/{len(df)}")
    both = ((df.LV_ED_same > df.LV_ED_other) & (df.LV_ES_same > df.LV_ES_other))
    print(f"LV: both frames correct in {both.sum()}/{len(df)} -> a global ED/ES swap would fail in all of them")


if __name__ == "__main__":
    main()
