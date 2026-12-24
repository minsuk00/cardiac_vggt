"""Step 2 of the segmenter audit (docs/147): write every segmenter INPUT volume, once, as
`<case>_0000.nii.gz` (nnU-Net naming; CineMA reads the same files).

Case id = `<cond>__<subject>__<frame>`. All volumes live in the scored-cine frame
(1.4 x 1.4 x dz, 256 x 256 x D, intensity [0, 1]).

GT conditions (frame in {ED, ES} = the EXPERT-labelled native frames, from aligned/):
  gtfull            image as is (full FOV)
  gtroi             image x mask_heart_pad10            (= the eval protocol's crop)
  blurip{1,2,3}     in-plane Gaussian sigma = 1/2/3 px (1.4/2.8/4.2 mm), then x ROI
  blurtp{1,2}       through-plane Gaussian sigma = 0.5/1.0 slice, then x ROI
Recon conditions (frame in t00..t11 of the GATED cohort, every arm x ROI, as ef_dice.py dump):
  rec_gt, rec_<arm> cine_gt / <arm>/cine_breath.nii.gz phase t  x mask_heart_pad10

Usage (svr env): python tools/segmenter_audit/build_inputs.py
"""
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

REPO = "/home/minsukc/vggt"
ROOT = f"{REPO}/scratch/eval/_segmenter_audit"
VOL = f"{REPO}/evaluation/volumes"
ARMS = ["vggt_final518_diff1000_ep300", "fetal_cmr_4d", "svrtk3d_scatter"]
BLUR = {"blurip1": (1.0, 1.0, 0.0), "blurip2": (2.0, 2.0, 0.0), "blurip3": (3.0, 3.0, 0.0),
        "blurtp1": (0.0, 0.0, 0.5), "blurtp2": (0.0, 0.0, 1.0)}


def save(a, aff, path):
    if not os.path.exists(path):
        nib.save(nib.Nifti1Image(np.asarray(a, np.float32), aff), path)


def main():
    subs = pd.read_csv(f"{ROOT}/aligned_subjects.csv")
    out = f"{ROOT}/inputs"
    os.makedirs(out, exist_ok=True)
    man = []
    for _, r in subs.iterrows():
        sd = f"{VOL}/{r.cohort}/out/{r.id}"
        roi_img = nib.load(f"{sd}/mask_heart_pad10.nii.gz")
        roi = np.asarray(roi_img.dataobj) > 0
        for fr in ("ED", "ES"):
            im = nib.load(f"{ROOT}/aligned/{r.id}/img_{fr}.nii.gz")
            a = np.asarray(im.dataobj, np.float32)
            assert roi.shape == a.shape, (r.id, roi.shape, a.shape)
            vols = {"gtfull": a, "gtroi": a * roi}
            for k, s in BLUR.items():
                vols[k] = gaussian_filter(a, sigma=s, mode="nearest") * roi
            for cond, v in vols.items():
                case = f"{cond}__{r.id}__{fr}"
                save(v, im.affine, f"{out}/{case}_0000.nii.gz")
                man.append({"case": case, "cond": cond, "id": r.id, "frame": fr, "cohort": r.cohort})
        for arm in ["gt"] + ARMS:
            p = f"{sd}/cine_gt.nii.gz" if arm == "gt" else f"{sd}/{arm}/cine_breath.nii.gz"
            ci = nib.load(p)
            c = np.asarray(ci.dataobj, np.float32)
            assert c.shape[:3] == roi.shape and c.shape[3] == 12, (p, c.shape)
            for t in range(12):
                case = f"rec_{arm}__{r.id}__t{t:02d}"
                save(c[..., t] * roi, ci.affine, f"{out}/{case}_0000.nii.gz")
                man.append({"case": case, "cond": f"rec_{arm}", "id": r.id, "frame": f"t{t:02d}",
                            "cohort": r.cohort})
        print(r.id, flush=True)
    pd.DataFrame(man).to_csv(f"{ROOT}/inputs_manifest.csv", index=False)
    print(f"{len(man)} inputs -> {out}")


if __name__ == "__main__":
    main()
