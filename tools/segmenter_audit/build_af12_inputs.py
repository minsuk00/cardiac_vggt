"""Extension of the segmenter audit (docs/147): segmenter sensitivity of the PAPER's af12 result.

No expert labels exist for most af12 subjects, so this measures only whether the paper-style
pseudo-truth comparison (method EF vs GT-cine EF, same segmenter) changes with the segmenter.
Writes ROI-masked 12-phase inputs (exactly as ef_dice.py dump: cine x mask_heart_pad10) for every
af12 test subject x {GT cine, VGGT diff1000, Fetal CMR 4D} to inputs_af12/. Task114 values are
taken from the stored paper EF jsons (evaluation/metric_results/test/<cohort>/ef/<arm>.json).

Usage (svr env): python tools/segmenter_audit/build_af12_inputs.py
"""
import os

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
VOL = "/home/minsukc/vggt/evaluation/volumes"
COHORTS = ["acdc_af12", "mnms_af12", "cmrx2023_af12", "cmrx2024_af12", "cmrx2025_af12"]
ARMS = ["gt", "vggt_final518_diff1000_ep300", "fetal_cmr_4d",
        # 2026-12-11 (docs/147 §11): every other arm of the paper af12 table, for the CineMA-acdc re-score
        "vggt_final518_base_ep300", "vggt_final518_hw0_ep300", "vggt_final518_nogather_ep300",
        "svrtk3d_debug_scatter", "niftymic_scatter", "nesvor_4gpu_scatter", "dangi_scatter_4gpu",
        "cinevol_masked", "cinevol_motion_masked"]


def main():
    out = f"{ROOT}/inputs_af12"
    os.makedirs(out, exist_ok=True)
    man = []
    for c in COHORTS:
        for sid in sorted(os.listdir(f"{VOL}/{c}/out")):
            sd = f"{VOL}/{c}/out/{sid}"
            if not os.path.exists(f"{sd}/cine_gt.nii.gz"):
                continue
            roi = np.asarray(nib.load(f"{sd}/mask_heart_pad10.nii.gz").dataobj) > 0
            for arm in ARMS:
                p = f"{sd}/cine_gt.nii.gz" if arm == "gt" else f"{sd}/{arm}/cine_breath.nii.gz"
                if not os.path.exists(p):
                    print(f"missing {p}")
                    continue
                ci = nib.load(p)
                a = np.asarray(ci.dataobj, np.float32)
                assert a.shape[:3] == roi.shape and a.shape[3] == 12, (p, a.shape)
                for t in range(12):
                    case = f"rec_{arm}__{c}__{sid}__t{t:02d}"
                    dst = f"{out}/{case}_0000.nii.gz"
                    if not os.path.exists(dst):
                        nib.save(nib.Nifti1Image(a[..., t] * roi, ci.affine), dst)
                    man.append({"case": case, "cond": f"rec_{arm}", "id": sid, "frame": f"t{t:02d}", "cohort": c})
        print(c, flush=True)
    pd.DataFrame(man).to_csv(f"{ROOT}/inputs_af12_manifest.csv", index=False)
    print(f"{len(man)} inputs -> {out}")


if __name__ == "__main__":
    main()
