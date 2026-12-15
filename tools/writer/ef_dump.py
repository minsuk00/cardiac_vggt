#!/usr/bin/env python
"""EF / volume-time-curve step 1 for the writer evaluation (docs/134 §9b): write nnU-Net Task114
inputs from the volumes eval_writer2.py saved (scratch/writer/eval_vols/<tag>/), plus the GT at the
same 12 targets, in the exact layout evaluation/src/score/ef_dice.py's `dump` produces
(`<cohort>__s<sidx>__<arm>__t<ii>_0000.nii.gz` + ef_manifest.json with meta.dump_id), so the
untouched evaluation/src/engine/run_seg.sh segments them and ef_dice.py's curve/EF/Dice helpers
score them. Every volume is multiplied by the +10 mm padded heart ROI, as ef_dice does for every
method (fairness: nnU-Net sees the same crop for GT and all arms). ii indexes the 12 targets
(every 5th reference frame), NOT a cardiac phase; the GT at target ii is the gated volume at that
target's true phase, so curves are comparable target-by-target.

    python tools/writer/ef_dump.py --eval-dir temp/writer/eval2_final_main --vols scratch/writer/eval_vols/eval2_final_main \
        --patch-vols scratch/writer/eval_vols/eval2_final_patch --out scratch/writer/ef_final/in --nshard 4
Writes <out>/shard<k>/ (one manifest + dump_id per shard; subjects split round-robin by sorted order).
"""
import argparse
import glob
import json
import os
import uuid

import nibabel as nib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARMS = ["sel_anchor", "sel_writer", "sel_control", "sel_pass4", "sel_2pass", "orc_anchor", "sel_untrained"]
PATCH_ARM = "patch_writer"          # the per-patch run's sel_writer volumes, from --patch-vols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="eval_writer2 output dir (per-bundle JSONs)")
    ap.add_argument("--vols", required=True, help="its scratch/writer/eval_vols/<tag>")
    ap.add_argument("--patch-vols", default=None, help="eval_vols dir of the per-patch run (its sel_writer)")
    ap.add_argument("--bundles", default=os.path.join(ROOT, "scratch", "interp", "eval60"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--only", default=None, help="comma list of '<cohort>/<subject>' to dump (timing test)")
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    files = sorted(glob.glob(f"{a.eval_dir}/*/*.json"))
    recs = [json.load(open(p)) for p in files]
    if a.only:
        keep = set(a.only.split(","))
        recs = [r for r in recs if f"{r['cohort']}/{r['subject']}" in keep]
    shards = [[] for _ in range(a.nshard)]
    for i, r in enumerate(recs):
        shards[i % a.nshard].append(r)
    for k, rs in enumerate(shards):
        od = os.path.join(a.out, f"shard{k}")
        if os.path.isdir(od) and any(f.endswith(".nii.gz") for f in os.listdir(od)):
            raise SystemExit(f"{od} already holds .nii.gz files — use a fresh --out")
        os.makedirs(od, exist_ok=True)
        manifest = []
        for sidx, r in enumerate(rs):
            coh, subj, targets = r["cohort"], r["subject"], r["targets"]
            bd = os.path.join(a.bundles, coh, "out", subj)
            roi_img = nib.load(f"{bd}/mask_heart_pad10.nii.gz")
            roi = np.asarray(roi_img.dataobj) > 0.5                              # (X, Y, Z)
            aff = nib.load(f"{bd}/gt/gt_t00.nii.gz").affine
            written = {}
            for ii, t in enumerate(targets):
                g = nib.load(f"{bd}/gt/gt_t{t:02d}.nii.gz")
                gv = np.asarray(g.dataobj, dtype=np.float32)
                assert gv.shape == roi.shape, (gv.shape, roi.shape)
                nib.save(nib.Nifti1Image(gv * roi, g.affine), f"{od}/{coh}__s{sidx:03d}__gt__t{ii:02d}_0000.nii.gz")
                for arm in arms + ([PATCH_ARM] if a.patch_vols else []):
                    src = a.patch_vols if arm == PATCH_ARM else a.vols
                    name = "sel_writer" if arm == PATCH_ARM else arm
                    p = f"{src}/{coh}/{subj}/{name}_t{t:02d}.npy"
                    v = np.load(p).astype(np.float32).transpose(2, 1, 0)         # (D,H,W) -> (X,Y,Z)
                    assert v.shape == roi.shape, (p, v.shape, roi.shape)
                    nib.save(nib.Nifti1Image(v * roi, aff), f"{od}/{coh}__s{sidx:03d}__{arm}__t{ii:02d}_0000.nii.gz")
                    written[arm] = written.get(arm, 0) + 1
            manifest.append({"cohort": coh, "subject": subj, "sidx": sidx, "T": len(targets), "targets": targets,
                             "arms": sorted(written), "gt_cached": False})
        meta = {"method": "writer_eval2", "split": "test", "dump_id": uuid.uuid4().hex,
                "eval_dir": a.eval_dir, "vols": a.vols, "patch_vols": a.patch_vols, "roi": "mask_heart_pad10"}
        json.dump({"meta": meta, "subjects": manifest}, open(f"{od}/ef_manifest.json", "w"), indent=1)
        n = len(glob.glob(f"{od}/*_0000.nii.gz"))
        print(f"shard{k}: {len(rs)} bundles, {n} volumes -> {od}", flush=True)


if __name__ == "__main__":
    main()
