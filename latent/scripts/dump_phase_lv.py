"""docs/141 §5 step 1: per-phase LV volume curves of the probe subjects (nnU-Net Task114, label 1), the
contraction-state label. dump: every GT phase (canonical grid, heart ROI only, as eval_vote's ef_in) of the 60 train
subjects latent/scripts/probe_tokens.py fits on + the stratified 30 val -> <out>/in; then
`bash evaluation/src/engine/run_seg.sh <out>/in <out>/seg`; then curves: <out>/lv_curves.json {"train"|"val": {idx: [12 vols]}}.

    python -m latent.scripts.dump_phase_lv dump   --out temp/owned1/iter2/lv
    python -m latent.scripts.dump_phase_lv curves --out temp/owned1/iter2/lv
"""
import argparse
import json
import os
import uuid

import nibabel as nib
import numpy as np

T12, INPLANE_MM = 12, 1.4

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["dump", "curves"])
ap.add_argument("--out", default="temp/owned1/iter2/lv")
ap.add_argument("--n-train", type=int, default=60)
a = ap.parse_args()
ind, segd = os.path.join(a.out, "in"), os.path.join(a.out, "seg")


def subjects(cfg):
    from latent import train as L
    from latent.strat_val import stratified_indices
    tds, vds = L.make_ds(cfg, "train"), L.make_ds(cfg, "val")
    return {"train": (tds, [int(i) for i in np.random.default_rng(0).choice(len(tds.subjects), a.n_train, replace=False)]),
            "val": (vds, [int(i) for i in stratified_indices(vds, 6)])}


if a.cmd == "dump":
    import torch
    from latent import train as L
    from latent.train_iter import BASE_R, load_base
    _, _, cfg = load_base(BASE_R, torch.device("cuda:0"))
    os.makedirs(ind, exist_ok=True)
    recs = []
    for split, (ds, idx) in subjects(cfg).items():
        sub = L.Subjects(ds, len(ds.subjects), seeded=True)
        for i in idx:
            b = sub[i]
            ph = np.asarray(b["phases"], dtype=np.float32)                               # (T, D, H, W)
            heart = np.asarray(b["heart_roi_canonical"]) > 0
            dz = float(np.asarray(b["dz_mm"]).reshape(-1)[0])
            aff = np.diag([INPLANE_MM, INPLANE_MM, dz, 1.0])
            for t in range(T12):
                nib.save(nib.Nifti1Image((ph[t] * heart).transpose(2, 1, 0), aff), f"{ind}/{split}_{i:03d}_t{t:02d}_0000.nii.gz")
            recs.append({"split": split, "idx": i, "D": int(ph.shape[1])})
            print(split, i, ph.shape, flush=True)
    json.dump({"meta": {"method": "dump_phase_lv", "dump_id": uuid.uuid4().hex}, "subjects": recs},
              open(f"{ind}/ef_manifest.json", "w"), indent=1)
else:
    man = json.load(open(f"{ind}/ef_manifest.json"))
    out = {"train": {}, "val": {}}
    for r in man["subjects"]:
        out[r["split"]][r["idx"]] = [float((np.asarray(nib.load(f"{segd}/{r['split']}_{r['idx']:03d}_t{t:02d}.nii.gz").dataobj) == 1).sum())
                                     for t in range(T12)]
    json.dump(out, open(os.path.join(a.out, "lv_curves.json"), "w"), indent=1)
    flat = [v for s in out.values() for v in s.values()]
    print(f"{len(flat)} curves; EF-like (max-min)/max: median {np.median([(max(v) - min(v)) / max(max(v), 1) for v in flat]):.2f}; "
          f"zero-max curves {sum(max(v) == 0 for v in flat)}")
