#!/usr/bin/env python
"""Final test of the physiological 224 trunk (latent/train_trunk_seq) on the af60 + hrv60 bundles
(scratch/interp/eval60, test split): latent/eval_af60_rand.py with CONSECUTIVE windows.

Per bundle: 12 targets = every 5th reference frame t (as oracle_probe). Every non-reference plane
shows a FIXED N-frame consecutive window (random start, seed = the bundle's manifest seed); the
reference plane shows its N-frame window centred on t (clipped to the stream) with only frame t
anchored. N=8, and N=all (every plane all F frames, anchor on t). Arms: trunk8, trunkall, frame
(each window's first frame; reference plane = t). Heart PSNR = oracle_probe.psnr. EF/VTC inputs and
--finalize exactly as eval_af60_rand.

    python -m latent.eval_af60_seq --trunk <best.pt> --out <dir>
    python -m latent.eval_af60_seq --finalize --out <dir>
"""
import argparse
import glob
import json
import os
import tempfile

import nibabel as nib
import numpy as np
import torch

import latent.train_trunk_seq  # noqa: F401  (224 trunk patches)
from latent import train as L
import latent.train_trunk as TT
from latent.ef_eval_seq import ref_window
from latent.eval_af60_rand import P, finalize, rv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trunk", default="")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--subjects-glob", default=os.path.join(L.ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--skip-all", action="store_true", help="only the N=--n arm (+ frame), no all-frames arm")
    a = ap.parse_args()
    sdirs = sorted(d for d in glob.glob(a.subjects_glob) if os.path.exists(f"{d}/manifest.json"))
    efd = os.path.join(a.out, "ef_in")
    if a.finalize:
        return finalize(a, sdirs, efd)
    os.makedirs(efd, exist_ok=True)
    dev = torch.device("cuda:0")
    win = json.load(open(os.path.join(os.path.dirname(a.trunk), "args.json")))["window"]
    trunk, head, cfg = TT.build(dev, head_ckpt="", window=win)
    TT.load_trainable(trunk, head, torch.load(a.trunk, map_location=dev)["model"])
    trunk.eval(); head.eval()
    for sidx, sd in enumerate(sdirs):
        ds, subj = sd.split("/")[-3], sd.split("/")[-1]
        op = os.path.join(a.out, ds, f"{subj}.json")
        if os.path.exists(op):
            continue
        man = json.load(open(f"{sd}/manifest.json"))
        F, D, dz_mm = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
        breath = rv.load_bundle(sd, F, "breath"); gt = rv.load_bundle(sd, F, "gt")
        aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
        content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        mask = heart & content
        roi = np.asarray(nib.load(f"{sd}/mask_heart_pad10.nii.gz").dataobj) > 0.5      # (X, Y, Z)
        targets = list(range(0, F, a.step))
        ref = int(man["scatter"]["ref_plane"])
        rng = np.random.default_rng(int(man["seed"]))
        win8 = rng.integers(0, F - a.n + 1, size=D)[:, None] + np.arange(a.n)[None]   # (D, n) fixed acquisition
        allf = np.tile(np.arange(F), (D, 1))
        rows = {}
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", ds), subj), breath, dev, dz_mm, man["scatter"])
            zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
            assert zs[0] == ref, (zs[0], ref)                                         # slot 0 = reference plane
            ar = torch.arange(D, device=dev)
            for ii, t in enumerate(targets):
                c8 = win8.copy()
                c8[ref], ts8 = ref_window(t, a.n, F)
                vols = {}
                fr = c8[:, 0].copy(); fr[ref] = t
                vols["frame"] = batch["phases"][0][torch.as_tensor(fr, device=dev), ar].float()
                for name, cand, ts in ((str(a.n), c8, ts8),) + (() if a.skip_all else (("all", allf, t),)):
                    assert (np.diff(cand, axis=1) == 1).all() and cand[ref, ts] == t
                    images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
                    is_ref = torch.zeros(D * cand.shape[1], dtype=torch.bool, device=dev)
                    is_ref[ref * cand.shape[1] + ts] = True                             # anchor frame t only
                    vols[f"trunk{name}"] = TT.run_model(trunk, head, images, z_idx, is_ref, z_plane, frames)[0]
                g = nib.load(f"{sd}/gt/gt_t{t:02d}.nii.gz")
                gv = np.asarray(g.dataobj, dtype=np.float32)
                nib.save(nib.Nifti1Image(gv * roi, g.affine), f"{efd}/{ds}__s{sidx:03d}__gt__t{ii:02d}_0000.nii.gz")
                for arm, v in vols.items():
                    v = v.cpu().numpy()
                    rows.setdefault(arm, []).append(P.psnr(v, gt[t], mask, content))
                    arr = (np.clip(v, 0, None) * content).astype(np.float32).transpose(2, 1, 0) * roi
                    nib.save(nib.Nifti1Image(arr, g.affine), f"{efd}/{ds}__s{sidx:03d}__{arm}__t{ii:02d}_0000.nii.gz")
        res = {"cohort": ds, "subject": subj, "sidx": sidx, "targets": targets, "n": a.n, "trunk": a.trunk,
               "per_target": rows, "psnr": {k: float(np.mean(v)) for k, v in rows.items()}}
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump(res, open(op, "w"), indent=1)
        print(ds, subj, " ".join(f"{k}={v:.2f}" for k, v in res["psnr"].items()), flush=True)


if __name__ == "__main__":
    main()
