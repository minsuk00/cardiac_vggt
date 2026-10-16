#!/usr/bin/env python
"""Final test: af60 + hrv60 bundles (scratch/interp/eval60, test split), NON-oracle (rand) input.

Per bundle (frozen breathing/rhythm, as tools/writer/oracle_probe.py): 12 targets = every 5th
reference frame t; the reference plane shows frame t (in every slot), every other plane a FIXED
random draw (seed = the bundle's manifest seed) -- N=8 frames/plane, or ALL F frames/plane.
Arms: latent trunk <ckpt> at N=8 / all ('trunk8', 'trunkall'), E1 rand ('e18', 'e1all'), CardioStitch
on 1 random frame/plane ('cs', = the first frame of the N=8 draw), that frame itself ('frame').
Heart PSNR exactly as oracle_probe.psnr (mask = heart_pad10 & content, prediction x content).
EF/VTC: every volume x mask_heart_pad10 -> nnU-Net inputs in ef_dice layout (<cohort>__s<sidx>__<arm>__t<ii>)
plus the GT at the same 12 targets (as tools/writer/ef_dump.py); --finalize writes ef_manifest.json.

    python -m latent.eval_af60_rand --trunk <last.pt> --e1 <last.pt> --cs --out <dir> [--shard k --nshard n]
    python -m latent.eval_af60_rand --finalize --out <dir>
    bash evaluation/src/engine/run_seg.sh <dir>/ef_in <dir>/ef_seg ; python -m latent.ef_eval score --inp <dir>/ef_in ...
"""
import argparse
import glob
import json
import os
import sys
import tempfile
import uuid

import nibabel as nib
import numpy as np
import torch

from latent import train as L
from latent import train_trunk as TT
from latent.ef_eval import cs_batch

sys.path[:0] = [os.path.join(L.ROOT, "tools", "writer")]
import oracle_probe as P                                                          # noqa: E402

rv = P.rv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trunk", default="", help="latent-trunk ckpt (train_trunk last.pt)")
    ap.add_argument("--e1", default="", help="E1 Latent64 rand ckpt")
    ap.add_argument("--cs", action="store_true")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--subjects-glob", default=os.path.join(L.ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    sdirs = sorted(d for d in glob.glob(a.subjects_glob) if os.path.exists(f"{d}/manifest.json"))
    efd = os.path.join(a.out, "ef_in")
    if a.finalize:
        return finalize(a, sdirs, efd)
    os.makedirs(efd, exist_ok=True)
    dev = torch.device("cuda:0")
    vggt, cfg = rv.load_model_from_run(os.path.join(L.ROOT, L.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    if a.trunk:
        win = json.load(open(os.path.join(os.path.dirname(a.trunk), "args.json")))["window"]
        trunk, head, _ = TT.build(dev, head_ckpt="", window=win)
        TT.load_trainable(trunk, head, torch.load(a.trunk, map_location=dev)["model"])
        trunk.eval(); head.eval()
    if a.e1:
        e1 = L.Latent64(log_n=True).to(dev)
        e1.load_state_dict(torch.load(a.e1, map_location=dev)["model"])
        e1.eval()
    for sidx, sd in enumerate(sdirs):
        if sidx % a.nshard != a.shard:
            continue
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
        roi_img = nib.load(f"{sd}/mask_heart_pad10.nii.gz")
        roi = np.asarray(roi_img.dataobj) > 0.5                                     # (X, Y, Z)
        targets = list(range(0, F, a.step))
        ref = int(man["scatter"]["ref_plane"])
        rng = np.random.default_rng(int(man["seed"]))
        draw = np.stack([rng.choice(F, a.n, replace=False) for _ in range(D)])     # (D, n) fixed acquisition
        allf = np.tile(np.arange(F), (D, 1))
        rows = {}
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", ds), subj), breath, dev, dz_mm, man["scatter"])
            for ii, t in enumerate(targets):
                vols = {}
                c8, ca = draw.copy(), allf.copy()
                c8[ref] = t; ca[ref] = t
                ar = torch.arange(D, device=dev)
                vols["frame"] = batch["phases"][0][torch.as_tensor(c8[:, 0], device=dev), ar].float()
                if a.cs:
                    vols["cs"] = cs_batch(vggt, cfg, batch, c8[:, 0], dev)
                for name, cand in (("8", c8), ("all", ca)):
                    if a.trunk:
                        vols[f"trunk{name}"] = TT.run_model(trunk, head, *TT.inputs_from_batch(batch, cand, dev))[0]
                    if a.e1:
                        kv, frames, z_plane = L.trunk_tokens(vggt, batch, cand, dev, proj=lambda tk, z, f: e1.tokens(
                            tk, z, f[:, None]).view(z.shape[0], -1, e1.dim))
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            vols[f"e1{name}"] = e1(None, z_plane, z_plane.repeat_interleave(cand.shape[1]), frames, kv=kv)[0].float()
                g = nib.load(f"{sd}/gt/gt_t{t:02d}.nii.gz")
                gv = np.asarray(g.dataobj, dtype=np.float32)
                nib.save(nib.Nifti1Image(gv * roi, g.affine), f"{efd}/{ds}__s{sidx:03d}__gt__t{ii:02d}_0000.nii.gz")
                for arm, v in vols.items():
                    v = v.cpu().numpy()
                    rows.setdefault(arm, []).append(P.psnr(v, gt[t], mask, content))
                    arr = (np.clip(v, 0, None) * content).astype(np.float32).transpose(2, 1, 0) * roi
                    nib.save(nib.Nifti1Image(arr, g.affine), f"{efd}/{ds}__s{sidx:03d}__{arm}__t{ii:02d}_0000.nii.gz")
        res = {"cohort": ds, "subject": subj, "sidx": sidx, "targets": targets, "n": a.n, "trunk": a.trunk, "e1": a.e1,
               "per_target": rows, "psnr": {k: float(np.mean(v)) for k, v in rows.items()}}
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump(res, open(op, "w"), indent=1)
        print(ds, subj, " ".join(f"{k}={v:.2f}" for k, v in res["psnr"].items()), flush=True)


def finalize(a, sdirs, efd):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "*", "*.json")))]
    assert len(recs) == len(sdirs), f"{len(recs)} bundle jsons for {len(sdirs)} bundles"
    manifest = [{"cohort": r["cohort"], "subject": r["subject"], "sidx": r["sidx"], "T": len(r["targets"]),
                 "targets": r["targets"], "arms": sorted(r["psnr"]), "gt_cached": False} for r in recs]
    meta = {"method": "latent_af60_rand", "dump_id": uuid.uuid4().hex, "roi": "mask_heart_pad10"}
    json.dump({"meta": meta, "subjects": manifest}, open(f"{efd}/ef_manifest.json", "w"), indent=1)
    out = {}
    for rh in ("af60", "hrv60"):
        rs = [r for r in recs if r["cohort"].endswith(rh)]
        out[rh] = {k: float(np.mean([r["psnr"][k] for r in rs])) for k in rs[0]["psnr"]}
        out[rh]["n_bundles"] = len(rs)
    json.dump(out, open(os.path.join(a.out, "psnr_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
