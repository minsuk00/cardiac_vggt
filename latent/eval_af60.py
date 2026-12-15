#!/usr/bin/env python
"""E1 test: a trained latent decoder (latent/train.py) on the af60/hrv60 bundles, ORACLE frames.

Same targets, oracle frame table (top-4 by the docs/134 score; reference plane = the target frame),
masks and PSNR as tools/writer/oracle_probe.py, so every row is comparable per bundle with its
N1_phrest / NM_top4 / M_phrest / Mm_top4 arms. Writes <out>/<cohort>/<subject>.json (skips existing).

    python -m latent.eval_af60 --run temp/e1/<name> --out temp/e1/eval/<name> [--ckpt best.pt]
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer")]
import oracle_probe as P                                                          # noqa: E402
from latent.model import LatentDecoder                                           # noqa: E402
from latent.train import trunk_tokens                                            # noqa: E402

rv = P.rv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects-glob", default=os.path.join(ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    ck = torch.load(os.path.join(a.run, a.ckpt), map_location="cpu", weights_only=False)
    arm = ck["args"]["arm"]
    vggt, cfg = rv.load_model_from_run(os.path.join(ROOT, P.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    model = LatentDecoder(vggt.point_head, mode="copy" if arm == "copy" else "paint").to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    sdirs = sorted(d for d in glob.glob(a.subjects_glob) if os.path.exists(f"{d}/manifest.json"))[a.shard::a.nshard]
    for sd in sdirs:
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
        targets = list(range(0, F, a.step))
        o = P.oracle_tables(man, targets)
        rows = {"latent": [], "frame0": []}
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", ds), subj), breath, dev, dz_mm,
                                     man["scatter"])
            bundle = batch["phases"].clone()
            for i, t in enumerate(targets):
                if arm == "gtae":
                    batch["phases"] = torch.as_tensor(gt[t], dtype=bundle.dtype, device=dev)[None, None]
                    cand = np.zeros((D, 1), dtype=np.int64)
                else:
                    batch["phases"] = bundle
                    cand = np.asarray(o["topk"][i])
                toks, frames, z_plane = trunk_tokens(vggt, batch, cand, dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    V, _ = model(toks, z_plane, z_plane.repeat_interleave(cand.shape[1]), frames)
                rows["latent"].append(P.psnr(V.float().cpu().numpy(), gt[t], mask, content))
                rows["frame0"].append(P.psnr(frames[:, 0].cpu().numpy(), gt[t], mask, content))
        res = {"cohort": ds, "subject": subj, "arm": arm, "run": a.run, "ckpt": a.ckpt, "step": ck["step"],
               "targets": targets, "per_target": rows, "psnr": {k: float(np.mean(v)) for k, v in rows.items()}}
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump(res, open(op, "w"), indent=1)
        print(ds, subj, " ".join(f"{k}={v:.2f}" for k, v in res["psnr"].items()), flush=True)


if __name__ == "__main__":
    main()
