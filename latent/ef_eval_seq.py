#!/usr/bin/env python
"""latent/ef_eval.py dump for the physiological regime (latent/train_trunk_seq, 224 trunk).

Per val subject the acquisition is fixed: every plane's N CONSECUTIVE frames (window start drawn
once, where ef_eval drew its random sets). For target j = 0..11, f_ref = the reference plane's frame
closest to phase j (ef_eval.targets, unchanged); the reference plane shows its N-frame window
containing f_ref (centred on it, clipped to the stream), and only f_ref is anchored. Other planes
keep the same windows for all 12 targets. Arms: trunk<N>, frame (each window's first frame,
reference = f_ref), oracle1, gt. Score with `python -m latent.ef_eval score` as before.

    python -m latent.ef_eval_seq --ckpt <best.pt> --ns 6,12 --out <dir>/in
"""
import argparse
import json
import os
import uuid

import nibabel as nib
import numpy as np
import torch

import latent.train_trunk_seq  # noqa: F401  (224 trunk + anchor on tslot only)
from latent import train as L
import latent.train_trunk as TT
from latent import ef_eval as E


def windows(D, n_frames, n, rng):
    """(D, n) consecutive frames per plane, random start (replaces latent.train.rand_cand in E.targets)."""
    return rng.integers(0, n_frames - n + 1, size=D)[:, None] + np.arange(n)[None]


def ref_window(f_ref, n, n_frames):
    s = int(np.clip(f_ref - n // 2, 0, n_frames - n))
    return s + np.arange(n), f_ref - s


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--ns", default="6,12")
    ap.add_argument("--out", required=True); ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--n-frames", type=int, default=60)
    a = ap.parse_args()
    if os.path.isdir(a.out) and any(f.endswith(".nii.gz") for f in os.listdir(a.out)):
        raise SystemExit(f"{a.out} already holds .nii.gz files; use a fresh --out")
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    L.rand_cand = windows
    trunk, head, cfg = TT.build(dev, head_ckpt="", window=3)
    TT.load_trainable(trunk, head, torch.load(a.ckpt, map_location=dev)["model"])
    trunk.eval(); head.eval()
    resp = dict(cfg["data"]["augmentation"]["respiratory"])
    ns = [int(x) for x in a.ns.split(",")]
    items = [L.Subjects(L.make_ds(cfg, "val"), a.n_val, seeded=True)[i] for i in range(a.n_val)]
    manifest, prows = [], []
    for i, b in enumerate(items):
        ep, tg = E.targets(b, resp, np.random.default_rng(777 + i), dev, a.n_frames, ns)
        if not ep["heart"].any():
            continue
        D, ref = ep["heart"].shape[0], ep["ref"]
        roi = ep["heart"].float()
        aff = np.diag([-1.4, -1.4, ep["dz"], 1.0])
        ar = torch.arange(D, device=dev)
        pr = {"subject": b["seq_name"], "sidx": i, "pos": [x["pos"] for x in tg]}
        for jj, x in enumerate(tg):
            vols = {"gt": x["gt"],
                    "oracle1": ep["bundle"][torch.as_tensor(x["oracle1"], device=dev), ar].float()}
            fr = ep["sets"][ns[0]][:, 0].copy(); fr[ref] = x["f_ref"]
            vols["frame"] = ep["bundle"][torch.as_tensor(fr, device=dev), ar].float()
            for n in ns:
                cand = ep["sets"][n].copy()
                cand[ref], ts = ref_window(x["f_ref"], n, a.n_frames)
                assert (np.diff(cand, axis=1) == 1).all() and cand[ref, ts] == x["f_ref"]
                e = {"bundle": ep["bundle"], "cand": cand, "ref": ref, "tslot": ts, "gt": x["gt"], "heart": ep["heart"]}
                vols[f"trunk{n}"] = TT.forward(trunk, head, b, e, "rand", dev)[0]
            for arm, v in vols.items():
                pr.setdefault(arm, []).append(L.heart_psnr(v, x["gt"], ep["heart"]))
                arr = (v.clamp(min=0) * roi).cpu().numpy().astype(np.float32).transpose(2, 1, 0)
                nib.save(nib.Nifti1Image(arr, aff), f"{a.out}/{E.COHORT}__s{i:03d}__{arm}__t{jj:02d}_0000.nii.gz")
        manifest.append({"cohort": E.COHORT, "subject": b["seq_name"], "sidx": i, "T": L.T12,
                         "arms": sorted(vols), "gt_cached": False})
        prows.append(pr)
        print(f"{i} {b['seq_name']} D={D} " + " ".join(f"{k}={np.mean(v):.2f}" for k, v in pr.items()
                                                       if k not in ("subject", "sidx", "pos")), flush=True)
    meta = {"method": "latent_seq_ef", "dump_id": uuid.uuid4().hex, "ckpt": a.ckpt, "ns": ns, "roi": "heart_roi_canonical"}
    json.dump({"meta": meta, "subjects": manifest}, open(f"{a.out}/ef_manifest.json", "w"), indent=1)
    json.dump(prows, open(f"{a.out}/psnr.json", "w"), indent=1)


if __name__ == "__main__":
    main()
