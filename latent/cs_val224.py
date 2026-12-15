#!/usr/bin/env python
"""ef_eval csval for the 224 CardioStitch-recipe model (train_trunk_g.CKPT_224): heart PSNR on the
same 30 val episodes (518 paper run's data cfg, seed 777+i, frames[:, 0] + the reference plane's
f_ref). The batch's scanner_coords are resampled to 224 (resize_field is exact for the linear
scanner-coords field), so gpu_augment_batch builds the model input at 224 from the native slices,
as that model's training did; it splats at its own splat_res.

    python -m latent.cs_val224 --out temp/owned1/e2/cs224_val
"""
import argparse
import json
import os

import numpy as np
import torch

from inference.load_run import read_run_config
from latent import train as L
from latent.ef_eval import cs_batch
from latent.train_trunk_g import CKPT_224, IMG
from vggt.utils.splat import resize_field


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--n-frames", type=int, default=60)
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/csval.json"):
        raise SystemExit(f"{a.out}/csval.json exists; use a fresh --out")
    dev = torch.device("cuda:0")
    vggt, cfg_m = L.load_model_from_run(os.path.join(L.ROOT, CKPT_224), device=dev)
    assert int(cfg_m["img_size"]) == IMG, cfg_m["img_size"]
    vggt.eval().requires_grad_(False)
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))            # data: the 518 paper run's
    splat_cfg = {"loss": {"volume": {"splat_res": cfg_m["loss"]["volume"].get("splat_res")}}}
    print("splat_res", splat_cfg["loss"]["volume"]["splat_res"], flush=True)
    resp = dict(cfg["data"]["augmentation"]["respiratory"])
    items = [L.Subjects(L.make_ds(cfg, "val"), a.n_val, seeded=True)[i] for i in range(a.n_val)]
    rows = []
    for i, b in enumerate(items):
        ep = L.oracle_episode(b, resp, np.random.default_rng(777 + i), dev, a.n_frames, 8, rand=True)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        D = ep["gt"].shape[0]
        fr = ep["cand"][:, 0]
        batch = L.collate(b, dev)
        batch["phases"] = ep["bundle"][None]
        batch["scanner_coords"] = resize_field(batch["scanner_coords"].float(), IMG, IMG)
        V = cs_batch(vggt, splat_cfg, batch, fr, dev)
        assert batch["images"].shape[-1] == IMG, batch["images"].shape
        f0 = ep["bundle"][torch.as_tensor(fr, device=dev), torch.arange(D, device=dev)].float()
        rows.append({"psnr_cs": L.heart_psnr(V, ep["gt"], ep["heart"]),
                     "psnr_frame0": L.heart_psnr(f0, ep["gt"], ep["heart"])})
        print(i, b["seq_name"], {k: round(v, 2) for k, v in rows[-1].items()}, flush=True)
    r = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    r["n"] = len(rows)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"mean": r, "rows": rows}, open(f"{a.out}/csval.json", "w"), indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
