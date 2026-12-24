#!/usr/bin/env python
"""docs/139 Step 1 sanity: is a CardioStitch checkpoint still sane when run at another input resolution?
latent/cs_val224 for any --ckpt / --img: heart PSNR of the full CardioStitch forward (global attention, its own
DPT head and splat_res) on the same val episodes (518 paper run's data cfg, seed 777+i, frames[:, 0] + the
reference plane's f_ref). The model input is built at --img from the native slices (scanner_coords resampled
to --img, exact for the linear field), as cs_val224. R336 starts from the 518 paper ckpt run at 336: this
measures what that init loses vs 518 before any training (the vote's init itself is an equal-weight stack and
says nothing about the trunk).

    python -m latent.cs_val_res --img 336 --out temp/owned1/r3/csval_518at336
"""
import argparse
import json
import os

import numpy as np
import torch

from inference.load_run import read_run_config
from latent import train as L
from latent.ef_eval import cs_batch
from vggt.utils.splat import resize_field


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--ckpt", default=L.VGGT_CKPT); ap.add_argument("--img", type=int, required=True)
    ap.add_argument("--n-frames", type=int, default=60)
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/csval.json"):
        raise SystemExit(f"{a.out}/csval.json exists; use a fresh --out")
    assert a.img % 14 == 0, a.img
    dev = torch.device("cuda:0")
    vggt, cfg_m = L.load_model_from_run(os.path.join(L.ROOT, a.ckpt), device=dev)
    vggt.eval().requires_grad_(False)
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))            # data: the 518 paper run's
    splat_cfg = {"loss": {"volume": {"splat_res": cfg_m["loss"]["volume"].get("splat_res")}}}
    print("ckpt img", cfg_m["img_size"], "run at", a.img, "splat_res", splat_cfg["loss"]["volume"]["splat_res"], flush=True)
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
        batch["scanner_coords"] = resize_field(batch["scanner_coords"].float(), a.img, a.img)
        V = cs_batch(vggt, splat_cfg, batch, fr, dev)
        assert batch["images"].shape[-1] == a.img, batch["images"].shape
        f0 = ep["bundle"][torch.as_tensor(fr, device=dev), torch.arange(D, device=dev)].float()
        rows.append({"psnr_cs": L.heart_psnr(V, ep["gt"], ep["heart"]),
                     "psnr_frame0": L.heart_psnr(f0, ep["gt"], ep["heart"])})
        print(i, b["seq_name"], {k: round(v, 2) for k, v in rows[-1].items()}, flush=True)
    r = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    r.update(n=len(rows), ckpt=a.ckpt, img=a.img, ckpt_img=int(cfg_m["img_size"]))
    os.makedirs(a.out, exist_ok=True)
    json.dump({"mean": r, "rows": rows}, open(f"{a.out}/csval.json", "w"), indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
