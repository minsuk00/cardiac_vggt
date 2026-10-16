#!/usr/bin/env python
"""latent/train_trunk.py at a lower input resolution (default 224): trunk = latent/trunk_g.LatentTrunkG
initialised from a CardioStitch checkpoint trained at that resolution; head = E1 Latent64 as before.
Data, episodes, val set, loss, optimizer, checkpoints and CLI are train_trunk's: the data config is
still the 518 paper run's (same curated-v2 split and val episodes); only the model input is
re-sampled from the native slices at --img (gpu_aug._resize_to_model_res, as that resolution's
training did). The splat / GT grid is unchanged (256), so PSNR is comparable.

    python -m latent.train_trunk_g --arm rand --out temp/owned1/e2/<name> [--steps 10000]
"""
import os
import sys

import torch

from inference.load_run import read_run_config
from latent import train as L
import latent.train_trunk as TT
from latent.model64 import Latent64
from latent.trunk_g import LatentTrunkG, head_kv
from training.data.gpu_aug import _resize_to_model_res

CKPT_224 = "scratch/logs/210823345_burst1noreg224dmax15_curatedv2/ckpts/checkpoint_last.pt"
IMG = 224


def build(dev, head_ckpt=TT.E1_HEAD, window=3):
    vggt, cfg_m = L.load_model_from_run(os.path.join(L.ROOT, CKPT_224), device=dev)
    assert int(cfg_m["img_size"]) == IMG, cfg_m["img_size"]
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))            # data: the 518 paper run's
    trunk = LatentTrunkG(vggt.aggregator, gs=IMG // 14, window=window).to(dev)
    head = Latent64(log_n=True).to(dev)
    if head_ckpt:
        head.load_state_dict(torch.load(head_ckpt, map_location=dev)["model"])
    trunk.agg.patch_embed.requires_grad_(False)
    return trunk, head, cfg


def inputs_from_batch(batch, cand, dev):
    """train_trunk.inputs_from_batch with the model input re-sampled from the native slices at IMG."""
    zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
    D, K = cand.shape
    order = [zs.index(z) for z in range(D)]
    ph = batch["phases"][0]
    frames = ph[torch.as_tensor(cand, device=dev), torch.arange(D, device=dev)[:, None]].float()
    sc = L.resize_field(batch["scanner_coords"].float(), 256, 256)[0]
    z_plane = sc[order, 0, 0, 2]
    imgs = []
    for k in range(K):
        for i, z in enumerate(zs):
            batch["timesteps"][0, i] = int(cand[z, k])
        with torch.no_grad():
            L.rv._extract(batch, dev)
        imgs.append(_resize_to_model_res(batch["images_splat"], IMG)[0, order])   # (D, 3, IMG, IMG)
    images = torch.stack(imgs, 1).flatten(0, 1)
    z_idx = batch["z_indices"][0].reshape(-1)[order].repeat_interleave(K)
    is_ref = torch.zeros(D, K, dtype=torch.bool, device=dev)
    is_ref[zs[0]] = True
    return images, z_idx, is_ref.flatten(), z_plane, frames


TT.build = build
TT.inputs_from_batch = inputs_from_batch
TT.head_kv = lambda head, acc, z_frame, frames: head_kv(head, acc, z_frame, frames, IMG // 14)

if __name__ == "__main__":
    sys.exit(TT.main())
