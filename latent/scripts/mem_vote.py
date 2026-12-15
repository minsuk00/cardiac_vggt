"""Goal Step 1: s/step + peak memory of a training step of latent/splat_v0 (trunk + shared DPT head + vote
splat, bf16, AdamW step included) at D=20 for K = 12 and growing K until OOM (arm L's max K). Synthetic
inputs of the real shapes; real CardioStitch init (train_splat.build: 224 ckpt at 224, the 518 paper ckpt
otherwise). docs/139: --img / --splat-res for the resolution arms.

    python latent/scripts/mem_vote.py [--img 518 --splat-res 518] [K ...]
"""
import argparse
import json
import time

import torch

from latent.splat_v0 import GRID, run_vote
from latent.train_splat import build, param_groups

ap = argparse.ArgumentParser()
ap.add_argument("ks", nargs="*", type=int)
ap.add_argument("--img", type=int, default=224); ap.add_argument("--splat-res", type=int, default=0)
ap.add_argument("--D", type=int, default=20)
ap.add_argument("--eval-k", type=int, default=0, help="then a no-grad vote at this K with the grads + AdamW state of the last step still resident (in-training val)")
ap.add_argument("--eval-D", type=int, default=0)
ap.add_argument("--keep-grads", action="store_true", help="keep the last step's grads during --eval-k (train_splat as is)")
a = ap.parse_args()
dev = torch.device("cuda:0")
trunk, head, _ = build(dev, img=a.img, splat_res=a.splat_res)
with torch.no_grad():                                   # trained-like state: Delta, c and read gates non-zero
    head.dpt.scratch.output_conv2[2].weight.normal_(0, 1e-3)
    trunk.gate.fill_(0.05)
opt = torch.optim.AdamW(param_groups(trunk, head, 2e-4, 1e-5, 1e-5), weight_decay=0.05)
trunk.train(); head.train()
D = a.D
Ks = a.ks or ([] if a.eval_k else [12, 16, 20, 24, 30, 36, 48, 60])           # no ks + --eval-k = eval-only
for K in Ks:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    images = torch.rand(D * K, 3, a.img, a.img, device=dev)
    frames = torch.rand(D, K, GRID, GRID, device=dev)
    z_plane = ((torch.arange(D) - (D - 1) / 2) * 8.0 / 90.0).to(dev)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev); is_ref[(D // 2) * K] = True
    gt = torch.rand(D, GRID, GRID, device=dev)
    ts = []
    try:
        for r in range(3):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            V = run_vote(trunk, head, images, z_plane.repeat_interleave(K), is_ref, z_plane, frames)
            loss = (V - gt).abs().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        print(json.dumps({"img": a.img, "splat_res": a.splat_res or GRID, "D": D, "K": K, "frames": D * K,
                          "s_per_step": min(ts[1:]), "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
    except torch.OutOfMemoryError:
        print(json.dumps({"img": a.img, "splat_res": a.splat_res or GRID, "D": D, "K": K, "oom": True}), flush=True)
        break
    finally:
        if not a.keep_grads:
            opt.zero_grad(set_to_none=True)
        del images, frames
if a.eval_k:
    D, K = a.eval_D or D, a.eval_k
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    trunk.eval(); head.eval()
    z_plane = ((torch.arange(D) - (D - 1) / 2) * 8.0 / 90.0).to(dev)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev); is_ref[(D // 2) * K] = True
    t0 = time.perf_counter()
    with torch.no_grad():
        V = run_vote(trunk, head, torch.rand(D * K, 3, a.img, a.img, device=dev), z_plane.repeat_interleave(K),
                     is_ref, z_plane, torch.rand(D, K, GRID, GRID, device=dev))
    torch.cuda.synchronize()
    print(json.dumps({"img": a.img, "splat_res": a.splat_res or GRID, "eval_D": D, "eval_K": K,
                      "grads_resident": any(p.grad is not None for g in opt.param_groups for p in g["params"]),
                      "adam_state": len(opt.state) > 0,
                      "s": time.perf_counter() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
