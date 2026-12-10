"""docs/141 §6 step 2: s/step + peak memory of one in-trunk training step (R's lower trunk + pass 0 under no_grad, then
--n-iter detached passes through the trainable blocks 12-23 + head) at D x K (default the worst case D=21, K=60),
real frozen R, synthetic inputs of the real shapes; then no-grad inference (R + --eval-iters passes) at each --eval-k.

    python -m latent.scripts.mem_trunk [--D 21] [--K 60 36] [--n-iter 3] [--eval-k 60]
"""
import argparse
import json
import time

import torch

import latent.trunk_corrector as TC
from latent.splat_v0 import GRID, vote
from latent.train_iter import BASE_R, load_base

ap = argparse.ArgumentParser()
ap.add_argument("--D", type=int, default=21)
ap.add_argument("--K", nargs="*", type=int, default=[60, 36])
ap.add_argument("--n-iter", type=int, default=3)
ap.add_argument("--eval-k", nargs="*", type=int, default=[60])
ap.add_argument("--eval-iters", type=int, default=5)
ap.add_argument("--kind", choices=TC.KINDS, default="loop", help="inter / conf: one pass, loss on every readout")
ap.add_argument("--mode", default="iter", help="feedback mode (xref / the ft control: ft, one pass)")
a = ap.parse_args()
one_pass = a.kind in ("inter", "conf")
if a.mode == "ft":
    a.n_iter = a.eval_iters = 1
dev = torch.device("cuda:0")
trunk, head, _ = load_base(BASE_R, dev)
head.requires_grad_(False); head.eval()
corr = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=a.kind).to(dev)


def synth(D, K):
    g = torch.Generator().manual_seed(0)
    images = torch.rand(D * K, 3, 224, 224, generator=g).to(dev)
    frames = torch.rand(D * K, GRID, GRID, generator=g).to(dev)
    z_plane = ((torch.arange(D) - (D - 1) / 2) * 8.0 / 90.0).to(dev)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev); is_ref[(D // 2) * K] = True
    return images, z_plane.repeat_interleave(K), is_ref, z_plane, frames, torch.rand(D, GRID, GRID, device=dev)


def train(K, mode="iter"):
    D = a.D
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    images, z_idx, is_ref, z_plane, fr, gt = synth(D, K)
    zf, zs = z_idx, float(1.0 / (z_plane[1] - z_plane[0]))
    corr.train()
    opt = torch.optim.AdamW(corr.parameters(), lr=1e-5)
    ts = []
    try:
        for _ in range(3):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, K)
                if not one_pass:
                    d, c = TC.r_rest(trunk, head, st, images)
            opt.zero_grad(set_to_none=True)
            if one_pass:
                def pass_loss(d, c):
                    with torch.autocast("cuda", enabled=False):
                        ((vote(fr, zf, d, c, zs, D)[0] - gt).abs().mean() / (len(TC.INTER) + 1)).backward()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d, c = corr.interleaved(st, images, fr, zf, zs, D, mode, gt, readout_loss=pass_loss)[-1]
                pass_loss(d, c)
                del d, c
            for _ in range(0 if one_pass else a.n_iter):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d, c = corr.step(st, images, fr, zf, d, c, zs, D, mode, gt)
                V, _, _ = vote(fr, zf, d, c, zs, D)
                ((V - gt).abs().mean() / a.n_iter).backward()
                d, c = d.detach(), c.detach()
            opt.step()
            del st
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        print(json.dumps({"train": True, "kind": a.kind, "D": D, "K": K, "passes": a.n_iter, "s_per_step": min(ts[1:]),
                          "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
        return True
    except torch.OutOfMemoryError:
        print(json.dumps({"train": True, "D": D, "K": K, "oom": True}), flush=True)
        return False
    finally:
        del opt
        torch.cuda.empty_cache()


for K in a.K:
    train(K, a.mode)

corr.eval()
for K in a.eval_k:
    D = a.D
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        images, z_idx, is_ref, z_plane, fr, gt = synth(D, K)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        TC.iterate(corr, trunk, head, images, z_idx, is_ref, z_idx, z_plane, K, fr, float(1.0 / (z_plane[1] - z_plane[0])), a.eval_iters, a.mode)
        torch.cuda.synchronize()
        print(json.dumps({"eval": True, "D": D, "K": K, "iters": a.eval_iters, "s_total": time.perf_counter() - t0,
                          "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
    except torch.OutOfMemoryError:
        print(json.dumps({"eval": True, "D": D, "K": K, "oom": True}), flush=True)
