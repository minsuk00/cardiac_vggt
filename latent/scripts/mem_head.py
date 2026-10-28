"""Goal Step 3 for the head corrector (docs/141 §3): s/step + peak memory of one training step (5 detached passes)
at D, K (default the worst case D=21, K=60), real frozen base (arm R), synthetic inputs of the real shapes; then
no-grad inference (base + --eval-iters iterations) at each --eval-k.

    python -m latent.scripts.mem_head [--D 21] [--K 60] [--n-iter 5] [--eval-k 60 190]
"""
import argparse
import json
import time

import torch

import latent.head_corrector as HC
from latent.splat_v0 import GRID
from latent.train_iter import BASE_R, load_base

ap = argparse.ArgumentParser()
ap.add_argument("--D", type=int, default=21)
ap.add_argument("--K", type=int, default=60)
ap.add_argument("--n-iter", type=int, default=5)
ap.add_argument("--eval-k", nargs="*", type=int, default=[60, 190])
ap.add_argument("--eval-iters", type=int, default=5)
a = ap.parse_args()
dev = torch.device("cuda:0")
trunk, head, _ = load_base(BASE_R, dev)
head.requires_grad_(False); head.eval()
corr = HC.HeadCorrector(head).to(dev)


def synth(D, K, dev):                                  # = latent/scripts/mem_iter.py
    g = torch.Generator().manual_seed(0)
    images = torch.rand(D * K, 3, 224, 224, generator=g).to(dev)
    frames = torch.rand(D, K, GRID, GRID, generator=g).to(dev)
    z_plane = ((torch.arange(D) - (D - 1) / 2) * 8.0 / 90.0).to(dev)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev); is_ref[(D // 2) * K] = True
    return images, z_plane.repeat_interleave(K), is_ref, z_plane, frames, torch.rand(D, GRID, GRID, device=dev)


def base(images, z_idx, is_ref, z_plane, frames):
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outs = trunk(images, z_idx, is_ref, zf, z_plane, K)
        d0, c0 = head(outs, images)
    return outs, frames.reshape(D * K, *frames.shape[2:]), zf, float(1.0 / (z_plane[1] - z_plane[0])), d0, c0


def run(arm):
    D, K = a.D, a.K
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x = synth(D, K, dev)
    ri = int(x[2].nonzero()[0, 0])
    corr.train()
    opt = torch.optim.AdamW(corr.parameters(), lr=1e-4)
    ts = []
    try:
        for _ in range(3):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            outs, fr, zf, zs, d, c = base(*x[:5])
            opt.zero_grad(set_to_none=True)
            for _ in range(a.n_iter):
                V, d, c = HC.step(corr, outs, x[0], fr, zf, d, c, zs, D, ri, arm, x[5])
                ((V - x[5]).abs().mean() / a.n_iter).backward()
            opt.step()
            del outs
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        print(json.dumps({"arm": arm, "D": D, "K": K, "passes": a.n_iter, "s_per_step": min(ts[1:]),
                          "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
    except torch.OutOfMemoryError:
        print(json.dumps({"arm": arm, "D": D, "K": K, "oom": True}), flush=True)
    del opt


for arm in ("iter", "oracle"):
    run(arm)

corr.eval()
for K in a.eval_k:
    D = a.D
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        x = synth(D, K, dev)
        ri = int(x[2].nonzero()[0, 0])
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            outs, fr, zf, zs, d0, c0 = base(*x[:5])
            HC.iterate(corr, outs, x[0], fr, zf, d0, c0, zs, D, ri, a.eval_iters)
        torch.cuda.synchronize()
        print(json.dumps({"eval": True, "D": D, "K": K, "iters": a.eval_iters, "s_total": time.perf_counter() - t0,
                          "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
        del outs
    except torch.OutOfMemoryError:
        print(json.dumps({"eval": True, "D": D, "K": K, "oom": True}), flush=True)
    x = None
