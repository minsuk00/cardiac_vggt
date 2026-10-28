"""Goal Step 3: s/step + peak memory of one training step of each latent/train_iter arm at D, K (default the worst
case D=21, K=60), real frozen base (arm R), synthetic inputs of the real shapes; then no-grad inference (base +
--eval-iters iterations) at each --eval-k (e.g. 60 190).

    python -m latent.scripts.mem_iter [--arms iter zero oracle ft60] [--D 21] [--K 60] [--eval-k 60 190]
"""
import argparse
import json
import time

import torch

import latent.iter_corrector as IC
from latent.splat_v0 import GRID, vote
from latent.train_iter import BASE_R, load_base

ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="*", default=["iter", "zero", "oracle", "ft60"])
ap.add_argument("--D", type=int, default=21)
ap.add_argument("--K", type=int, default=60)
ap.add_argument("--n-iter", type=int, default=3)
ap.add_argument("--eval-k", nargs="*", type=int, default=[60, 190])
ap.add_argument("--eval-D", type=int, default=0)
ap.add_argument("--eval-iters", type=int, default=5)
a = ap.parse_args()
dev = torch.device("cuda:0")
trunk, head, _ = load_base(BASE_R, dev)


def synth(D, K):
    g = torch.Generator().manual_seed(0)
    images = torch.rand(D * K, 3, 224, 224, generator=g).to(dev)
    frames = torch.rand(D, K, GRID, GRID, generator=g).to(dev)
    z_plane = ((torch.arange(D) - (D - 1) / 2) * 8.0 / 90.0).to(dev)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev); is_ref[(D // 2) * K] = True
    return images, z_plane.repeat_interleave(K), is_ref, z_plane, frames, torch.rand(D, GRID, GRID, device=dev)


def base(images, z_idx, is_ref, z_plane, frames, head_grad):
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            outs = trunk(images, z_idx, is_ref, zf, z_plane, K)
        with torch.set_grad_enabled(head_grad):
            d0, c0 = head(outs, images)
    del outs
    return frames.reshape(D * K, GRID, GRID), zf, float(1.0 / (z_plane[1] - z_plane[0])), d0, c0


D, K = a.D, a.K
for arm in a.arms:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x = synth(D, K)
    if arm == "ft60":
        corr, params = None, list(head.parameters())
        head.requires_grad_(True); head.train()
    else:
        head.requires_grad_(False); head.eval()
        corr = IC.Corrector().to(dev).train()
        with torch.no_grad():
            corr.out.weight.normal_(0, 1e-3)
        params = list(corr.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4)
    n_iter = 1 if arm == "oracle" else a.n_iter
    ts, tb = [], []
    try:
        for r in range(3):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            fr, zf, zs, d0, c0 = base(*x[:5], head_grad=corr is None)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            if corr is None:
                V, _, _ = vote(fr, zf, d0, c0, zs, D)
                (V - x[5]).abs().mean().backward()
            else:
                d, c = d0, c0
                for i in range(n_iter):
                    V, d, c = IC.step(corr, fr, zf, d, c, zs, D, arm, x[5])
                    ((V - x[5]).abs().mean() / n_iter).backward()
                    d, c = d.detach(), c.detach()
            opt.step()
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0); tb.append(t1 - t0)
        print(json.dumps({"arm": arm, "D": D, "K": K, "frames": D * K, "s_per_step": min(ts[1:]),
                          "s_base_pass": min(tb[1:]), "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
    except torch.OutOfMemoryError:
        print(json.dumps({"arm": arm, "D": D, "K": K, "oom": True}), flush=True)
    del x, opt
    head.requires_grad_(False)

head.eval()
corr = IC.Corrector().to(dev).eval()
with torch.no_grad():
    corr.out.weight.normal_(0, 1e-3)
for K in a.eval_k:
    D = a.eval_D or a.D
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        x = synth(D, K)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            fr, zf, zs, d0, c0 = base(*x[:5], head_grad=False)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            IC.iterate(corr, fr, zf, d0, c0, zs, D, a.eval_iters)
        torch.cuda.synchronize()
        print(json.dumps({"eval": True, "D": D, "K": K, "frames": D * K, "iters": a.eval_iters, "s_total": time.perf_counter() - t0,
                          "s_base": t1 - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}), flush=True)
    except torch.OutOfMemoryError:
        print(json.dumps({"eval": True, "D": D, "K": K, "oom": True}), flush=True)
    x = None
