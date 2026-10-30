"""Inference wall time + peak GPU memory vs N (frames per plane) at one input resolution, for the vote model
(latent fusion trunk + DPT vote head, = arms R / R336 / R518) or CardioStitch (VGGT global attention + DPT
point head). Synthetic inputs of a fixed shape (D planes x N frames, random pixels): timing / memory do not
depend on content. Neither side includes the splat (as latent/time_cs.py, docs/135 §13.2). bf16, no grad.
Init weights only (the trained arms differ in values, not in compute). Stops at the first OOM.

    python -m latent.time_res --model lf --img 518
    python -m latent.time_res --model cs --img 518
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import torch

dev = torch.device("cuda:0")
NS = (1, 2, 4, 8, 16, 30, 60)


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("lf", "cs"), required=True)
    ap.add_argument("--img", type=int, required=True)
    ap.add_argument("--D", type=int, default=15)
    ap.add_argument("--dz", type=float, default=10.0, help="slice pitch, mm (z_norm = z_mm / 90)")
    ap.add_argument("--ns", default=",".join(map(str, NS)))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    D, R = a.D, a.img
    z_plane = ((torch.arange(D, device=dev) - (D - 1) / 2) * a.dz / 90.0).float()

    if a.model == "lf":
        from latent.train_splat import build
        trunk, head, _ = build(dev, img=R, splat_res=R)
        trunk.eval(); head.eval()

        def fwd(K):
            n = D * K
            images = torch.rand(n, 3, R, R, device=dev)
            z_idx = z_plane.repeat_interleave(K)
            is_ref = torch.zeros(n, dtype=torch.bool, device=dev)
            is_ref[(D // 2) * K] = True
            z_frame = z_plane.repeat_interleave(K)
            outs = trunk(images, z_idx, is_ref, z_frame, z_plane, K)
            d, logc = head(outs, images)
            return d, logc
    else:
        from inference.load_run import load_model_from_run
        from latent import train as L
        vggt, _ = load_model_from_run(os.path.join(L.ROOT, L.VGGT_CKPT), device=dev)
        vggt.eval().requires_grad_(False)

        def fwd(K):
            S = D * K
            images = torch.rand(1, S, 3, R, R, device=dev)
            batch = {"z_indices": z_plane.repeat_interleave(K)[None],
                     "scanner_coords": torch.zeros(1, S, R, R, 3, device=dev)}
            return vggt(images, batch=batch)

    print(f"{a.model} img={R} D={D} {torch.cuda.get_device_name()}", flush=True)
    rows = []
    for K in (int(x) for x in a.ns.split(",")):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for rep in range(4 if K <= 16 else 2):                   # rep 0 = warm-up (compile)
                    t0 = sync_t()
                    out = fwd(K)
                    t1 = sync_t()
                    del out
                    if rep:
                        ts.append(t1 - t0)
                    print(f"  N={K:2d} rep {rep}: {t1 - t0:7.2f} s", flush=True)
        except torch.OutOfMemoryError:
            print(f"{a.model}{R} N={K:2d} frames={D * K:4d}: OOM", flush=True)
            rows.append(dict(N=K, frames=D * K, sec=None, peak_gb=None, oom=True))
            break
        finally:
            out = None
            torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
        sec, mem = float(np.median(ts)), torch.cuda.max_memory_allocated() / 2 ** 30
        rows.append(dict(N=K, frames=D * K, sec=sec, peak_gb=mem, oom=False))
        print(f"{a.model}{R} N={K:2d} frames={D * K:4d}: {sec:7.2f} s  peak {mem:5.1f} GB", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(dict(model=a.model, img=R, D=D, gpu=torch.cuda.get_device_name(), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
