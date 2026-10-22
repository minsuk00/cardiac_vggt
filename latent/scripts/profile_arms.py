"""Where does the time go in arms base / B / C (docs/135 §13.5)? Same subject (largest val, D=15), same random
K-frame episode; per arm: inference forward (trunk alone, full run_model -> head = full - trunk) and one training
step (train mode, forward + L1 backward, activation checkpointing as in training). Median of 3 after warm-up.
Weights = init (timing does not depend on them). One arm per process (each arm module patches TT.build/run_model).

    python latent/scripts/profile_arms.py base|B|C
"""
import gc
import os
import sys
import time

import numpy as np
import torch

ARM = sys.argv[1]
if ARM == "B":
    os.environ["LATDEC_FINE"] = "1"
import latent.train_trunk_seq  # noqa: F401,E402  (224 trunk + seq episodes; base)
if ARM == "B":
    import latent.train_trunk_latdec  # noqa: F401,E402
elif ARM == "C":
    import latent.train_trunk_clean  # noqa: F401,E402
import latent.train_trunk as TT  # noqa: E402
from latent import train as L  # noqa: E402

dev = torch.device("cuda:0")
t_setup = time.perf_counter()
trunk, head, cfg = TT.build(dev)
t_build = time.perf_counter()
resp = dict(cfg["data"]["augmentation"]["respiratory"])
subs = L.Subjects(L.make_ds(cfg, "val"), 30, seeded=True)
for i in range(30):                                                                # first val subject with D=15
    b = subs[i]
    if len(b["slice_indices"]) >= 15:
        break
print(f"setup: build {t_build - t_setup:.0f} s, data {time.perf_counter() - t_build:.0f} s (subject {i})", flush=True)
proj = None if ARM == "C" else (lambda j, t: head.proj[j](t))
print(f"arm={ARM} D={len(b['slice_indices'])} {torch.cuda.get_device_name()}  "
      f"head params {sum(p.numel() for p in head.parameters()) / 1e6:.1f} M", flush=True)


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


def med(f, reps=4):
    ts = []
    for r in range(reps):                                                          # r 0 = warm-up (compile)
        t0 = sync_t(); f(); t1 = sync_t()
        if r:
            ts.append(t1 - t0)
    return float(np.median(ts))


for K in (8, 12):
    ep = L.oracle_episode(b, resp, np.random.default_rng(1), dev, 60, K, rand=True)
    images, z_idx, is_ref, z_plane, frames = TT.build_inputs(b, ep, "rand", dev)
    D = frames.shape[0]
    z_frame = z_plane.repeat_interleave(K)
    trunk.eval(); head.eval()
    with torch.no_grad():
        def trunk_only():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                trunk(images, z_idx, is_ref, z_frame, z_plane, K, proj=proj)
        t_trunk = med(trunk_only)
        t_full = med(lambda: TT.run_model(trunk, head, images, z_idx, is_ref, z_plane, frames))
    trunk.train(); head.train()
    torch.cuda.reset_peak_memory_stats()

    def step():
        V, _ = TT.run_model(trunk, head, images, z_idx, is_ref, z_plane, frames)
        (V - ep["gt"]).abs().mean().backward()
        for p in list(trunk.parameters()) + list(head.parameters()):
            p.grad = None
    t_step = med(step)
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"PROF arm={ARM} K={K:2d} D={D} frames={D * K}: infer trunk {t_trunk:.3f} s  head {t_full - t_trunk:.3f} s  "
          f"total {t_full:.3f} s | train step {t_step:.3f} s  peak {mem:.1f} GB", flush=True)
    del images, frames
    torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
