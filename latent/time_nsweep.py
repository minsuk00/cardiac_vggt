"""Inference wall time vs N (frames per plane) for the seq 224 latent trunk + E1 head, on the largest val subject
(D = 15). Same computation as train_trunk.run_model (eval, bf16), timed after warm-up; trunk and head timed
separately. Compare with latent/time_cs.py (CardioStitch 224, same D).

    python -m latent.time_nsweep <best.pt>
"""
import gc
import json
import os
import sys
import time

import numpy as np
import torch

import latent.train_trunk_seq  # noqa: F401
import latent.train_trunk as TT
from latent import train as L

dev = torch.device("cuda:0")
ck = sys.argv[1]
win = json.load(open(os.path.join(os.path.dirname(ck), "args.json")))["window"]
trunk, head, cfg = TT.build(dev, head_ckpt="", window=win)
TT.load_trainable(trunk, head, torch.load(ck, map_location=dev)["model"])
trunk.eval(); head.eval()
resp = dict(cfg["data"]["augmentation"]["respiratory"])
items = [L.Subjects(L.make_ds(cfg, "val"), 30, seeded=True)[i] for i in range(30)]
b = items[int(np.argmax([len(it["slice_indices"]) for it in items]))]
print(f"subject D={len(b['slice_indices'])}  window={win}  {torch.cuda.get_device_name()}")


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


rows = []
for n in (1, 2, 4, 8, 16, 30, 60):
    ep = L.oracle_episode(b, resp, np.random.default_rng(1), dev, 60, n, rand=True)
    images, z_idx, is_ref, z_plane, frames = TT.build_inputs(b, ep, "rand", dev)
    D, K = frames.shape[:2]
    z_frame = z_plane.repeat_interleave(K)
    torch.cuda.reset_peak_memory_stats()
    ts = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for rep in range(4):                                     # rep 0 = warm-up (compile)
            t0 = sync_t()
            acc = trunk(images, z_idx, is_ref, z_frame, z_plane, K, proj=lambda j, t: head.proj[j](t))
            t1 = sync_t()
            kv = TT.head_kv(head, acc, z_frame, frames)
            V, _ = head(None, z_plane, z_frame, frames, kv=kv)
            t2 = sync_t()
            if rep:
                ts.append((t1 - t0, t2 - t1))
            del acc, kv, V
    tr, hd = np.median(np.array(ts), 0)
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    rows.append((n, D, tr, hd, mem))
    print(f"LF224 N={n:2d} D={D} frames={D * K:4d}: trunk {tr:6.2f} s  head {hd:6.2f} s  total {tr + hd:6.2f} s  "
          f"peak {mem:5.1f} GB", flush=True)
    del images, frames
    torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
r1 = rows[0]
print("ratios vs N=1 (total):", " ".join(f"N{n}:{(t + h) / (r1[2] + r1[3]):.1f}x" for n, _, t, h, _ in rows))
