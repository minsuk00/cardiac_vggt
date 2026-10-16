"""CardioStitch 224 (VGGT, global attention; the burst1noreg224 ckpt = the latent trunk's init) forward time vs
frames S = D*N, D = 15. Synthetic inputs (timing only); bf16 autocast as cs_batch; splat not included (the latent
fusion timing, latent/time_nsweep.py, has no splat either). Stops at OOM.

    python -m latent.time_cs
"""
import time

import numpy as np
import torch

from inference.load_run import load_model_from_run

dev = torch.device("cuda:0")
D, RES = 15, 224
CK = "scratch/logs/210823345_burst1noreg224dmax15_curatedv2/ckpts/checkpoint_last.pt"
print(torch.cuda.get_device_name())
vggt, _ = load_model_from_run(CK, device=dev)
vggt.eval().requires_grad_(False)
for n in (1, 2, 4, 8, 16, 30, 60):
    S = D * n
    try:
        img = torch.rand(1, S, 3, RES, RES, device=dev)
        batch = {"z_indices": torch.linspace(-1, 1, S, device=dev)[None],
                 "scanner_coords": torch.zeros(1, S, RES, RES, 3, device=dev)}
        torch.cuda.reset_peak_memory_stats()
        ts = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for rep in range(4):                                         # rep 0 = warm-up
                torch.cuda.synchronize(); t0 = time.perf_counter()
                vggt(img, batch=batch)
                torch.cuda.synchronize()
                if rep:
                    ts.append(time.perf_counter() - t0)
        print(f"CS224 N={n:2d} S={S:4d}: {np.median(ts):7.2f} s  peak {torch.cuda.max_memory_allocated() / 2 ** 30:5.1f} GB",
              flush=True)
    except torch.OutOfMemoryError:
        print(f"CS224 N={n:2d} S={S:4d}: OOM", flush=True)
        break
    finally:
        img = batch = None
        torch.cuda.empty_cache()
