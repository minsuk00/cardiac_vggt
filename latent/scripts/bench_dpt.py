"""Cost of CardioStitch's 224 DPT point head run on EVERY frame (debate-2 design, docs/137): wall time + peak
memory for S frames (S = N*D), inference (bf16, no grad) and a training step (bf16 forward + backward into the
tokens and the head). Random tokens of the real shape; weights = the CardioStitch 224 checkpoint's head.

    python latent/scripts/bench_dpt.py
"""
import time

import torch

from inference.load_run import load_model_from_run

CK = "scratch/logs/210823345_burst1noreg224dmax15_curatedv2/ckpts/checkpoint_last.pt"
dev = torch.device("cuda:0")
model, _ = load_model_from_run(CK, device=dev)
head, agg = model.point_head, model.aggregator
psi = agg.patch_start_idx
C = 2 * agg.frame_blocks[0].attn.qkv.in_features                    # frame+global concat width
print(f"{torch.cuda.get_device_name()}  patch_start_idx={psi}  token dim={C}", flush=True)
del agg


def tokens(S, grad):
    P = (224 // 14) ** 2
    t = [torch.randn(1, S, psi + P, C, device=dev, dtype=torch.bfloat16, requires_grad=grad) for _ in range(24)]
    return t, torch.rand(1, S, 3, 224, 224, device=dev)


def run(S, train, chunk):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    toks, imgs = tokens(S, train)
    base = torch.cuda.memory_allocated()
    ts = []
    for r in range(3):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.set_grad_enabled(train), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = head(toks, imgs, psi, frames_chunk_size=chunk)
            out = out[0] if isinstance(out, tuple) else out
        if train:
            out.float().mean().backward()
            head.zero_grad(set_to_none=True)
            for t in toks:
                t.grad = None
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        del out
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
    print(f"DPT S={S:4d} {'train' if train else 'infer'} chunk={chunk}: {min(ts[1:]):.3f} s  "
          f"peak extra {peak:.1f} GB (tokens {base / 2 ** 30:.1f} GB)", flush=True)
    del toks, imgs


for S in (120, 180, 900):
    run(S, False, 8)
for S in (120, 180):
    try:
        run(S, True, 8)
    except torch.OutOfMemoryError:
        print(f"DPT S={S} train: OOM", flush=True)
        torch.cuda.empty_cache()
