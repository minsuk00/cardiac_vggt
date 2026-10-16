#!/usr/bin/env python
"""Train the latent trunk (latent/trunk.py) + the E1 Latent64 head, rand arm (or gtae).

Data = latent.train's episodes: 60-frame HRV episode per training subject, per plane K ~ U{lo..hi}
frames drawn uniformly at random (no oracle info), reference plane = its target-phase frame in
all K slots; gtae: the GT target slice, K=1. Loss L1 + heart_w * heart-ROI L1.
Trainable: write/read (= the global blocks' weights) + |dz| slopes + read gates + latent offset +
head at --lr; frame blocks + z_embedder + camera/register tokens at --lr-frame; patch_embed frozen.
Resumes from <out>/last.pt (optimizer, scheduler, step, rng) -- SLURM requeue safe.

    python -m latent.train_trunk --arm rand --out temp/owned1/e2/<name> [--steps 10000]
"""
import argparse
import gc
import json
import os
import random
import signal
import time

import numpy as np
import torch

from latent import train as L
from latent.model64 import Latent64
from latent.trunk import LatentTrunk, head_kv

E1_HEAD = "temp/owned1/e1/u64_rand_s10000/last.pt"


def build_inputs(b, ep, arm, dev):
    """-> images (D*K, 3, 518, 518) plane-major, z_idx (D*K,), is_ref (D*K,), z_plane (D,), frames (D, K, 256, 256)."""
    batch = L.collate(b, dev)
    if arm == "gtae":
        batch["phases"] = ep["gt"][None, None]
        cand = np.zeros((ep["gt"].shape[0], 1), dtype=np.int64)
    else:
        batch["phases"] = ep["bundle"][None]
        cand = ep["cand"]
    return inputs_from_batch(batch, cand, dev)


def inputs_from_batch(batch, cand, dev):
    """batch with phases (1, F, D, H, W) and slot 0 = the reference plane; cand (D, K) frame indices."""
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
        imgs.append(batch["images"][0, order])                                   # (D, 3, 518, 518)
    images = torch.stack(imgs, 1).flatten(0, 1)                                  # plane-major (D*K, ...)
    z_idx = batch["z_indices"][0].reshape(-1)[order].repeat_interleave(K)
    is_ref = torch.zeros(D, K, dtype=torch.bool, device=dev)
    is_ref[zs[0]] = True                                                         # slot 0 = the reference plane
    return images, z_idx, is_ref.flatten(), z_plane, frames


def forward(trunk, head, b, ep, arm, dev):
    return run_model(trunk, head, *build_inputs(b, ep, arm, dev))


def run_model(trunk, head, images, z_idx, is_ref, z_plane, frames):
    K = frames.shape[1]
    z_frame = z_plane.repeat_interleave(K)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        acc = trunk(images, z_idx, is_ref, z_frame, z_plane, K,
                    proj=lambda j, t: head.proj[j](t))
        kv = head_kv(head, acc, z_frame, frames)
        V, _ = head(None, z_plane, z_frame, frames, kv=kv)
    if not trunk.training and K > 16:
        # dynamo keeps the last traced flex inputs alive (TrackedFake / example_value): 13 GB after one
        # N=60, D=20 forward, so the next subject OOMs; a reset frees them (measured 17.3 -> 4.6 GB).
        del acc, kv
        torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
    return V.float(), frames


@torch.no_grad()
def evaluate(trunk, head, items, resp_cfg, dev, a, n_eval):
    trunk.eval(); head.eval()
    rows = []
    for i, b in enumerate(items):
        k = 1 if a.arm == "gtae" else n_eval
        ep = L.oracle_episode(b, resp_cfg, np.random.default_rng(777 + i), dev, a.n_frames, k, rand=True)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        V, frames = forward(trunk, head, b, ep, a.arm, dev)
        m = ep["heart"]
        if i < 2 and a.out:
            torch.save({"V": V.cpu(), "gt": ep["gt"].cpu(), "heart": m.cpu()}, os.path.join(a.out, f"val{i}.pt"))
        rows.append({"psnr": L.heart_psnr(V, ep["gt"], m), "psnr_frame0": L.heart_psnr(frames[:, 0], ep["gt"], m)})
    trunk.train(); head.train()
    r = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    r["n"] = len(rows)
    return r


def build(dev, head_ckpt=E1_HEAD, window=3):
    vggt, cfg = L.load_model_from_run(os.path.join(L.ROOT, L.VGGT_CKPT), device=dev)
    agg = vggt.aggregator
    trunk = LatentTrunk(agg, window=window, direct_max=80).to(dev)
    head = Latent64(log_n=True).to(dev)
    if head_ckpt:
        head.load_state_dict(torch.load(head_ckpt, map_location=dev)["model"])
    agg.patch_embed.requires_grad_(False)
    return trunk, head, cfg


def param_groups(trunk, head, lr, lr_frame):
    agg = trunk.agg
    frame = list(agg.frame_blocks.parameters()) + list(agg.z_embedder.parameters()) + [agg.camera_token, agg.register_token]
    mix = list(trunk.mix.parameters()) + [trunk.gate, trunk.lat0] + list(head.parameters())
    if isinstance(trunk.log_b, torch.nn.Parameter):
        mix.append(trunk.log_b)
    return [{"params": mix, "lr": lr}, {"params": frame, "lr": lr_frame}]


def trainable_state(trunk, head):
    sd = {f"trunk.{k}": v for k, v in trunk.state_dict().items() if ".patch_embed." not in f".{k}"}
    sd.update({f"head.{k}": v for k, v in head.state_dict().items()})
    return sd


def load_trainable(trunk, head, sd):
    t = {k[6:]: v for k, v in sd.items() if k.startswith("trunk.")}
    h = {k[5:]: v for k, v in sd.items() if k.startswith("head.")}
    miss, unexp = trunk.load_state_dict(t, strict=False)
    assert not unexp and all("patch_embed" in m for m in miss), (unexp, [m for m in miss if "patch_embed" not in m][:5])
    head.load_state_dict(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["rand", "gtae"], default="rand")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-frame", type=float, default=1e-5)
    ap.add_argument("--k-range", default="2,8")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--heart-w", type=float, default=0.5)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=8)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--head-ckpt", default=E1_HEAD, help="'' = fresh head")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing probes)")
    ap.add_argument("--fixed-episode", action="store_true", help="SANITY: train + validate on val episode 0 only")
    ap.add_argument("--eval-ckpt", default="", help="only evaluate this ckpt at --eval-n, into --out")
    a = ap.parse_args()
    k_lo, k_hi = (int(x) for x in a.k_range.split(","))
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last.pt")
    dev = torch.device("cuda:0")
    torch.manual_seed(0); random.seed(0)
    trunk, head, cfg = build(dev, a.head_ckpt, a.window)
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    val_items = [L.Subjects(L.make_ds(cfg, "val"), a.n_val, seeded=True)[i] for i in range(a.n_val)]
    if a.eval_ckpt:
        if os.path.exists(os.path.join(a.out, "eval.json")):
            raise SystemExit(f"{a.out} already has eval.json")
        load_trainable(trunk, head, torch.load(a.eval_ckpt, map_location=dev)["model"])
        t0 = time.time()
        m = evaluate(trunk, head, val_items, resp_cfg, dev, a, a.eval_n)
        m.update(eval_n=a.eval_n, ckpt=a.eval_ckpt, sec=time.time() - t0, sec_per_volume=(time.time() - t0) / m["n"],
                 mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        print(json.dumps(m), flush=True)
        json.dump(m, open(os.path.join(a.out, "eval.json"), "w"), indent=2)
        return
    opt = torch.optim.AdamW(param_groups(trunk, head, a.lr, a.lr_frame), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in opt.param_groups], total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    start, best = 0, -1e9
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        load_trainable(trunk, head, ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, rng = ck["step"], ck["best"], ck["rng"]
        print(f"resumed from {last} at step {start}", flush=True)
    elif os.path.exists(os.path.join(a.out, "log.jsonl")):
        raise SystemExit(f"{a.out} has a log but no last.pt; pick a new --out")
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    n_par = sum(p.numel() for g in opt.param_groups for p in g["params"])
    print(f"trainable params {n_par / 1e6:.1f}M", flush=True)

    def save(step, name="last.pt"):
        tmp = os.path.join(a.out, name + ".tmp")
        torch.save({"model": trainable_state(trunk, head), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "best": best, "rng": rng, "args": vars(a)}, tmp)
        os.replace(tmp, os.path.join(a.out, name))

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))
    if a.fixed_episode:
        val_items = val_items[:1]
        it = iter(lambda: val_items[0], None)
    else:
        loader = torch.utils.data.DataLoader(L.Subjects(L.make_ds(cfg, "train"), a.steps), batch_size=None,
                                             num_workers=a.workers, collate_fn=lambda x: x,
                                             worker_init_fn=lambda w: random.seed(1000 + w + 7919 * start),
                                             persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None)
        it = iter(loader)
    trunk.train(); head.train()
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        b = next(it)
        ep_rng = np.random.default_rng(777) if a.fixed_episode else rng
        k = int(rng.integers(k_lo, k_hi + 1)) if a.arm == "rand" else 1
        ep = L.oracle_episode(b, resp_cfg, ep_rng, dev, a.n_frames, k, rand=True)
        V, _ = forward(trunk, head, b, ep, a.arm, dev)
        loss, parts = L.loss_fn(V, ep, a.heart_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); sched.step()
        if step % a.log_every == 0:
            rec = dict(step=step, loss=float(loss), **parts, k=k, D=int(V.shape[0]), sec=time.time() - t0,
                       mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gate=trunk.gate.abs().mean().item())
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step == a.max_steps:
            break
        if step % a.val_every == 0 or step == a.steps:
            m = evaluate(trunk, head, val_items, resp_cfg, dev, a, a.eval_n)
            m.update(step=step, val=True, sec=time.time() - t0)
            print(json.dumps(m), flush=True)
            log.write(json.dumps(m) + "\n"); log.flush()
            if m["psnr"] > best:
                best = m["psnr"]
                torch.save({"model": trainable_state(trunk, head), "step": step}, os.path.join(a.out, "best.pt"))
            save(step)
        elif step % a.ckpt_every == 0 or stop["flag"]:
            save(step)
        if stop["flag"]:
            print(f"SIGUSR1: saved at step {step}, exiting for requeue", flush=True)
            raise SystemExit(0)


if __name__ == "__main__":
    main()
