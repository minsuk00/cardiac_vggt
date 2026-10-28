#!/usr/bin/env python
"""Train the iterative corrector (latent/iter_corrector.py) on a FROZEN vote arm, all-frames regime (docs/141).

Arms (--arm):
  iter    corrector, --n-iter iterations, leave-one-out feedback from the current volume
  zero    the same corrector / iterations / compute, feedback channels zeroed (isolates the feedback)
  oracle  1 iteration, feedback = the GT target volume at the landing points (diagnostic ceiling)
  ft60    no corrector: the base's DPT vote head fine-tuned at N=60 (isolates "just training at 60")
Base = --base (default arm R, temp/owned1/vote/R_v2/best.pt), staged to /tmp; trunk always frozen and run under
no_grad once per step; for iter / zero / oracle the head is frozen too. Episodes = train_splat's 60-frame HRV +
breathing streams, every plane shows all --k frames (consecutive window = the whole stream at k = n_frames).
Loss = volume L1 + heart_w * heart L1 on EVERY iterate (each iterate's loss backpropagated on its own; inputs of
an iterate are detached, ENS-style). Val = the stratified 30 val subjects at --eval-n consecutive frames:
heart PSNR of every iterate 0..--eval-iters (0 = the base). best.pt = best PSNR at iterate --n-iter.
Resumes from <out>/last.pt (requeue-safe, SIGUSR1 -> save + exit).

    python -m latent.train_iter --arm iter --out temp/owned1/iter/iter [--steps 4000]
"""
import argparse
import json
import os
import random
import signal
import time

import numpy as np
import torch

import latent.head_corrector as HC
import latent.iter_corrector as IC
import latent.train_splat as TSP
import latent.train_trunk as TT
from latent import train as L
from latent.splat_v0 import GRID, vote
from latent.strat_val import stratified_indices
from vggt.utils.checkpoint_stage import stage_checkpoint_to_local

BASE_R = "temp/owned1/vote/R_v2/best.pt"
ARM_KEYS = ("arm", "base", "steps", "lr", "n_iter", "n_iter_rand", "k", "n_frames", "heart_w", "seed", "fixed_episode", "ch",
            "corrector", "beta", "head_lr")


def load_base(path, dev):
    """The frozen vote arm (trunk + head) from its train_splat args.json + weights."""
    args = json.load(open(os.path.join(os.path.dirname(path), "args.json")))
    trunk, head, cfg = TSP.build(dev, args["conf"], args.get("rigid", False), args["window"], args.get("render", "splat"),
                                 not args.get("no_delta", False), args.get("img", 224), args.get("init", ""),
                                 args.get("splat_res", 0))
    assert head.res == GRID and head.render == "splat", "the corrector assumes the native 256 splat"
    TT.load_trainable(trunk, head, torch.load(stage_checkpoint_to_local(path), map_location=dev, weights_only=False)["model"])
    trunk.requires_grad_(False); trunk.eval()
    return trunk, head, cfg


def base_pass(trunk, head, b, ep, dev, head_grad=False, keep=None):
    """-> frames (D*K, 256, 256), z_frame, z_scale, D, d0, c0 (no graph unless head_grad). keep (a dict): also
    stores the trunk tokens, the model images and the reference frame's index (the head corrector reads them)."""
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    z_frame = z_plane.repeat_interleave(K)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            outs = trunk(images, z_idx, is_ref, z_frame, z_plane, K)
        with torch.set_grad_enabled(head_grad):
            d0, c0 = head(outs, images)
    if keep is not None:
        keep.update(outs=outs, images=images, ref_idx=int(is_ref.nonzero()[0, 0]))
    del outs
    return frames.reshape(D * K, GRID, GRID), z_frame, float(1.0 / (z_plane[1] - z_plane[0])), D, d0, c0


def run_iters(corr, kind, fr, zf, d0, c0, zs, D, n_it, mode, gt, keep):
    """Inference iterates for either corrector kind."""
    if kind == "head":
        return HC.iterate(corr, keep["outs"], keep["images"], fr, zf, d0, c0, zs, D, keep["ref_idx"], n_it, mode, gt)
    return IC.iterate(corr, fr, zf, d0, c0, zs, D, n_it, mode, gt)


def train_step(corr, kind, fr, zf, d, c, zs, D, mode, gt, keep):
    if kind == "head":
        return HC.step(corr, keep["outs"], keep["images"], fr, zf, d, c, zs, D, keep["ref_idx"], mode, gt)
    return IC.step(corr, fr, zf, d, c, zs, D, mode, gt)


@torch.no_grad()
def evaluate(trunk, head, corr, items, resp_cfg, dev, a):
    """Heart PSNR per iterate (0 = base) + holes / |Delta| / c spread at the last iterate, per val subject."""
    head.eval()
    if corr is not None:
        corr.eval()
    mode = "iter" if a.arm == "ft60" else a.arm
    n_it = 0 if corr is None else (1 if a.arm == "oracle" and a.corrector == "cnn" else a.eval_iters)
    rows = []
    for vi, b in items:
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, a.n_frames, a.eval_n, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        keep = {}
        fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev, keep=keep)
        if corr is None:
            Vs, d, c = [vote(fr, zf, d0, c0, zs, D, chunk=IC.VOTE_CHUNK)[0]], d0, c0
        else:
            Vs, d, c = run_iters(corr, a.corrector, fr, zf, d0, c0, zs, D, n_it, mode, ep["gt"], keep)
        del keep
        _, _, cov = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)
        m = ep["heart"]
        r = {f"psnr_it{k}": L.heart_psnr(V, ep["gt"], m) for k, V in enumerate(Vs)}
        r.update(subject=vi, hole_heart=float((cov[m] < 0.5).float().mean()),
                 d_mm=float((d * torch.tensor(IC.MM_PER_NORM, device=dev)).norm(dim=-1).mean()),
                 logc_std=TSP.logc_spread(c, fr.view(D, -1, GRID, GRID)))
        rows.append(r)
    head.train() if a.arm == "ft60" else head.eval()
    if corr is not None:
        corr.train()
    out = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "subject"}
    out["n"] = len(rows)
    return out, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["iter", "zero", "oracle", "ft60"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE_R)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-4, help="corrector lr (ft60: the head's lr, default 1e-5 there)")
    ap.add_argument("--n-iter", type=int, default=3, help="training unroll (oracle: forced to 1); best.pt is chosen at this iterate")
    ap.add_argument("--n-iter-rand", default="", help="'lo,hi': each step unrolls n ~ U{lo..hi} iterations instead "
                                                     "(trains the iterates past --n-iter too; oracle ignores it)")
    ap.add_argument("--k", type=int, default=60, help="frames per plane in training")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--heart-w", type=float, default=0.5)
    ap.add_argument("--ch", type=int, default=32, help="corrector width")
    ap.add_argument("--corrector", choices=["cnn", "head"], default="cnn",
                    help="cnn: the token-blind per-frame CNN (iter_corrector); head: the reference-anchored copy "
                         "of R's DPT head reading the trunk tokens (head_corrector, docs/141 §3)")
    ap.add_argument("--beta", type=float, default=0.1, help="head corrector: ENS step size")
    ap.add_argument("--head-lr", type=float, default=1e-5, help="head corrector: lr of the copied DPT weights")
    ap.add_argument("--eval-n", type=int, default=60)
    ap.add_argument("--eval-iters", type=int, default=8, help="val runs iterates 0..this (stability past training)")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--n-per-source", type=int, default=6)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing probes)")
    ap.add_argument("--fixed-episode", action="store_true", help="SANITY: train + validate on val episode 0 only")
    ap.add_argument("--no-val", action="store_true", help="probes: skip validation")
    a = ap.parse_args(argv)
    if a.arm == "oracle" and a.corrector == "cnn":                     # head: the oracle takes ITER's passes (beta-limited)
        a.n_iter = 1
    if a.arm == "ft60" and a.lr == ap.get_default("lr"):
        a.lr = 1e-5                                                     # R's head lr (train_splat param_groups)
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last.pt")
    dev = torch.device("cuda:0")
    torch.manual_seed(a.seed); random.seed(a.seed)
    trunk, head, cfg = load_base(a.base, dev)
    if a.arm == "ft60":
        corr, params = None, list(head.parameters())
        head.train()
    elif a.corrector == "head":
        head.requires_grad_(False); head.eval()
        corr = HC.HeadCorrector(head, beta=a.beta).to(dev).train()
        params = list(corr.parameters())
    else:
        head.requires_grad_(False); head.eval()
        corr = IC.Corrector(ch=a.ch).to(dev).train()
        params = list(corr.parameters())
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    vds = L.make_ds(cfg, "val")
    vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
    val_items = [(i, vsub[i]) for i in stratified_indices(vds, a.n_per_source)]
    groups = [{"params": params, "lr": a.lr}]
    if corr is not None and a.corrector == "head":   # copied DPT at R's head lr; phi / inj / output_conv2 at lr
        fast = {id(p) for p in corr.dpt.scratch.output_conv2.parameters()}
        dpt_ids = {id(p) for p in corr.dpt.parameters() if id(p) not in fast}
        groups = [{"params": [p for p in params if id(p) in dpt_ids], "lr": a.head_lr},
                  {"params": [p for p in params if id(p) not in dpt_ids], "lr": a.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(a.seed)
    start, best = 0, -1e9
    state = (lambda: head.state_dict()) if corr is None else (lambda: corr.state_dict())
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        diff = {k: (ck["args"].get(k), v) for k, v in vars(a).items() if k in ARM_KEYS and ck["args"].get(k) != v}
        if diff:
            raise SystemExit(f"resume config differs from {last}: {diff}")
        (head if corr is None else corr).load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, rng = ck["step"], ck["best"], ck["rng"]
        print(f"resumed from {last} at step {start}", flush=True)
    elif os.path.exists(os.path.join(a.out, "log.jsonl")):
        aside = os.path.join(a.out, f"log.jsonl.before_restart_{int(time.time())}")
        os.replace(os.path.join(a.out, "log.jsonl"), aside)
        print(f"no last.pt: restarting from scratch, previous log kept as {aside}", flush=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    print(f"arm {a.arm}  trainable params {sum(p.numel() for p in params) / 1e6:.3f}M  val {len(val_items)}", flush=True)

    def save(step, name="last.pt"):
        tmp = os.path.join(a.out, name + ".tmp")
        torch.save({"model": state(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "best": best, "rng": rng, "args": vars(a)}, tmp)
        os.replace(tmp, os.path.join(a.out, name))

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))
    if a.fixed_episode:
        val_items = val_items[:1]
        it = iter(lambda: val_items[0][1], None)
    else:
        loader = torch.utils.data.DataLoader(L.Subjects(L.make_ds(cfg, "train"), a.steps), batch_size=None,
                                             num_workers=a.workers, collate_fn=lambda x: x,
                                             worker_init_fn=lambda w: random.seed(1000 + w + 7919 * start + a.seed),
                                             persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None)
        it = iter(loader)
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        b = next(it)
        ep_rng = np.random.default_rng(777 + val_items[0][0]) if a.fixed_episode else rng
        k = a.eval_n if a.fixed_episode else a.k
        ep = TSP.episode(b, resp_cfg, ep_rng, dev, a.n_frames, k, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        keep = {}
        fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev, head_grad=corr is None, keep=keep)
        opt.zero_grad(set_to_none=True)
        parts_all = {}
        if corr is None:
            V, _, _ = vote(fr, zf, d0, c0, zs, D)
            loss, parts = L.loss_fn(V, ep, a.heart_w)
            loss.backward()
            parts_all = {f"{k_}_it1": v for k_, v in parts.items()}
        else:
            d, c = d0, c0
            n_it = a.n_iter
            if a.n_iter_rand and (a.arm != "oracle" or a.corrector == "head"):
                lo, hi = (int(x) for x in a.n_iter_rand.split(","))
                n_it = int(rng.integers(lo, hi + 1))
            parts_all["n_it"] = n_it
            for i in range(n_it):
                V, d, c = train_step(corr, a.corrector, fr, zf, d, c, zs, D, a.arm, ep["gt"], keep)
                loss, parts = L.loss_fn(V, ep, a.heart_w)
                (loss / n_it).backward()
                d, c = d.detach(), c.detach()
                parts_all.update({f"{k_}_it{i + 1}": v for k_, v in parts.items()})
                del V, loss
        del keep
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % a.log_every == 0:
            rec = dict(step=step, **parts_all, D=D, sec=time.time() - t0, mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step == a.max_steps:
            break
        if not a.no_val and (step % a.val_every == 0 or step == a.steps):
            m, rows = evaluate(trunk, head, corr, val_items, resp_cfg, dev, a)
            m.update(step=step, val=True, sec=time.time() - t0)
            print(json.dumps(m), flush=True)
            log.write(json.dumps(m) + "\n"); log.flush()
            json.dump(rows, open(os.path.join(a.out, f"val_rows_{step}.json"), "w"))
            key = f"psnr_it{0 if corr is None else a.n_iter}"
            if m[key] > best:
                best = m[key]
                torch.save({"model": state(), "step": step}, os.path.join(a.out, "best.pt.tmp"))
                os.replace(os.path.join(a.out, "best.pt.tmp"), os.path.join(a.out, "best.pt"))
            save(step)
        elif step % a.ckpt_every == 0 or stop["flag"]:
            save(step)
        if stop["flag"]:
            print(f"SIGUSR1: saved at step {step}, exiting for requeue", flush=True)
            raise SystemExit(0)


if __name__ == "__main__":
    main()
