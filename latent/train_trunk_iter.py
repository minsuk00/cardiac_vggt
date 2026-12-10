#!/usr/bin/env python
"""Train IN-TRUNK iterative feedback (latent/trunk_corrector.py, docs/141 §6) on the frozen vote arm R, N=60.

--kind (TrunkCorrector kinds): loop | inter | conf; --arm (feedback mode):
  self    GT-free feedback E (frame - FULL vote, frame included, at its landing points; docs/142; loop / inter only)
  iter    GT-free feedback E (frame - leave-one-out vote at its landing points; conf: the readout's c)
  zero    the same model / compute, feedback zeroed (the control)
  oracle  E from the GT volume (diagnostic: is the path trainable?; loop / inter only)
  ft      loop kind, one pass, no feedback: blocks 12-23 + head fine-tuned at N=60 (the capacity control);
          xref kind (T1, docs/142): the same + the zero-init frame -> reference cross-attention confidence offset;
          xref2 (T1-fix, docs/142 §9): saturation-proof XRef2, logs new_grad / off_std, aborts if its gradient dies
loop: R's blocks 0-11 once under no_grad, pass 0 = R (no grad), then n ~ U{--n-iter-rand} passes (ft: 1), each
pass's loss (volume L1 + heart_w * heart L1) backpropagated on its own, inputs detached between passes (ENS-style).
inter / conf: ONE pass with a readout + feedback before blocks TC.INTER (TrunkCorrector.interleaved); each
readout's loss backpropagated at once into the head copy, then the final's; all averaged.
Val = the stratified 30 at N=60: heart PSNR of iterates 0..--eval-iters; best.pt at iterate --n-iter (ft: 1).
Resumes from <out>/last.pt (SIGUSR1 -> save + exit, requeue-safe). --max-steps / --no-val for timing probes.

    python -m latent.train_trunk_iter --arm iter --out temp/owned1/iter2/t_iter [--steps 4000]
"""
import argparse
import json
import os
import random
import signal
import time

import numpy as np
import torch

import latent.iter_corrector as IC
import latent.train_splat as TSP
import latent.trunk_corrector as TC
from latent import train as L
from latent.splat_v0 import vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, load_base

ARM_KEYS = ("arm", "kind", "base", "steps", "lr", "lr_net", "n_iter", "n_iter_rand", "k", "n_frames", "heart_w", "seed",
            "oracle_noise", "beta")


def inputs(b, ep, dev):
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    return images, z_idx, is_ref, z_plane, frames.reshape(D * K, *frames.shape[2:]), z_plane.repeat_interleave(K), K, \
        float(1.0 / (z_plane[1] - z_plane[0]))


@torch.no_grad()
def evaluate(trunk, head, corr, items, resp_cfg, dev, a):
    corr.eval()
    rows = []
    for vi, b in items:
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, a.n_frames, a.eval_n, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        images, z_idx, is_ref, z_plane, fr, zf, K, zs = inputs(b, ep, dev)
        Vs, d, c = TC.iterate(corr, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, a.eval_iters, a.arm, ep["gt"])
        _, _, cov = vote(fr, zf, d, c, zs, z_plane.shape[0], chunk=IC.VOTE_CHUNK)
        m = ep["heart"]
        r = {f"psnr_it{k}": L.heart_psnr(V, ep["gt"], m) for k, V in enumerate(Vs)}
        r.update(subject=vi, hole_heart=float((cov[m] < 0.5).float().mean()))
        rows.append(r)
    corr.train()
    out = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "subject"}
    out["n"] = len(rows)
    return out, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["self", "iter", "zero", "oracle", "ft"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE_R)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3, help="lr of the new (zero-init) feedback parameters")
    ap.add_argument("--lr-net", type=float, default=1e-5, help="lr of the copied blocks 12-23 and head")
    ap.add_argument("--kind", choices=TC.KINDS, default="loop", help="loop | inter | conf (module doc)")
    ap.add_argument("--n-iter", type=int, default=3, help="best.pt is chosen at this iterate (ft: 1)")
    ap.add_argument("--n-iter-rand", default="1,3", help="'lo,hi': passes per step ~ U{lo..hi} (ft: 1)")
    ap.add_argument("--k", type=int, default=60, help="frames per plane in training")
    ap.add_argument("--max-d", type=int, default=0, help="memory fallback: skip training episodes with D > this")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--heart-w", type=float, default=0.5)
    ap.add_argument("--eval-n", type=int, default=60)
    ap.add_argument("--eval-iters", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--n-per-source", type=int, default=6)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing probes)")
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--oracle-noise", type=float, default=0.0, help="oracle arm: smooth noise std on E (graded oracle)")
    ap.add_argument("--snap", type=int, nargs="*", default=[], help="also save model-only step<N>.pt at these val steps")
    ap.add_argument("--beta", type=float, default=TC.BETA, help="dres kind: ENS step size")
    a = ap.parse_args(argv)
    assert a.oracle_noise == 0 or a.arm == "oracle", "--oracle-noise needs --arm oracle"
    assert a.kind not in ("dres", "dcres") or a.arm in ("self", "zero", "oracle"), "dres: --arm self | zero | oracle"
    TC.ORACLE_NOISE, TC.BETA = a.oracle_noise, a.beta
    xr = a.kind in ("xref", "xref2")
    assert not xr or a.arm == "ft", "xref (T1) has no feedback: --arm ft"
    if a.arm == "ft":
        a.n_iter, a.n_iter_rand = 1, "1,1"
    one_pass = a.kind in ("inter", "conf")
    if one_pass:                                       # val iterates: R, the readouts, the final (best.pt on the final)
        assert a.arm in (("iter", "zero") if a.kind == "conf" else ("self", "iter", "zero", "oracle")), (a.kind, a.arm)
        a.n_iter, a.eval_iters = len(TC.INTER) + 1, max(a.eval_iters, len(TC.INTER) + 1)
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last.pt")
    dev = torch.device("cuda:0")
    torch.manual_seed(a.seed); random.seed(a.seed)
    trunk, head, cfg = load_base(a.base, dev)
    head.requires_grad_(False); head.eval()
    corr = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=a.kind).to(dev).train()
    inj = corr.new_parameters()
    net = [p for p in list(corr.upper.parameters()) + list(corr.head.parameters()) if all(p is not q for q in inj)]
    groups = [{"params": net, "lr": a.lr_net}] + ([{"params": inj, "lr": a.lr}] if a.arm != "ft" or xr else [])
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.steps, pct_start=0.05)
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    vds = L.make_ds(cfg, "val")
    vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
    val_items = [(i, vsub[i]) for i in stratified_indices(vds, a.n_per_source)]
    rng = np.random.default_rng(a.seed)
    start, best = 0, -1e9
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        diff = {k: (ck["args"].get(k), v) for k, v in vars(a).items() if k in ARM_KEYS and ck["args"].get(k) != v}
        if diff:
            raise SystemExit(f"resume config differs from {last}: {diff}")
        corr.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, rng = ck["step"], ck["best"], ck["rng"]
        print(f"resumed from {last} at step {start}", flush=True)
    elif os.path.exists(os.path.join(a.out, "log.jsonl")):
        aside = os.path.join(a.out, f"log.jsonl.before_restart_{int(time.time())}")
        os.replace(os.path.join(a.out, "log.jsonl"), aside)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    print(f"arm {a.arm}  trainable {sum(p.numel() for p in params) / 1e6:.1f}M (new {sum(p.numel() for p in inj) / 1e6:.4f}M)"
          f"  val {len(val_items)}", flush=True)

    def save(step, name="last.pt"):
        tmp = os.path.join(a.out, name + ".tmp")
        torch.save({"model": corr.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "best": best, "rng": rng, "args": vars(a)}, tmp)
        os.replace(tmp, os.path.join(a.out, name))

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))
    loader = torch.utils.data.DataLoader(L.Subjects(L.make_ds(cfg, "train"), 10 ** 6), batch_size=None,
                                         num_workers=a.workers, collate_fn=lambda x: x,
                                         worker_init_fn=lambda w: random.seed(1000 + w + 7919 * start + a.seed),
                                         persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None)
    it = iter(loader)
    lo, hi = (int(x) for x in a.n_iter_rand.split(","))
    t0 = time.time()
    step = start
    dead = 0                                           # xref2 liveness (docs/142 §9): consecutive logged zero-grad steps
    while step < a.steps:
        b = next(it)
        ep = TSP.episode(b, resp_cfg, rng, dev, a.n_frames, a.k, "seq")
        if ep["heart"] is None or not ep["heart"].any() or (a.max_d and ep["gt"].shape[0] > a.max_d):
            continue
        step += 1
        images, z_idx, is_ref, z_plane, fr, zf, K, zs = inputs(b, ep, dev)
        D = z_plane.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, K)
            if not one_pass:
                d, c = TC.r_rest(trunk, head, st, images)
        opt.zero_grad(set_to_none=True)
        n_it = 0 if one_pass else int(rng.integers(lo, hi + 1))
        parts_all = {"n_it": n_it}
        if one_pass:          # one pass; each readout's loss backpropagated at once (head only), then the final's
            n_out, n_done = len(TC.INTER) + 1, [0]

            def pass_loss(d, c):
                with torch.autocast("cuda", enabled=False):
                    l_, parts = L.loss_fn(vote(fr, zf, d, c, zs, D)[0], ep, a.heart_w)
                (l_ / n_out).backward()
                n_done[0] += 1
                parts_all.update({f"{k_}_it{n_done[0]}": v for k_, v in parts.items()})

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d, c = corr.interleaved(st, images, fr, zf, zs, D, a.arm, ep["gt"], readout_loss=pass_loss)[-1]
            pass_loss(d, c)
            del d, c
        for i in range(n_it):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d, c = corr.step(st, images, fr, zf, d, c, zs, D, a.arm, ep["gt"])
            V, _, _ = vote(fr, zf, d, c, zs, D)
            loss, parts = L.loss_fn(V, ep, a.heart_w)
            (loss / n_it).backward()
            d, c = d.detach(), c.detach()
            parts_all.update({f"{k_}_it{i + 1}": v for k_, v in parts.items()})
            del V, loss
        del st
        new_g = float(torch.cat([p.grad.flatten() for p in inj if p.grad is not None] or [torch.zeros(1, device=dev)]).norm())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % a.log_every == 0 or step == a.max_steps:
            rec = dict(step=step, **parts_all, D=D, sec=time.time() - t0, mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                       new_w=corr.new_w(), new_grad=new_g)
            if a.kind in ("dres", "dcres"):
                rec["delta_mm"] = corr.last_delta * float(IC.MM_PER_NORM[0])      # last pass's mean |delta|, x-axis mm
            if a.kind == "dcres":
                rec["dc"] = corr.last_dc                                          # last pass's mean |c_copy - c_R|
            if a.kind == "xref2":
                rec["off_std"] = corr.xref.last_off_std
                dead = dead + 1 if new_g == 0.0 else 0
                if dead >= 5:
                    raise SystemExit(f"xref2 dead: new-parameter gradient 0 at 5 consecutive logged steps (step {step})")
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
            key = f"psnr_it{min(a.n_iter, a.eval_iters)}"
            if m[key] > best:
                best = m[key]
                torch.save({"model": corr.state_dict(), "step": step}, os.path.join(a.out, "best.pt.tmp"))
                os.replace(os.path.join(a.out, "best.pt.tmp"), os.path.join(a.out, "best.pt"))
            if step in a.snap:
                torch.save({"model": corr.state_dict(), "step": step}, os.path.join(a.out, f"step{step}.pt"))
            save(step)
        elif step % a.ckpt_every == 0 or stop["flag"]:
            save(step)
        if stop["flag"]:
            print(f"SIGUSR1: saved at step {step}, exiting for requeue", flush=True)
            raise SystemExit(0)


if __name__ == "__main__":
    main()
