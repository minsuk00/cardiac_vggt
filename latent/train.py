#!/usr/bin/env python
"""E1: train a shared-latent decoder (latent/model.py) on a FROZEN CardioStitch trunk, ORACLE frames.

Question: given the right frames, can a latent + decoder produce a sharp volume? (Finding the frames
is E2's question, not this one.) Arms:
  gtae   input = the GT target-phase slice of every plane (K=1), paint decoder: capacity ceiling;
  paint  input = each plane's top-K ORACLE frames (true phase + breathing; docs/134 frame score), paint;
  copy   same input, copy decoder (softmax over the plane's K frames, real pixels).
The trunk runs K passes of one frame per plane (its training regime); the reference plane shows the
target frame f_ref in every pass. Only the decoder trains. Loss: L1 + heart_w * heart-ROI L1.

    python -m latent.train --arm paint --out temp/e1/<name> [--steps 6000] [--k 4]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "engine"), os.path.join(ROOT, "evaluation")]
import run_vggt as rv                                                             # noqa: E402
from frame_selector import data as fd                                            # noqa: E402
from frame_selector.model import VGGT_CKPT                                       # noqa: E402
from frame_selector.train import make_ds                                         # noqa: E402
from inference.load_run import load_model_from_run                               # noqa: E402
from latent.model import LatentDecoder                                           # noqa: E402
from latent.model64 import Latent64                                              # noqa: E402
from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS                          # noqa: E402
from vggt.utils.splat import resize_field                                        # noqa: E402
from writer import data as wd                                                    # noqa: E402
from writer.train import Subjects, collate, heart_psnr                           # noqa: E402
import build_af_bundle as afb                                                     # noqa: E402

T12 = 12
SIG_PHI, SIG_DZ = 0.5, 2.0          # docs/134 oracle frame score (tools/writer/oracle_probe.py)


def hrv_positions(D, n_frames, rng):
    """(D, F) FRACTIONAL cardiac positions: per plane an independent beat sequence with beat length
    ~ N(1, 0.15) (build_af_bundle's 'precedent' hrv draw), uniform stretch (pos_compress), random
    start. A regular integer rhythm would offer every plane the exact target phase at rest, so the
    oracle frame would equal the GT (measured: 60 dB) -- unlike the af60/hrv60 test bundles."""
    pos = np.empty((D, n_frames))
    for z in range(D):
        rr = afb._iid_gauss(0.15, int(n_frames * afb.DT) + 4, rng)
        times = rng.uniform(0, rr[0]) + np.arange(n_frames) * afb.DT
        pos[z] = afb.pos_compress(times, rr)[0] % T12
    return pos


def render_frac(phases, pos, disp, dz):
    """wd.render_bundle at fractional positions: blend of the two bracketing phases
    (build_af_bundle.render_phase; reslice is linear, so blend-then-reslice == reslice-then-blend)."""
    lo = np.floor(pos).astype(np.int64)
    w = torch.as_tensor((pos - lo).T, dtype=torch.float32, device=phases.device)[..., None, None]   # (F, D, 1, 1)
    return (1 - w) * wd.render_bundle(phases, lo % T12, disp, dz) + w * wd.render_bundle(phases, (lo + 1) % T12, disp, dz)


def rand_cand(D, n_frames, k, rng):
    """(D, k) frames drawn uniformly without replacement per plane -- no phase / breathing knowledge."""
    return np.stack([rng.choice(n_frames, k, replace=False) for _ in range(D)])


def oracle_episode(sample, resp_cfg, rng, dev, n_frames, k, rand=False, ref_clean=False):
    """One training subject -> 60-frame episode (HRV rhythm, frame-wise breathing as writer/data.py)
    -> per plane the top-k frames by the oracle score -(dphi/0.5)^2 - (|dz|/2mm)^2; rand=True: k frames
    uniformly at random instead (the oracle top-1 is still returned as 'oracle1', for reference only).
    Either way the reference plane shows its target-phase frame f_ref (CardioStitch reference slot).
    ref_clean=True (docs/143, arm Rclean): that one frame bundle[f_ref, ref] is re-rendered with zero breathing
    displacement (a breathing-tracked reference); no RNG draw, so every other value is unchanged."""
    phases = torch.as_tensor(np.asarray(sample["phases"]), dtype=torch.float32, device=dev)
    D = phases.shape[1]
    dz = float(np.asarray(sample["dz_mm"]).reshape(-1)[0])
    ref = int(round(float(np.asarray(sample["slice_indices"][0]).reshape(-1)[0])))
    pos = hrv_positions(D, n_frames, rng)                                            # (D, F) float
    disp = fd.sample_breathing(D, n_frames, resp_cfg, rng)                           # (D, F, 3) (dz, dy, dx) mm
    bundle = render_frac(phases, pos, disp, dz)                                      # (F, D, H, W)
    f_ref = int(rng.integers(n_frames))
    if ref_clean:
        col = slice(f_ref, f_ref + 1)
        bundle[f_ref, ref] = render_frac(phases, pos[:, col], np.zeros_like(disp[:, col]), dz)[0, ref]
    target = float(pos[ref, f_ref])
    lo, w = int(np.floor(target)), target - np.floor(target)
    gt = (1 - w) * phases[lo % T12] + w * phases[(lo + 1) % T12]                    # unbreathed, at the target
    d = np.abs(pos - target) % T12
    s = -(np.minimum(d, T12 - d) / SIG_PHI) ** 2 - (np.abs(disp[..., 0]) / SIG_DZ) ** 2
    cand = np.argsort(-s, 1, kind="stable")[:, :k]
    oracle1 = cand[:, :1].copy()
    oracle1[ref] = f_ref
    if rand:
        cand = rand_cand(D, n_frames, k, rng)
    cand[ref] = f_ref
    heart = sample.get("heart_roi_canonical")
    return {"bundle": bundle, "cand": cand, "oracle1": oracle1, "ref": ref, "gt": gt, "target": target,
            "s": s,                                                                  # (D, F) oracle score (docs/143 csup)
            "heart": None if heart is None else torch.as_tensor(np.asarray(heart), device=dev).bool()}


def trunk_tokens(vggt, batch, cand, dev, grad=False, proj=None):
    """K trunk passes (pass k shows candidate k of every plane) -> (toks, frames, z_plane):
    toks: 4 x (D*K, 1369, 2048) patch tokens at the DPT depths, plane-major; frames (D, K, 256, 256)
    native pixels; z_plane (D,) physical z_norm. grad=True: the trunk is being trained.
    proj(toks_k, z_plane, frames_k) -> (D, n, C): applied per pass so the raw 2048-d tokens of all K
    passes are never stacked (N=60 would need ~28 GB); toks is then the (D*K*n, C) plane-major map."""
    zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
    D, K = cand.shape
    order = [zs.index(z) for z in range(D)]
    ph = batch["phases"][0]                                                           # (F, D, H, W)
    frames = ph[torch.as_tensor(cand, device=dev), torch.arange(D, device=dev)[:, None]].float()
    sc = resize_field(batch["scanner_coords"].float(), 256, 256)[0]
    z_plane = sc[order, 0, 0, 2]
    per = [[] for _ in DPT_INTERMEDIATE_LAYERS]
    maps = []
    for k in range(K):
        for i, z in enumerate(zs):
            batch["timesteps"][0, i] = int(cand[z, k])
        with torch.no_grad():
            rv._extract(batch, dev)
        with torch.set_grad_enabled(grad), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks, psi = vggt.aggregator(batch["images"], z_indices=batch["z_indices"])
        tk = [toks[li][0, order, psi:] for li in DPT_INTERMEDIATE_LAYERS]             # (D, 1369, 2048)
        if proj is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                maps.append(proj(tk, z_plane, frames[:, k]))
            continue
        for j in range(len(tk)):
            per[j].append(tk[j])
    if proj is not None:
        return torch.stack(maps, 1).flatten(0, 2), frames, z_plane                    # (D*K*n, C)
    toks = [torch.stack(p, 1).flatten(0, 1) for p in per]                             # (D*K, 1369, 2048)
    return toks, frames, z_plane


def forward(vggt, model, b, ep, arm, dev, train, train_trunk=False):
    batch = collate(b, dev)
    if arm == "gtae":                                       # the GT target-phase slices themselves
        batch["phases"] = ep["gt"][None, None]
        cand = np.zeros((ep["gt"].shape[0], 1), dtype=np.int64)
    else:
        batch["phases"] = ep["bundle"][None]
        cand = ep["cand"]
    K = cand.shape[1]
    if isinstance(model, Latent64):                         # project each trunk pass to the 64^2 map at once
        with torch.set_grad_enabled(train):
            kv, frames, z_plane = trunk_tokens(vggt, batch, cand, dev, grad=train and train_trunk,
                                               proj=lambda t, z, f: model.tokens(t, z, f[:, None]).view(z.shape[0], -1, model.dim))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                V, aux = model(None, z_plane, z_plane.repeat_interleave(K), frames, kv=kv)
        return V.float(), frames
    toks, frames, z_plane = trunk_tokens(vggt, batch, cand, dev, grad=train and train_trunk)
    with torch.set_grad_enabled(train), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        V, aux = model(toks, z_plane, z_plane.repeat_interleave(K), frames)
    return V.float(), frames


def loss_fn(V, ep, heart_w):
    err = (V - ep["gt"]).abs()
    l1 = err.mean()
    lh = err[ep["heart"]].mean() if ep["heart"] is not None and ep["heart"].any() else torch.zeros_like(l1)
    return l1 + heart_w * lh, {"l1": float(l1), "l1_heart": float(lh)}


@torch.no_grad()
def evaluate(vggt, model, items, resp_cfg, dev, a):
    model.eval(); vggt.aggregator.eval()
    rows = []
    for i, b in enumerate(items):
        k = a.eval_n if a.arm == "rand" else a.k
        ep = oracle_episode(b, resp_cfg, np.random.default_rng(777 + i), dev, a.n_frames, k, rand=a.arm == "rand")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        V, frames = forward(vggt, model, b, ep, a.arm, dev, False)
        m = ep["heart"]
        if i < 2:                                                   # for all-z figures (small)
            torch.save({"V": V.cpu(), "gt": ep["gt"].cpu(), "heart": m.cpu()}, os.path.join(a.out, f"val{i}.pt"))
        # frame0: rand = one random frame per plane; paint = the best oracle frame, as acquired
        r = {"psnr": heart_psnr(V, ep["gt"], m), "psnr_frame0": heart_psnr(frames[:, 0], ep["gt"], m)}
        if a.arm == "rand":                                         # oracle top-1 of all 60 (cheat ceiling)
            D = ep["gt"].shape[0]
            o1 = ep["bundle"][torch.as_tensor(ep["oracle1"][:, 0], device=dev), torch.arange(D, device=dev)]
            r["psnr_oracle1"] = heart_psnr(o1.float(), ep["gt"], m)
        rows.append(r)
    model.train(); vggt.aggregator.train(a.lr_trunk > 0)
    r = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    r["n"] = len(rows)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["gtae", "paint", "copy", "rand"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--k", type=int, default=4, help="oracle frames per plane (gtae: forced 1)")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--heart-w", type=float, default=0.5)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--lr-trunk", type=float, default=0.0,
                    help=">0: also train the trunk's aggregator (patch_embed frozen, as aggft) at this lr")
    ap.add_argument("--fine", action="store_true",
                    help="add the shallow conv-stem detail latent (model.FineLatent); paint/gtae only")
    ap.add_argument("--u64", action="store_true",
                    help="unified 64x64 latent + CNN decoder (model64.Latent64) instead of the E1 decoder")
    ap.add_argument("--window", type=int, default=4, help="--u64: xy attention window, +-cells of 4 px")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing probes)")
    ap.add_argument("--k-range", default="2,8", help="rand: K ~ U{lo..hi} random frames per plane per step")
    ap.add_argument("--eval-n", type=int, default=8, help="rand: frames per plane at val")
    ap.add_argument("--eval-ckpt", default="", help="only evaluate this ckpt at --eval-n, into --out")
    ap.add_argument("--fixed-episode", action="store_true",
                    help="SANITY: train AND validate on val episode 0 only, the same episode every step")
    a = ap.parse_args()
    assert not (a.u64 and (a.fine or a.arm == "copy")), "--u64 replaces --fine and has no copy mode"
    assert a.arm != "rand" or a.u64, "rand arm needs --u64"
    k_lo, k_hi = (int(x) for x in a.k_range.split(","))
    if a.arm == "gtae":
        a.k = 1
    if os.path.exists(os.path.join(a.out, "log.jsonl")):
        raise SystemExit(f"{a.out} already has a run; pick a new --out")
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(0); random.seed(0)
    vggt, cfg = load_model_from_run(os.path.join(ROOT, VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    if a.u64:
        model = Latent64(window=a.window, log_n=a.arm == "rand").to(dev)
    else:
        model = LatentDecoder(vggt.point_head, mode="copy" if a.arm == "copy" else "paint", fine=a.fine).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    val_items = [Subjects(make_ds(cfg, "val"), a.n_val, seeded=True)[i] for i in range(a.n_val)]
    if a.eval_ckpt:
        model.load_state_dict(torch.load(a.eval_ckpt, map_location=dev)["model"])
        t0 = time.time()
        m = evaluate(vggt, model, val_items, resp_cfg, dev, a)
        m.update(eval_n=a.eval_n, ckpt=a.eval_ckpt, sec=time.time() - t0,
                 mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        print(json.dumps(m), flush=True)
        json.dump(m, open(os.path.join(a.out, "eval.json"), "w"), indent=2)
        return
    if a.fixed_episode:
        val_items = val_items[:1]
        it = iter(lambda: val_items[0], None)
    else:
        loader = torch.utils.data.DataLoader(Subjects(make_ds(cfg, "train"), a.steps), batch_size=None,
                                             num_workers=a.workers, collate_fn=lambda x: x,
                                             worker_init_fn=lambda w: random.seed(1000 + w),
                                             persistent_workers=a.workers > 0,
                                             prefetch_factor=2 if a.workers else None)
        it = iter(loader)
    groups = [{"params": list(model.parameters()), "lr": a.lr}]
    if a.lr_trunk > 0:
        tp = [p for n, p in vggt.aggregator.named_parameters() if "patch_embed" not in n]
        for p in tp:
            p.requires_grad_(True)
        vggt.aggregator.train()                              # gradient checkpointing is on in train mode
        groups.append({"params": tp, "lr": a.lr_trunk})
    trainable = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.steps,
                                                pct_start=0.05)
    json.dump(dict(vars(a), n_params=n_par), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    print(f"params {n_par / 1e6:.1f}M", flush=True)
    rng = np.random.default_rng(0)
    best, t0 = -1e9, time.time()
    for step in range(1, a.steps + 1):
        b = next(it)
        ep_rng = np.random.default_rng(777) if a.fixed_episode else rng       # 777 = val episode 0's seed
        k = int(rng.integers(k_lo, k_hi + 1)) if a.arm == "rand" else a.k
        ep = oracle_episode(b, resp_cfg, ep_rng, dev, a.n_frames, k, rand=a.arm == "rand")
        V, _ = forward(vggt, model, b, ep, a.arm, dev, True, train_trunk=a.lr_trunk > 0)
        loss, parts = loss_fn(V, ep, a.heart_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); sched.step()
        if step % a.log_every == 0:
            rec = dict(step=step, loss=float(loss), **parts, sec=time.time() - t0,
                       mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step == a.max_steps:
            break
        if step % a.val_every == 0 or step == a.steps:
            m = evaluate(vggt, model, val_items, resp_cfg, dev, a)
            m.update(step=step, val=True, sec=time.time() - t0)
            print(json.dumps(m), flush=True)
            log.write(json.dumps(m) + "\n"); log.flush()
            ck = {"model": model.state_dict(), "args": vars(a), "step": step}
            torch.save(ck, os.path.join(a.out, "last.pt"))
            if m["psnr"] > best:
                best = m["psnr"]
                torch.save(ck, os.path.join(a.out, "best.pt"))


if __name__ == "__main__":
    main()
