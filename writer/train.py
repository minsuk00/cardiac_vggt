#!/usr/bin/env python
"""Train the multi-frame writer on a FROZEN CardioStitch trunk (docs/134).

Per step: one training subject -> 60-frame episode (writer/data.py) -> anchors (one right-phase frame
per plane) through the frozen trunk + DPT exactly as run_vggt does -> every plane's K candidate frames
(anchor + K-1 others) through the frozen DINO patch embed -> Writer -> softmax splat of all candidate
pixels (weight e^score, per-plane shift) -> L1 (+ heart-ROI L1) vs the unbreathed GT + a smoothness term
on the residual warp. Only the Writer trains.

Val (fixed seeded episodes from the val split): heart PSNR of the writer volume vs the anchors-only
volume (same splat, candidate 0 only), hole fraction, and the share of heart splat weight carried by
non-anchor frames.

    python -m writer.train --out scratch/writer/runs/<name> [--duplicate] [--depth 4] [--steps 6000]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "engine"), os.path.join(ROOT, "evaluation")]
import run_vggt as rv                                                             # noqa: E402
from frame_selector.model import VGGT_CKPT, FrozenPatchEmbed                      # noqa: E402
from frame_selector.train import make_ds                                         # noqa: E402
from inference.load_run import load_model_from_run                               # noqa: E402
from training.data.gpu_aug import _resize_to_model_res                           # noqa: E402
from vggt.utils.splat import resize_field, splat_to_volume                       # noqa: E402
from writer import data as wd                                                    # noqa: E402
from writer.model import Writer                                                  # noqa: E402

GRID = 256
W_FLOOR = 1e-4      # keeps every gated pixel above the splat's 1e-6 epsilon after the e^s weighting


class Subjects(torch.utils.data.Dataset):
    """CPU side: one full `get_data` sample per item (random subject; subject i when seeded)."""

    def __init__(self, ds, n, seeded=False):
        self.ds, self.n, self.seeded = ds, n, seeded

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = i % len(self.ds.subjects) if self.seeded else random.randrange(len(self.ds.subjects))
        b = self.ds.get_data(seq_index=s, img_per_seq=self.ds.num_slices)
        b.pop("images", None); b.pop("images_splat", None)
        return b


def collate(b, dev):
    """`run_vggt.build_batch`'s stand-in collate (batch size 1), minus the extra get_data call."""
    dt = {"timesteps": torch.int64, "slice_indices": torch.float32}
    out = {}
    for k, v in b.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)[None].to(dev)
        elif torch.is_tensor(v):
            out[k] = v[None].to(dev)
        elif isinstance(v, list) and v and isinstance(v[0], np.ndarray):
            out[k] = torch.from_numpy(np.stack(v))[None].to(dev)
        elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
            out[k] = torch.tensor(v, dtype=dt.get(k, torch.float32))[None].to(dev)
        else:
            out[k] = v
    return out


def splat(pos, inten, w, D, z_scale):
    return splat_to_volume(pos.reshape(1, -1, 3), inten.reshape(1, -1), (D, GRID, GRID), z_scale,
                           weight=w.reshape(1, -1))


def rigid_part(delta, gate):
    """Per-plane rigid component of a Δ field: median over gated pixels, per axis.
    delta (D, H, W, 3), gate (D, H, W) -> (D, 1, 1, 3)."""
    out = []
    for d, g in zip(delta, gate):
        v = d[g > 0]
        out.append(v.median(0).values if v.numel() else torch.zeros(3, device=d.device))
    return torch.stack(out)[:, None, None]


def run_writer(vggt, emb, writer, b, ep, dev, train=True, base="identity", extra_shift=None):
    """-> dict(V, C, V0, C0, res, score, share).
    base: where a non-anchor candidate starts before the writer's warp —
      "anchor"   its plane's anchor position (scanner + Δ_anchor): inherits the ANCHOR's breathing
                 correction, which misplaces every candidate breathed differently (measured: oracle-
                 scored extra frames then LOSE 1.6-3.4 dB);
      "cardiac"  scanner + Δ_anchor - rigid(Δ_anchor): the anchor's cardiac warp without its rigid
                 (breathing) part — right as-is for a rest-breathing candidate;
      "identity" scanner coords (no warp).
    The anchor itself (candidate 0) always keeps scanner + Δ_anchor.
    extra_shift: optional (D*K, 1, 1, 3) normalized offset added to candidates (oracle diagnostics)."""
    batch = collate(b, dev)
    batch["phases"] = ep["bundle"][None]                     # (1, F, D, H, W): the episode's frames
    zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
    for i, z in enumerate(zs):
        batch["timesteps"][0, i] = int(ep["anchor"][z])
    rv._extract(batch, dev)
    D, K = ep["cand"].shape
    z_scale = float(batch["z_scale"].reshape(-1)[0])
    slot = {z: i for i, z in enumerate(zs)}
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks, psi = vggt.aggregator(batch["images"], z_indices=batch["z_indices"])
        with torch.amp.autocast("cuda", enabled=False):
            delta, _ = vggt.point_head(toks, images=batch["images"], patch_start_idx=psi)
        mem = toks[-1][0, :, psi:].reshape(-1, toks[-1].shape[-1]).float()      # (S*1369, 2048)
        d256 = resize_field(delta.float(), GRID, GRID)[0]                       # (S, 256, 256, 3)
        sc = batch["scanner_coords"][0].float()
        sc256 = resize_field(sc[None], GRID, GRID)[0]                           # (S, 256, 256, 3)
        znorm = sc256[:, 0, 0, 2]                                               # (S,) physical z_norm per slot
        order = [slot[z] for z in range(D)]
        nat = ep["bundle"][torch.as_tensor(ep["cand"], device=dev), torch.arange(D, device=dev)[:, None]]
        nat = nat.float()                                                       # (D, K, 256, 256)
        anchor_pos = (sc256 + d256)[order]                                      # (D, 256, 256, 3)
        if base == "anchor":
            cand_pos = anchor_pos
        elif base == "cardiac":
            cand_pos = anchor_pos - rigid_part(d256[order], (nat[:, 0] > 1e-3).float())
        elif base == "identity":
            cand_pos = sc256[order]
        else:
            raise ValueError(base)
        is0 = torch.zeros(D, K, 1, 1, 1, device=dev); is0[:, 0] = 1
        start = (is0 * anchor_pos[:, None] + (1 - is0) * cand_pos[:, None]).reshape(D * K, GRID, GRID, 3)
        if extra_shift is not None:
            start = start + extra_shift * (1 - is0.view(D * K, 1, 1, 1))
        if "tok_all" in ep:                                                     # precomputed (selector path)
            tok = ep["tok_all"][torch.arange(D, device=dev)[:, None], torch.as_tensor(ep["cand"], device=dev)]
            tok = tok.reshape(D * K, *tok.shape[2:])
        else:
            tok = emb(_resize_to_model_res(nat.view(1, D * K, GRID, GRID), 518)[0])  # (D*K, 1369, 1024)
        zc = znorm[order].repeat_interleave(K)                                  # (D*K,)
    with torch.set_grad_enabled(train), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res, score, rigid = writer(tok, zc, mem, D, K)
    pmap = None
    if isinstance(score, tuple):                                                # patch_score writer
        score, pmap = score[0].float(), score[1].float()
    res, score, rigid = res.float(), score.float(), rigid.float()
    r256 = F.interpolate(res.permute(0, 3, 1, 2), size=(GRID, GRID), mode="bilinear",
                         align_corners=True).permute(0, 2, 3, 1)                # (D*K, 256, 256, 3)
    pos = start + r256
    inten = nat.view(D * K, GRID, GRID)
    gate = (inten > 1e-3).float()
    s = score.view(D, K)
    if pmap is None:
        w_frame = torch.exp(s - s.max(1, keepdim=True).values.detach()).view(D * K, 1, 1)
    else:
        # per-pixel score = frame score + upsampled per-patch correction; shifted by each plane's
        # max over its frames AND pixels so the best pixel of the plane has weight 1
        p256 = F.interpolate(pmap[:, None], size=(GRID, GRID), mode="bilinear", align_corners=True)[:, 0]
        sp = (score.view(D * K, 1, 1) + p256).view(D, K, GRID, GRID)
        w_frame = torch.exp(sp - sp.amax((1, 2, 3), keepdim=True).detach()).view(D * K, GRID, GRID)
    w = gate * (w_frame + W_FLOOR)
    V, C = splat(pos, inten, w, D, z_scale)
    out = {"V": V[0], "res": res, "score": score, "rigid": rigid}
    with torch.no_grad():
        a = torch.arange(D, device=dev) * K                                     # candidate 0 rows
        V0, C0 = splat(pos[a], inten[a], gate[a], D, z_scale)
        _, Cp = splat(pos, inten, gate, D, z_scale)
        nona = torch.ones(D, K, device=dev); nona[:, 0] = 0
        share, _ = splat(pos, nona.view(D * K, 1, 1).expand(-1, GRID, GRID), w, D, z_scale)
        out.update(V0=V0[0], C0=C0[0], C=Cp[0], share=share[0])
    return out


MM_PER_NORM = (0.5 * 255 * 1.4, 0.5 * 255 * 1.4, 90.0)     # normalized -> mm (x, y, z); run_vggt.MM_PER_NORM


SEL_RUN = os.path.join(ROOT, "scratch", "framesel", "runs", "B_roi_20k")


@torch.no_grad()
def selector_candidates(sel, emb, ep, k, dev):
    """Replace the episode's anchor + candidates by the docs/130 phase SELECTOR's choice (images only,
    no true phase): per plane, rank its frames against the reference frame f_ref; anchor = top-1,
    candidates = top-k. The reference plane keeps f_ref as anchor + k-1 random frames (the selector
    does not score its own plane). Also stores every frame's DINO tokens in ep["tok_all"] so
    run_writer does not embed the candidates twice."""
    from frame_selector.predict import embed_all
    from training.data.preprocess import Z_HALF_MM
    bundle = ep["bundle"]
    Fn, D = bundle.shape[:2]
    tok = ep["tok_all"] if "tok_all" in ep else embed_all(emb, bundle, dev)       # (D, F, 1369, 1024)
    ref, f_ref = ep["ref"], ep["f_ref"]
    znorm = torch.as_tensor((np.arange(D) - (D - 1) / 2.0) * ep["dz"] / Z_HALF_MM, dtype=torch.float32, device=dev)
    others = [z for z in range(D) if z != ref]
    cand_t, _ = sel.prep(tok[others], tok[ref, 0], tok[ref])
    c = sel._tokens(cand_t.flatten(0, 1))
    _, r = sel.prep(tok[others][:, :1], tok[ref, f_ref], tok[ref])
    logits = sel.score(c, len(others), Fn, r, znorm[others], float(znorm[ref])).float()   # (D-1, F)
    cand = np.empty((D, k), dtype=np.int64)
    anchor = ep["anchor"].copy()
    top = logits.topk(k, dim=1).indices.cpu().numpy()
    for i, z in enumerate(others):
        cand[z] = top[i]
        anchor[z] = top[i, 0]
    rng = np.random.default_rng(int(f_ref) + 1000 * D)
    cand[ref, 0] = f_ref
    cand[ref, 1:] = rng.choice(np.setdiff1d(np.arange(Fn), [f_ref]), size=k - 1, replace=False)
    anchor[ref] = f_ref
    ep = dict(ep, anchor=anchor, cand=cand, tok_all=tok)
    # labels for the (unused-by-default) aux losses, recomputed for the new candidates
    pos, disp = ep["pos"], ep["disp"]
    dphi = np.abs(pos[np.arange(D)[:, None], cand] - ep["target"]) % 12
    ep["dphi"] = np.minimum(dphi, 12 - dphi)
    ep["shift_mm"] = disp[np.arange(D)[:, None], cand][..., ::-1].copy()
    return ep


def losses(out, ep, heart_w, smooth_w, aux_score_w=0.0, aux_rigid_w=0.0):
    """Reconstruction L1 (+ heart ROI) + residual smoothness, plus optional AUXILIARY supervision
    from the simulation's labels (training only):
      score: per plane, cross-entropy between softmax(score) and softmax(oracle quality),
             oracle quality = -(dphi/0.5)^2 - (|dz|/2 mm)^2 (the docs/134 oracle frame score);
      rigid: L1 in mm between each non-anchor frame's rigid offset and its true breathing shift.
    Without them the reconstruction loss gives the score head ~1% of the warp head's gradient
    (measured 0.004 vs 0.45) and the non-anchor weight share stayed at ~9%."""
    gt = ep["gt"]
    err = (out["V"] - gt).abs()
    l1 = err.mean()
    lh = err[ep["heart"]].mean() if ep["heart"] is not None and ep["heart"].any() else torch.zeros_like(l1)
    r = out["res"]
    sm = ((r[:, 1:] - r[:, :-1]) ** 2).mean() + ((r[:, :, 1:] - r[:, :, :-1]) ** 2).mean()
    loss = l1 + heart_w * lh + smooth_w * sm
    parts = {"l1": float(l1), "l1_heart": float(lh), "smooth": float(sm)}
    D, K = ep["cand"].shape
    dev = l1.device
    if aux_score_w > 0:
        q = -(torch.as_tensor(ep["dphi"], device=dev, dtype=torch.float32) / 0.5) ** 2 \
            - (torch.as_tensor(np.abs(ep["shift_mm"][..., 2]), device=dev, dtype=torch.float32) / 2.0) ** 2
        ls = -(F.softmax(q, 1) * F.log_softmax(out["score"].view(D, K), 1)).sum(1).mean()
        loss = loss + aux_score_w * ls
        parts["aux_score"] = float(ls)
    if aux_rigid_w > 0:
        mm = torch.tensor(MM_PER_NORM, device=dev)
        pred = out["rigid"].view(D, K, 3)[:, 1:] * mm
        true = torch.as_tensor(ep["shift_mm"], device=dev, dtype=torch.float32)[:, 1:]
        lr_ = (pred - true).abs().mean()
        loss = loss + aux_rigid_w * lr_ / 10.0
        parts["aux_rigid_mm"] = float(lr_)
    return loss, parts


def heart_psnr(V, gt, m):
    mse = ((V.clamp(min=0) - gt) ** 2)[m].mean()
    return float(10 * torch.log10(1.0 / mse.clamp(min=1e-10)))


@torch.no_grad()
def evaluate(vggt, emb, writer, items, resp_cfg, dev, a, sel=None):
    writer.eval()
    rows = []
    for i, b in enumerate(items):
        ep = wd.make_episode(b, resp_cfg, np.random.default_rng(777 + i), dev, a.n_frames, a.k, a.duplicate)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        if sel is not None:
            ep = selector_candidates(sel, emb, ep, a.k, dev)
            if a.duplicate:
                ep["cand"][:, 1:] = ep["cand"][:, :1]
        out = run_writer(vggt, emb, writer, b, ep, dev, train=False)
        m = ep["heart"]
        rows.append({"psnr": heart_psnr(out["V"], ep["gt"], m), "psnr_anchor": heart_psnr(out["V0"], ep["gt"], m),
                     "hole": float((out["C"][m] < 0.5).float().mean()),
                     "hole_anchor": float((out["C0"][m] < 0.5).float().mean()),
                     "share": float(out["share"][m].mean())})
    writer.train()
    r = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    r["gain"] = float(np.mean([x["psnr"] - x["psnr_anchor"] for x in rows]))
    r["win_frac"] = float(np.mean([x["psnr"] > x["psnr_anchor"] for x in rows]))
    r["n"] = len(rows)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--k", type=int, default=16, help="candidate frames per plane (anchor + k-1)")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--duplicate", action="store_true", help="CONTROL: candidates are copies of the anchor")
    ap.add_argument("--patch-score", action="store_true", help="per-patch score map on top of the frame score")
    ap.add_argument("--cand-source", choices=["phase", "selector"], default="phase",
                    help="phase: anchor = random right-phase frame, candidates = 8 nearest-phase (TRUE phase) + "
                         "random (leaks phase into val); selector: anchor + candidates = docs/130 selector top-k "
                         "(images only, same at train, val and test)")
    ap.add_argument("--heart-w", type=float, default=0.5)
    ap.add_argument("--smooth-w", type=float, default=100.0)
    ap.add_argument("--aux-score-w", type=float, default=0.1, help="aux CE of scores vs oracle frame quality")
    ap.add_argument("--aux-rigid-w", type=float, default=1.0, help="aux L1 of rigid offset vs true breathing")
    ap.add_argument("--aux-anneal-steps", type=int, default=0,
                    help="if >0, both aux weights decay linearly to 0 over this many steps. Without it the aux "
                         "terms were ~93%% of the loss at step 500 and val gain fell +1.89 -> -0.08 dB")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overfit-one", action="store_true", help="train AND validate on val subject 0 only")
    ap.add_argument("--fixed-episode", action="store_true",
                    help="with --overfit-one: the SAME episode every step (pure memorization sanity check)")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "log.jsonl")):
        raise SystemExit(f"{a.out} already has a run; pick a new --out")
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(0); random.seed(0)
    vggt, cfg = load_model_from_run(os.path.join(ROOT, VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    emb = FrozenPatchEmbed(vggt).to(dev)
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    val_ds = make_ds(cfg, "val")
    vs = Subjects(val_ds, a.n_val, seeded=True)
    if a.overfit_one:
        one = vs[0]
        val_items, train_iter = [one], iter(lambda: one, None)
    else:
        val_items = [vs[i] for i in range(a.n_val)]
        train_ds = make_ds(cfg, "train")
        loader = torch.utils.data.DataLoader(Subjects(train_ds, a.steps), batch_size=None, num_workers=a.workers,
                                             collate_fn=lambda x: x, worker_init_fn=lambda w: random.seed(1000 + w),
                                             persistent_workers=True, prefetch_factor=2)
        train_iter = iter(loader)
    sel = None
    if a.cand_source == "selector":
        from frame_selector.predict import load_selector
        sel = load_selector(SEL_RUN, dev)
    writer = Writer(dim=a.dim, depth=a.depth, patch_score=a.patch_score).to(dev)
    opt = torch.optim.AdamW(writer.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    rng = np.random.default_rng(0)
    m0 = evaluate(vggt, emb, writer, val_items, resp_cfg, dev, a, sel)
    m0.update(step=0); print(json.dumps(m0), flush=True); log.write(json.dumps(m0) + "\n"); log.flush()
    best, t0 = -1e9, time.time()
    for step in range(1, a.steps + 1):
        b = next(train_iter)
        ep_rng = np.random.default_rng(777) if a.fixed_episode else rng       # 777 = val episode 0's seed
        ep = wd.make_episode(b, resp_cfg, ep_rng, dev, a.n_frames, a.k, a.duplicate)
        if sel is not None:
            ep = selector_candidates(sel, emb, ep, a.k, dev)
            if a.duplicate:                       # CONTROL: every candidate = a copy of the plane's anchor
                ep["cand"][:, 1:] = ep["cand"][:, :1]
        out = run_writer(vggt, emb, writer, b, ep, dev, train=True)
        f = max(0.0, 1.0 - step / a.aux_anneal_steps) if a.aux_anneal_steps > 0 else 1.0
        loss, parts = losses(out, ep, a.heart_w, a.smooth_w, f * a.aux_score_w, f * a.aux_rigid_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 25 == 0:
            print(f"step {step} loss {float(loss):.4f} {parts} {time.time() - t0:.0f}s "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            m = evaluate(vggt, emb, writer, val_items, resp_cfg, dev, a, sel)
            m.update(step=step, train_loss=float(loss), sec=time.time() - t0)
            print(json.dumps(m), flush=True)
            log.write(json.dumps(m) + "\n"); log.flush()
            ck = {"model": writer.state_dict(), "args": vars(a), "step": step}
            torch.save(ck, os.path.join(a.out, "last.pt"))
            if m["gain"] > best:
                best = m["gain"]
                torch.save(ck, os.path.join(a.out, "best.pt"))


if __name__ == "__main__":
    main()
