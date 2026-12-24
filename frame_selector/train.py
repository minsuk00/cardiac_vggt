#!/usr/bin/env python
"""Train the per-slice frame selector (docs/130). No CardioStitch in the loop.

Train = pooled_curated [train] (628), model selection = [val] (v3: 84, v2: 90; fixed seeded episodes).
Episodes = gated cine + continuous frame-wise breathing, generated on the fly on the GPU
(frame_selector/data.py). Features = CardioStitch's own frozen patch embedding at 518.

    python -m frame_selector.train --out scratch/framesel/runs/B_roi_20k --roi-weight 1.0   # B+ (best)
    python -m frame_selector.train --out scratch/framesel/runs/B                            # plain B
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from frame_selector import data as fd
from frame_selector.model import VGGT_CKPT, FrameSelector, FrozenPatchEmbed, selector_loss
from inference.load_run import load_model_from_run, mri_dataset_kwargs
from training.data.datasets.mri_dataset import MRIDataset


def make_ds(cfg, split, split_file=""):
    """split_file '' = the live split (default.yaml's)."""
    kw = dict(mri_dataset_kwargs(cfg, "train"))
    for k in ("_target_", "split", "ef_val_sweep"):
        kw.pop(k, None)
    kw["defer_input_images"] = True
    # The live split, not the VGGT ckpt's own (v2), unless the caller names one (docs/147 §15).
    kw["split_file"] = split_file or OmegaConf.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                   "training", "config", "default.yaml")).split_file
    common = OmegaConf.create({"img_size": 518, "patch_size": 14, "rescale": True,
                               "rescale_aug": False, "landscape_check": False,
                               "augs": {"scales": [1.0, 1.0]}})
    return MRIDataset(common, kw.pop("data_root"), split=split, **kw)


class Subjects(torch.utils.data.Dataset):
    """CPU side: one cached cine per item (random subject, or subject i when seeded for val)."""

    def __init__(self, ds, n, seeded=False):
        self.ds, self.n, self.seeded = ds, n, seeded

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = i % len(self.ds.subjects) if self.seeded else random.randrange(len(self.ds.subjects))
        b = self.ds.get_data(seq_index=s, img_per_seq=self.ds.num_slices)
        keep = ("phases", "dz_mm", "slice_indices", "z_indices", "heart_roi_canonical")
        return {k: b.get(k) for k in keep}


def attn_heart(sel, ep, thr=0.3):
    """Heart-ROI attention term from the attention-pooling weights of the last forward.
    Returns (loss = mean -log(attention mass on heart tokens), mean mass) over pooled frames whose
    ROI is non-empty, or (None, None) without an ROI."""
    if ep.get("roi_tok") is None:
        return None, None
    m = ep["roi_tok"][1:].flatten(0, 1)                           # candidates (P*F, 37, 37) heart fraction
    if sel.pool > 1:                                              # tokens are pooled 37 -> 19 first
        m = F.avg_pool2d(m[:, None], sel.pool, ceil_mode=True)[:, 0]
    m = (m.flatten(1) > thr).float()
    keep = m.sum(1) > 0
    if not keep.any():
        return None, None
    mass = (sel.cpool.last_w[keep] * m[keep]).sum(1)
    return -torch.log(mass + 1e-6).mean(), float(mass.detach().mean())


def forward(sel, emb, ep, dev):
    P, Fn = ep["cand_img"].shape[:2]
    Fr = ep["ref_plane_img"].shape[0]
    tok = emb(torch.cat([ep["ref_plane_img"], ep["cand_img"].flatten(0, 1)]))
    ref_plane, cand = tok[:Fr], tok[Fr:].view(P, Fn, *tok.shape[1:])
    logits = sel(cand, ref_plane[ep["ref_idx"]],
                 torch.as_tensor(ep["cand_z"], dtype=torch.float32, device=dev), float(ep["ref_z"]),
                 ref_plane_tok=ref_plane)
    dist = torch.as_tensor(ep["label_dist"], dtype=torch.float32, device=dev)
    return logits, dist


@torch.no_grad()
def evaluate(sel, emb, val_items, resp_cfg, dev, sigma, n_planes=4):
    """Phase error of the argmax frame on fixed val episodes (seed per subject)."""
    sel.eval()
    err, rnd, losses, heart = [], [], [], []
    for i, it in enumerate(val_items):
        ep = fd.make_episode(it, resp_cfg, np.random.default_rng(12345 + i), dev, n_planes=n_planes)
        logits, dist = forward(sel, emb, ep, dev)
        _, hm = attn_heart(sel, ep)
        if hm is not None:
            heart.append(hm)
        d = dist.cpu().numpy()
        err += d[np.arange(d.shape[0]), logits.argmax(-1).cpu().numpy()].tolist()
        rnd += d.mean(-1).tolist()                    # expected error of a random frame
        losses.append(float(selector_loss(logits, dist, sigma)))
    sel.train()
    e = np.array(err)
    return {"err": float(e.mean()), "exact": float((e == 0).mean()), "le1": float((e <= 1).mean()),
            "random": float(np.mean(rnd)), "loss": float(np.mean(losses)),
            "attn_heart_mass": float(np.mean(heart)) if heart else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--sigma", type=float, default=0.5, help="soft-label width, in cardiac phases")
    ap.add_argument("--n-planes", type=int, default=3, help="candidate planes per episode")
    ap.add_argument("--accum", type=int, default=4, help="episodes per optimizer step")
    ap.add_argument("--roi-weight", type=float, default=0.0,
                    help="weight of the heart-ROI attention loss -log(attention mass on heart tokens); "
                         "training only. 0 = plain B, 1.0 = B+ (the best run, docs/130)")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=75)   # = split v5 val size (v2: 90, v3: 84); more would repeat subjects
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(0)

    vggt, cfg = load_model_from_run(VGGT_CKPT, device=dev)
    emb = FrozenPatchEmbed(vggt).to(dev)
    del vggt
    torch.cuda.empty_cache()
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])

    train_ds, val_ds = make_ds(cfg, "train"), make_ds(cfg, "val")
    print(f"train {len(train_ds.subjects)}  val {len(val_ds.subjects)}", flush=True)
    loader = torch.utils.data.DataLoader(Subjects(train_ds, args.steps * args.accum), batch_size=None,
                                         num_workers=args.workers, collate_fn=lambda x: x,
                                         worker_init_fn=lambda w: random.seed(1000 + w),
                                         persistent_workers=True, prefetch_factor=4)
    vs = Subjects(val_ds, args.n_val, seeded=True)
    val_items = [vs[i] for i in range(args.n_val)]

    sel = FrameSelector().to(dev)
    opt = torch.optim.AdamW(sel.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps,
                                                pct_start=max(0.05, 2 / args.steps))
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    rng = np.random.default_rng(0)
    best, t0, it = 1e9, time.time(), iter(loader)
    for step in range(1, args.steps + 1):
        tot = 0.0
        for _ in range(args.accum):
            ep = fd.make_episode(next(it), resp_cfg, rng, dev, n_planes=args.n_planes)
            logits, dist = forward(sel, emb, ep, dev)
            loss = selector_loss(logits, dist, args.sigma)
            if args.roi_weight > 0:
                la, _ = attn_heart(sel, ep)
                if la is not None:
                    loss = loss + args.roi_weight * la
            loss = loss / args.accum
            loss.backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(sel.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        if step % 50 == 0:
            print(f"step {step} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
        if step % args.val_every == 0 or step == args.steps:
            m = evaluate(sel, emb, val_items, resp_cfg, dev, args.sigma)
            m.update(step=step, train_loss=tot, sec=time.time() - t0)
            print(json.dumps(m), flush=True)
            log.write(json.dumps(m) + "\n"); log.flush()
            ck = {"model": sel.state_dict(), "args": vars(args), "step": step}
            torch.save(ck, os.path.join(args.out, "last.pt"))
            torch.save(ck, os.path.join(args.out, f"step{step:06d}.pt"))   # every val, ~8 MB each
            if m["err"] < best:
                best = m["err"]
                torch.save(ck, os.path.join(args.out, "best.pt"))


if __name__ == "__main__":
    main()
