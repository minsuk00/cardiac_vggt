#!/usr/bin/env python
"""docs/143 item 1: eval-only probes of a trained vote model (default arm R) on the source-stratified 30 val
subjects (train_splat.evaluate, consecutive windows), at N = 12 and 60. Variants:
  base             the model as trained
  gate<a>-<b>      read gates of blocks a..b set to 0 (the latent -> frame read of those blocks removed)
  noref            no frame carries the reference marker (is_ref all False)
  tau<t>           vote weight softmax(c / t) instead of softmax(c)
Nothing is trained; the weights are restored after each variant. One JSON per variant in --out.

    python -m latent.probe_vote --ckpt temp/owned1/vote/R_v2/best.pt --out temp/owned1/round4/probe
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import torch

from latent import train as L
import latent.train_splat as TSP
from latent.eval_vote import load_model
from latent.strat_val import stratified_indices

GROUPS = ((0, 5), (6, 11), (12, 17), (18, 23), (0, 23))
TAUS = (0.5, 0.75, 1.5, 2.0)


def variants():
    return (["base"] + [f"gate{a}-{b}" for a, b in GROUPS] + ["noref"] + [f"tau{t:g}" for t in TAUS])


def apply(name, trunk, head):
    """Set up variant `name`; returns an undo callable."""
    if name.startswith("gate"):
        a, b = (int(x) for x in name[4:].split("-"))
        saved = trunk.gate.data.clone()
        trunk.gate.data[a:b + 1] = 0
        return lambda: trunk.gate.data.copy_(saved)
    if name == "noref":
        orig = TSP.inputs

        def no_ref(b, ep, dev, phase="off"):
            images, z_idx, is_ref, z_plane, frames = orig(b, ep, dev, phase)
            return images, z_idx, torch.zeros_like(is_ref), z_plane, frames
        TSP.inputs = no_ref
        return lambda: setattr(TSP, "inputs", orig)
    if name.startswith("tau"):
        t = float(name[3:])
        orig = head.forward

        def fwd(outs, images, chunk=8):
            d, logc = orig(outs, images, chunk)
            return d, logc / t
        head.forward = fwd
        return lambda: delattr(head, "forward")              # back to the class method
    assert name == "base", name
    return lambda: None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="temp/owned1/vote/R_v2/best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", default="12,60")
    ap.add_argument("--only", default="", help="comma list of variant names (default: all)")
    ap.add_argument("--n-per-source", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    _, cfg, kind, trunk, head = load_model(a.ckpt, dev)
    assert kind == "vote", kind
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    vds = L.make_ds(cfg, "val")
    vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
    items = [(i, vsub[i]) for i in stratified_indices(vds, a.n_per_source)]
    ev = SimpleNamespace(n_frames=60, eval_n=12, gtae=False, ref_clean=False, phase="off")
    for name in (a.only.split(",") if a.only else variants()):
        p = os.path.join(a.out, f"{name}.json")
        if os.path.exists(p):
            print("skip", p, flush=True)
            continue
        undo = apply(name, trunk, head)
        try:
            r, t0 = {"variant": name, "ckpt": a.ckpt}, time.time()
            for n in (int(x) for x in a.ns.split(",")):
                r[f"n{n}"] = TSP.evaluate(trunk, head, items, resp_cfg, dev, ev, n)
            r["sec"] = time.time() - t0
        finally:
            undo()
        trunk.eval(); head.eval()
        json.dump(r, open(p, "w"), indent=1)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 4) for kk, vv in v.items()})
                          for k, v in r.items()}), flush=True)


if __name__ == "__main__":
    main()
