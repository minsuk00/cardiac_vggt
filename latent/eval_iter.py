#!/usr/bin/env python
"""Goal Step 5 eval of one iterative-corrector arm (docs/141): latent/eval_vote.py's test / val / finalize, with the
model = frozen R + the arm's checkpoint, run for --passes corrector passes. Only N=60 (the all-frames regime).
  iter / zero : HeadCorrector from <run>/best.pt (args.json: beta), mode = the arm, --passes iterations
  ft60        : R's trunk + the fine-tuned head (<run>/best.pt), plain vote (--passes ignored)
  base        : R itself (the reference row)
  t_<kind>_<arm>: in-trunk corrector (latent/trunk_corrector.py) from a latent/train_trunk_iter.py run
ORACLE needs the GT volume and is val-diagnostic only (latent/train_iter.py val), so it is not an eval arm here.

    python -m latent.eval_iter test --run temp/owned1/iter/full_iter --passes 5 --out <dir>
    python -m latent.eval_iter val  --run ... --passes 5 --out <dir>
    python -m latent.eval_iter finalize --out <dir>        # then run_seg + ef_score_gt as latent/vote_eval.sh
"""
import argparse
import json
import os

import torch

import latent.eval_vote as EV
import latent.head_corrector as HC
import latent.iter_corrector as IC
import latent.trunk_corrector as TC
from latent.splat_v0 import GRID, vote
from latent.train_iter import BASE_R, load_base
from vggt.utils.checkpoint_stage import stage_checkpoint_to_local


def load(run, passes, dev):
    trunk, head, cfg = load_base(BASE_R, dev)
    head.eval()
    arm = "base"
    if run:
        args = json.load(open(os.path.join(run, "args.json")))
        arm = args["arm"]
        sd = torch.load(stage_checkpoint_to_local(os.path.join(run, "best.pt")), map_location=dev, weights_only=False)["model"]
    trunk_arm = bool(run) and "lr_net" in args             # latent/train_trunk_iter.py run (docs/141 §6)
    assert arm in ("base", "iter", "zero", "ft60") or (trunk_arm and arm in ("ft", "self")), f"arm {arm} is not an eval arm"
    corr = None
    if trunk_arm:
        TC.BETA = args.get("beta", TC.BETA)                # dres / dcres step size (docs/142 §15)
        tc = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=args["kind"]).to(dev).eval()
        tc.load_state_dict(sd)

        @torch.no_grad()
        def pred_t(images, z_idx, is_ref, z_plane, frames):
            D, K = frames.shape[:2]
            zf = z_plane.repeat_interleave(K)
            zs = float(1.0 / (z_plane[1] - z_plane[0]))
            fr = frames.reshape(D * K, GRID, GRID)
            _, d, c = TC.iterate(tc, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, passes, arm)
            V, _, cov = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)
            return V, cov

        return pred_t, cfg, f"t_{args['kind']}_{arm}"
    if arm == "ft60":
        head.load_state_dict(sd)
    elif arm in ("iter", "zero"):
        assert args.get("corrector") == "head", "only the head corrector (v2) is evaluated"
        corr = HC.HeadCorrector(head, beta=args["beta"]).to(dev).eval()
        corr.load_state_dict(sd)

    @torch.no_grad()
    def pred(images, z_idx, is_ref, z_plane, frames):
        D, K = frames.shape[:2]
        zf = z_plane.repeat_interleave(K)
        zs = float(1.0 / (z_plane[1] - z_plane[0]))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = trunk(images, z_idx, is_ref, zf, z_plane, K)
            d, c = head(outs, images)
        fr = frames.reshape(D * K, GRID, GRID)
        if corr is not None:
            _, d, c = HC.iterate(corr, outs, images, fr, zf, d, c, zs, D, int(is_ref.nonzero()[0, 0]), passes, arm)
        del outs
        V, _, cov = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)
        return V, cov

    return pred, cfg, arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "val", "finalize"])
    ap.add_argument("--run", default="", help="train_iter output dir ('' = R itself)")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--max-targets", type=int, default=0, help="SMOKE only: first n targets (0 = all 60)")
    a = ap.parse_args()
    EV.NS, a.ref_clean = (60,), False                                # EV.test / EV.val read a.ref_clean
    if a.cmd == "finalize":
        return EV.finalize(a)
    dev = torch.device("cuda:0")
    pred, cfg, arm = load(a.run, a.passes, dev)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"run": a.run, "arm": arm, "passes": a.passes}, open(os.path.join(a.out, f"model_{a.cmd}.json"), "w"))
    (EV.test if a.cmd == "test" else EV.val)(a, pred, cfg, dev)


if __name__ == "__main__":
    main()
