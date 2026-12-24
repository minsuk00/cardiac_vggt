#!/usr/bin/env python
"""Goal Step 5 test confirmation (docs/141): one iterative-corrector arm on the FULL test split (180 subjects x
af60 / hrv60 = 360 bundles), latent/eval_vote_full.py's protocol unchanged with the model = latent/eval_iter.load
(frozen R + the arm's checkpoint, --passes corrector passes). N=60 only, so it pairs bundle-for-bundle with R's
existing m60 rows in temp/owned1/vote_full/R (same nested windows: at N=60 every plane uses all 60 frames).

    python -m latent.eval_iter_full test --run temp/owned1/iter/full_iter --passes 5 --out <dir> --task <i>
    then manifest / run_seg / ef_score_gt / merge exactly as latent/vote_eval_full.sh
"""
import argparse
import json
import os

import torch

import latent.eval_vote_full as EVF
from latent.eval_iter import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "manifest", "merge"])
    ap.add_argument("--run", default="", help="train_iter output dir ('' = R itself)")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=EVF.DEF_ROOT)
    ap.add_argument("--task", type=int, default=0); ap.add_argument("--nparts", type=int, default=3)
    ap.add_argument("--max-targets", type=int, default=0, help="SMOKE only: first n targets (0 = all 60)")
    a = ap.parse_args()
    a.ns, a.ef = "60", "ef_cinema_acdc"
    if a.cmd != "test":
        return EVF.manifest(a) if a.cmd == "manifest" else EVF.merge(a)
    dev = torch.device("cuda:0")
    pred, cfg, arm = load(a.run, a.passes, dev)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"run": a.run, "arm": arm, "passes": a.passes, "ns": a.ns}, open(os.path.join(a.out, "model.json"), "w"))
    EVF.test(a, pred, cfg, dev)


if __name__ == "__main__":
    main()
