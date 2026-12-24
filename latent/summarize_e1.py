#!/usr/bin/env python
"""E1 summary: per-bundle latent PSNR (latent/eval_af60.py) vs the oracle_probe arms on the SAME bundles,
targets, masks and metric (oracle_probe_v2 outputs of the writer worktree, read-only).

    python -m latent.summarize_e1 temp/e1/gtae_s6000 temp/e1/paint_s6000 temp/e1/copy_s6000
"""
import glob
import json
import os
import sys

import numpy as np

REF = "/gpfs/accounts/jjparkcv_root/jjparkcv98/minsukc/archive_worktrees_20261224/vggt-writer/temp/writer/oracle_probe_v2"
ARMS = ["N1_phrest", "NM_top4", "M_phrest", "Mm_top4"]


def main():
    for run in sys.argv[1:]:
        rows = []
        for f in sorted(glob.glob(os.path.join(run, "eval_af60", "*", "*.json"))):
            r = json.load(open(f))
            ref = os.path.join(REF, r["cohort"], f"{r['subject']}.json")
            if not os.path.exists(ref):
                continue
            o = json.load(open(ref))
            assert o["targets"] == r["targets"], f
            rows.append({"latent": r["psnr"]["latent"], "frame0": r["psnr"]["frame0"],
                         **{a: o["arms"][a]["psnr"] for a in ARMS}})
        if not rows:
            print(run, "no rows"); continue
        m = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
        win = {a: float(np.mean([x["latent"] > x[a] for x in rows])) for a in ARMS}
        print(f"{run}  n={len(rows)}  " + "  ".join(f"{k}={v:.2f}" for k, v in m.items()))
        print("   latent beats: " + "  ".join(f"{a} {win[a] * 100:.0f}%" for a in ARMS))


if __name__ == "__main__":
    main()
