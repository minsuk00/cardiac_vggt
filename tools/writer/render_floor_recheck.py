#!/usr/bin/env python
"""Re-check of temp/framesel/render_floor_probe.py's no-model arms on af12/hrv12 (the same 40
subject x arm bundles), after finding that the splat DROPS points shifted past the outermost plane
(tools/writer/oracle_probe.py splat_true clamps z; the original S_true_breath did not, so a tiny
outward breathing shift emptied an edge plane). Native 256² splat, oracle-phase frame per plane:
  S_id_breath    breathed frames at their own plane
  S_true_breath  breathed frames at their TRUE breathing position (z clamped to the grid)
  S_neg_breath   sign check (-shift)
  S_id_clean     breathing-free frames at their own plane
Writes temp/writer/render_floor_recheck/<cohort>/<subject>.json.
"""
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
import oracle_probe as P                                                          # noqa: E402
import build_af_bundle as B                                                       # noqa: E402
import paths                                                                      # noqa: E402
from image_metrics import load_canon                                              # noqa: E402

rv = P.rv
OUT = os.path.join(ROOT, "temp", "writer", "render_floor_recheck")
PROBE = "/home/minsukc/vggt-frameselector/temp/framesel/render_floor"


def main():
    dev = torch.device("cuda:0")
    for jp in sorted(glob.glob(f"{PROBE}/*/*.json")):
        old = json.load(open(jp)); ds, subj = old["cohort"], old["subject"]; src = ds.rsplit("_", 1)[0]
        op = os.path.join(OUT, ds, f"{subj}.json")
        if os.path.exists(op):
            continue
        man = json.load(open(paths.manifest(ds, subj))); T, D, dz = man["T"], man["D"], float(man["dz_mm"])
        sd = str(paths.subject_dir(ds, subj))
        breath = rv.load_bundle(sd, T, "breath"); gt = rv.load_bundle(sd, T, "gt")
        sgt = torch.from_numpy(rv.load_bundle(str(paths.subject_dir(src, subj)), T, "gt"))
        aff = np.diag([1.4, 1.4, dz, 1.0]); shp = (256, 256, D)
        content = load_canon(str(paths.fov_mask(ds, subj)), shp, aff).transpose(2, 1, 0) > 0.5
        heart = load_canon(str(paths.heart_mask_pad(ds, subj)), shp, aff).transpose(2, 1, 0) > 0.5
        m = heart & content
        o = P.oracle_tables(man, list(range(T)))
        pos = np.asarray(man["rhythm"]["pos_per_plane"], float)
        clean = np.stack([np.stack([B.render_phase(sgt, pos[z, f], True)[z].numpy() for z in range(D)])
                          for f in range(T)])
        res = {"cohort": ds, "subject": subj, "old": old["psnr"], "psnr": {}, "hole": {}}
        zero = np.zeros_like(o["disp"])
        for name, bund, disp in (("S_id_breath", breath, zero), ("S_true_breath", breath, o["disp"]),
                                 ("S_neg_breath", breath, -o["disp"]), ("S_id_clean", clean, zero)):
            ps, hs = [], []
            for t in range(T):
                sel = o["sel_phase"][t]
                V, C = P.splat_true([[int(sel[z])] for z in range(D)], [[1.0]] * D, bund, disp, dz, D, dev)
                ps.append(P.psnr(V, gt[t], m, content)); hs.append(float((C[m] < 0.5).mean()))
            res["psnr"][name] = float(np.mean(ps)); res["hole"][name] = float(np.mean(hs))
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump(res, open(op, "w"), indent=1)
        print(ds, subj, " ".join(f"{k}={v:.2f}(old {res['old'].get(k, float('nan')):.2f})" for k, v in res["psnr"].items()),
              flush=True)


if __name__ == "__main__":
    main()
