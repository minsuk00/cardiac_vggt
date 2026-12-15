#!/usr/bin/env python
"""Re-score writer checkpoints on the val episodes with TEST-TIME candidate selection.

writer/train.py's in-training val builds each plane's candidates the training way: 8 nearest-phase
frames chosen with the TRUE phase + 7 random. That leaks the true phase into validation (the step-0
+1.89 dB used phase-picked hole fillers). Here the candidates are the writer's own choice, exactly as
tools/writer/eval_writer.py does at test: pass 1 scores ALL 60 frames, keep the anchor + top k-1 by
score, pass 2 writes those. Episodes (anchor = a random right-phase frame, breathing, GT) are the
same seeded val episodes as training's val (rng 777 + i).

    python tools/writer/val_testselect.py --runs scratch/writer/runs/w_d4_recon_only ... [--ckpt best.pt]
Also scores an UNTRAINED writer as the step-0 reference (--untrained).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
from eval_writer import writer_volume                                            # noqa: E402
from frame_selector.model import VGGT_CKPT, FrozenPatchEmbed                      # noqa: E402
from writer import data as wd                                                    # noqa: E402
from writer import train as WT                                                   # noqa: E402
from writer.model import Writer                                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(ROOT, "temp", "writer", "val_testselect.jsonl"))
    ap.add_argument("--cand", choices=["writer", "selector"], default="writer",
                    help="writer: 2-pass top-k by the writer's own score; selector: anchor + candidates = the "
                         "docs/130 selector's top-k (images only)")
    ap.add_argument("--dup", action="store_true",
                    help="with --cand selector: candidates = copies of the anchor (the duplicate CONTROL's "
                         "training/val regime, writer/train.py evaluate())")
    ap.add_argument("--two-pass", action="store_true",
                    help="with --cand selector: the writer's top-scored candidate per plane becomes the anchor "
                         "(reference plane keeps f_ref), then trunk + writer rerun — the eval_writer2 sel_2pass arm")
    a = ap.parse_args()
    if (a.dup or a.two_pass) and a.cand != "selector":
        raise SystemExit("--dup / --two-pass need --cand selector")
    dev = torch.device("cuda:0")
    vggt, cfg = WT.load_model_from_run(os.path.join(ROOT, VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    emb = FrozenPatchEmbed(vggt).to(dev)
    resp = dict(cfg["data"]["augmentation"]["respiratory"])
    vs = WT.Subjects(WT.make_ds(cfg, "val"), a.n_val, seeded=True)
    items = [vs[i] for i in range(a.n_val)]
    sel = None
    if a.cand == "selector":
        from frame_selector.predict import load_selector
        sel = load_selector(WT.SEL_RUN, dev)
    models = []
    if a.untrained:
        models.append(("untrained", Writer().to(dev).eval(), 16))
    for r in a.runs:
        ck = torch.load(os.path.join(r, a.ckpt), map_location=dev)
        ar = ck["args"]
        w = Writer(dim=ar["dim"], depth=ar["depth"], patch_score=ar.get("patch_score", False)).to(dev).eval()
        w.load_state_dict(ck["model"])
        assert int(ar.get("n_frames", 60)) == 60, ar.get("n_frames")
        models.append((f"{os.path.basename(r)}:{a.ckpt}@{ck['step']}", w, int(ar["k"])))
    for name, w, k in models:
        rows = []
        for i, b in enumerate(items):
            ep = wd.make_episode(b, resp, np.random.default_rng(777 + i), dev, 60, k, False)
            if ep["heart"] is None or not ep["heart"].any():
                continue
            with torch.no_grad():
                if sel is not None:
                    ep = WT.selector_candidates(sel, emb, ep, k, dev)
                    if a.dup:
                        ep["cand"][:, 1:] = ep["cand"][:, :1]
                    out = WT.run_writer(vggt, emb, w, b, ep, dev, train=False)
                    if a.two_pass:                       # same rule as eval_writer2.main's sel_2pass
                        D = ep["cand"].shape[0]
                        s = out["score"].view(D, k).argmax(1).cpu().numpy()
                        a2 = np.array([ep["cand"][z, s[z]] for z in range(D)]); a2[ep["ref"]] = ep["f_ref"]
                        for z in range(D):
                            if ep["cand"][z, 0] != a2[z]:
                                rest = [f for f in ep["cand"][z] if f != a2[z]][:k - 1]
                                ep["cand"][z] = [a2[z]] + rest
                        ep["anchor"] = a2
                        out = WT.run_writer(vggt, emb, w, b, ep, dev, train=False)
                else:
                    out = writer_volume(vggt, emb, w, b, ep["bundle"], ep["anchor"], k, dev)
            m = ep["heart"]
            rows.append({"psnr": WT.heart_psnr(out["V"], ep["gt"], m), "psnr_anchor": WT.heart_psnr(out["V0"], ep["gt"], m),
                         "hole": float((out["C"][m] < 0.5).float().mean()),
                         "hole_anchor": float((out["C0"][m] < 0.5).float().mean()),
                         "share": float(out["share"][m].mean())})
        g = np.array([x["psnr"] - x["psnr_anchor"] for x in rows])
        res = {"model": name, "cand": a.cand + ("+dup" if a.dup else "") + ("+2pass" if a.two_pass else ""), "n": len(rows), "gain": float(g.mean()), "gain_median": float(np.median(g)),
               "win_frac": float((g > 0).mean()),
               **{kk: float(np.mean([x[kk] for x in rows])) for kk in rows[0]}}
        print(json.dumps(res), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
