#!/usr/bin/env python
"""Mechanism dump of a trained writer on the VAL episodes (never test; goal 2026-10-04 step 1e):
what does the writer's score/warp respond to? Candidates = the docs/130 selector's top-k (as at
test). Per candidate frame: writer score, rigid offset (mm), residual (non-rigid) warp size (mm),
TRUE phase error (dphi, /12 phases) and TRUE breathing |dz| (mm) from the simulation labels.

Summary: per-plane Spearman of score vs -|dz| and vs -dphi (mean over planes), share of plane
weight e^(s - max) on rest frames (|dz| < 1 mm), rigid-offset error vs the true shift, residual mm
vs dphi, and the fraction of selector top-k (and of all frames) at rest.

    python tools/writer/mech_dump.py --run <run_dir> [--ckpt last.pt] --out temp/writer/mech_<tag>
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
from eval_writer import load_writer                                              # noqa: E402
from frame_selector.model import VGGT_CKPT, FrozenPatchEmbed                      # noqa: E402
from frame_selector.predict import load_selector                                 # noqa: E402
from writer import data as wd                                                    # noqa: E402
from writer import train as WT                                                   # noqa: E402

REST_MM = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-val", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    vggt, cfg = WT.load_model_from_run(os.path.join(ROOT, VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    emb = FrozenPatchEmbed(vggt).to(dev)
    resp = dict(cfg["data"]["augmentation"]["respiratory"])
    vs = WT.Subjects(WT.make_ds(cfg, "val"), a.n_val, seeded=True)
    sel = load_selector(WT.SEL_RUN, dev)
    writer, wa = load_writer(a.run, dev, a.ckpt)
    k = int(wa["k"])
    mm = np.array(WT.MM_PER_NORM)
    rows, plane_stats = [], []
    rest_top, rest_all = [], []
    for i in range(a.n_val):
        b = vs[i]
        ep = wd.make_episode(b, resp, np.random.default_rng(777 + i), dev, 60, k, False)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        with torch.no_grad():
            ep = WT.selector_candidates(sel, emb, ep, k, dev)
            out = WT.run_writer(vggt, emb, writer, b, ep, dev, train=False)
        D = ep["cand"].shape[0]
        score = out["score"].view(D, k).cpu().numpy()
        rigid = out["rigid"].view(D, k, 3).cpu().numpy() * mm                     # mm (x, y, z)
        res = out["res"].view(D, k, 37, 37, 3).cpu().numpy() - out["rigid"].view(D, k, 1, 1, 3).cpu().numpy()
        res_mm = np.linalg.norm(res * mm, axis=-1).mean((2, 3))                 # (D, K) mean non-rigid |warp| mm
        dphi, shift = ep["dphi"], ep["shift_mm"]                                 # (D,K), (D,K,3) x,y,z mm
        dz_all = np.abs(ep["disp"][..., 0])                                      # (D, F) true |dz| of every frame
        rest_all.append(float((dz_all < REST_MM).mean()))
        for z in range(D):
            if z == ep["ref"]:
                continue
            dz = np.abs(shift[z, :, 2])
            w = np.exp(score[z] - score[z].max())
            rest = dz < REST_MM
            rest_top.append(float(rest.mean()))
            sp_dz = spearmanr(score[z], -dz).correlation if np.ptp(dz) > 0 else np.nan
            sp_phi = spearmanr(score[z], -dphi[z]).correlation if np.ptp(dphi[z]) > 0 else np.nan
            plane_stats.append({"ep": i, "z": z, "sp_score_vs_negdz": sp_dz, "sp_score_vs_negdphi": sp_phi,
                                "w_share_rest": float(w[rest].sum() / w.sum()) if rest.any() else None,
                                "frac_rest_topk": float(rest.mean()),
                                "anchor_dz": float(dz[0]), "anchor_dphi": float(dphi[z, 0]),
                                "best_dz_in_topk": float(dz.min()),
                                "argmax_is_anchor": bool(score[z].argmax() == 0),
                                "argmax_dz": float(dz[score[z].argmax()]), "argmax_dphi": float(dphi[z, score[z].argmax()])})
            for j in range(k):
                rows.append({"ep": i, "z": z, "j": j, "is_anchor": int(j == 0), "frame": int(ep["cand"][z, j]),
                             "score": float(score[z, j]), "w": float(w[j]),
                             "dphi": float(dphi[z, j]), "dz_mm": float(dz[j]),
                             "shift_x": float(shift[z, j, 0]), "shift_y": float(shift[z, j, 1]), "shift_z": float(shift[z, j, 2]),
                             # the anchor keeps the trunk's Δ: its rigid/res head outputs are unused -> None
                             "rigid_x": float(rigid[z, j, 0]) if j > 0 else None, "rigid_y": float(rigid[z, j, 1]) if j > 0 else None,
                             "rigid_z": float(rigid[z, j, 2]) if j > 0 else None,
                             "rigid_err_mm": float(np.linalg.norm(rigid[z, j] - shift[z, j])) if j > 0 else None,
                             "res_mm": float(res_mm[z, j]) if j > 0 else None})
    with open(os.path.join(a.out, "candidates.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    with open(os.path.join(a.out, "planes.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(plane_stats[0])); wr.writeheader(); wr.writerows(plane_stats)
    nz = lambda key: float(np.nanmean([p[key] for p in plane_stats if p[key] is not None]))     # noqa: E731
    non = [r for r in rows if not r["is_anchor"]]
    by = lambda cond: [r for r in non if cond(r)]                                                # noqa: E731
    res_by_phi = {f"dphi<={t}": float(np.mean([r["res_mm"] for r in by(lambda r: r["dphi"] <= t)]))
                  for t in (0.5, 1.0, 2.0, 6.0)}
    summary = {"run": a.run, "ckpt": a.ckpt, "n_episodes": len(set(p["ep"] for p in plane_stats)),
               "n_planes": len(plane_stats), "n_candidates": len(rows),
               "spearman_score_vs_negdz": nz("sp_score_vs_negdz"), "spearman_score_vs_negdphi": nz("sp_score_vs_negdphi"),
               "weight_share_rest": nz("w_share_rest"), "frac_rest_topk": float(np.mean(rest_top)),
               "frac_rest_all_frames": float(np.mean(rest_all)),
               "argmax_is_anchor": float(np.mean([p["argmax_is_anchor"] for p in plane_stats])),
               "anchor_dz_mm": nz("anchor_dz"), "argmax_dz_mm": nz("argmax_dz"), "best_dz_in_topk_mm": nz("best_dz_in_topk"),
               "anchor_dphi": nz("anchor_dphi"), "argmax_dphi": nz("argmax_dphi"),
               "rigid_err_mm_nonanchor": float(np.mean([r["rigid_err_mm"] for r in non])),
               "rigid_mag_mm_nonanchor": float(np.mean([np.linalg.norm([r["rigid_x"], r["rigid_y"], r["rigid_z"]]) for r in non])),
               "true_shift_mag_mm_nonanchor": float(np.mean([np.linalg.norm([r["shift_x"], r["shift_y"], r["shift_z"]]) for r in non])),
               "res_mm_nonanchor": float(np.mean([r["res_mm"] for r in non])), "res_mm_by_dphi": res_by_phi,
               "spearman_res_vs_dphi": float(spearmanr([r["res_mm"] for r in non], [r["dphi"] for r in non]).correlation)}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
