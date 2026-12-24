#!/usr/bin/env python
"""docs/148: does the trained Pvol MODEL put the same LV state at the same phi for every subject? MEASURED on the
deployable sweep (q60: N=60 inputs, phi = q/24, no GT timing) of every test subject: Task114 LV voxels per sweep
volume -> the subject's own predicted fill fraction (c - min) / (max - min), against phi. The label's definition
(f = 1 - 2 phi in systole, 2 phi - 1 in diastole) is the target line; the spread across subjects is the result.
    PYTHONPATH=. python latent/scripts/phase_align_fig.py --arm Pvol=temp/p146/vote_full/Pvol \
        --out temp/p146/figs/phi_alignment_model.png
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "score")]
import ef_dice as E                                                    # noqa: E402

C1, INK, MUTED = "#257de0", "#1f1f1f", "#8a8a8a"
Q = 24


def load(d, rhythm):
    out = []
    for td in sorted(glob.glob(f"{d}/tasks/*_{rhythm}_p*")):
        cohort = os.path.basename(td).rsplit("_p", 1)[0]
        for f in sorted(glob.glob(f"{td}/test/*.json")):
            t = json.load(open(f))
            c, _ = E.curve(f"{td}/ef_seg", cohort, t["sidx"], "q60", Q)
            if c is not None and c.max() > c.min():
                out.append((t["subject"], (c - c.min()) / (c.max() - c.min())))
    assert out, f"{d}: no loose Task114 ef_seg/ (CineMA-only or packed arm)"
    return out


def load_gt(d, rhythm):
    """Control: the GT target volumes (same Task114 seg) at the phi the label gives them -> (phi, f) per subject."""
    out = []
    for td in sorted(glob.glob(f"{d}/tasks/*_{rhythm}_p*")):
        cohort = os.path.basename(td).rsplit("_p", 1)[0]
        for f in sorted(glob.glob(f"{td}/test/*.json")):
            t = json.load(open(f))
            c, _ = E.curve(f"{td}/ef_seg", cohort, t["sidx"], "gt", len(t["targets"]))
            if c is not None and c.max() > c.min():
                out.append((np.asarray(t["phi_targets"]), (c - c.min()) / (c.max() - c.min())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--rhythm", default="af60")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    phi = np.arange(Q) / Q
    target = np.where(phi <= 0.5, 1 - 2 * phi, 2 * phi - 1)
    arms = [s.split("=", 1) for s in a.arm]
    fig, ax = plt.subplots(1, len(arms) + 1, figsize=(5.2 * (len(arms) + 1), 4.4), dpi=130, squeeze=False)
    gt = load_gt(arms[0][1], a.rhythm)
    x = ax[0, len(arms)]
    for p, f in gt:
        o = np.argsort(p)
        x.plot(p[o], f[o], color=C1, lw=0.5, alpha=0.18)
    P = np.concatenate([p for p, _ in gt]); Fg = np.concatenate([f for _, f in gt])
    b = np.clip((P * Q).astype(int), 0, Q - 1)
    m = np.array([Fg[b == i].mean() for i in range(Q)]); s = np.array([Fg[b == i].std() for i in range(Q)])
    mid = (np.arange(Q) + 0.5) / Q
    tmid = np.where(mid <= 0.5, 1 - 2 * mid, 2 * mid - 1)
    x.plot(np.append(phi, 1), np.append(target, 1), color=INK, lw=1.2, ls="--")
    x.fill_between(mid, m - s, m + s, color=INK, alpha=0.15, lw=0)
    x.plot(mid, m, color=INK, lw=1.5)
    x.set_title(f"control: GT targets at their label φ (n = {len(gt)})", loc="left", fontsize=10, color=INK)
    x.text(0.02, 0.03, f"SD across subjects {s.mean():.3f}\n|GT − definition| {np.abs(m - tmid).mean():.3f} (bin means)",
           fontsize=8, color=INK, transform=x.transAxes)
    for sp in ("top", "right"):
        x.spines[sp].set_visible(False)
    x.tick_params(colors=MUTED, labelsize=8); x.set_xlim(0, 1); x.set_ylim(-0.05, 1.05)
    x.set_xlabel("φ (label of the GT target)", color=INK, fontsize=9)
    print("GT n", len(gt), "SD", round(float(s.mean()), 3), "bin-mean dev", round(float(np.abs(m - tmid).mean()), 3),
          "bin means", np.round(m, 2).tolist())
    for i, (name, d) in enumerate(arms):
        rows = load(d, a.rhythm)
        F = np.stack([f for _, f in rows])                              # (n, 24)
        x = ax[0, i]
        for f in F:
            x.plot(np.append(phi, 1), np.append(f, f[0]), color=C1, lw=0.5, alpha=0.18)
        m, s = F.mean(0), F.std(0)
        x.plot(np.append(phi, 1), np.append(target, 1), color=INK, lw=1.2, ls="--")
        x.fill_between(phi, m - s, m + s, color=INK, alpha=0.15, lw=0)
        x.plot(phi, m, color=INK, lw=1.5)
        mae = np.abs(F - target).mean()
        amin = np.bincount(F.argmin(1), minlength=Q)
        amax = np.bincount(F.argmax(1), minlength=Q)
        es_ok = (np.abs(F.argmin(1) / Q - 0.5) <= 1 / Q).mean()
        ed_ok = (np.minimum(F.argmax(1), Q - F.argmax(1)) <= 1).mean()
        x.set_title(f"{name}: predicted LV fill vs φ (n = {len(F)})", loc="left", fontsize=10, color=INK)
        x.text(0.02, 0.03, f"SD across subjects {s.mean():.3f}\n|pred − definition| {mae:.3f}\n"
               f"min at φ=0.5±1/24: {es_ok:.0%}   max at φ=0±1/24: {ed_ok:.0%}", fontsize=8, color=INK,
               transform=x.transAxes)
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
        x.tick_params(colors=MUTED, labelsize=8)
        x.set_xlim(0, 1); x.set_ylim(-0.05, 1.05)
        x.set_xlabel("φ (query)", color=INK, fontsize=9)
        x.set_ylabel("predicted LV fill fraction", color=INK, fontsize=9)
        print(name, "n", len(F), "SD", round(float(s.mean()), 3), "MAE", round(float(mae), 3),
              "ES@0.5", round(float(es_ok), 3), "ED@0", round(float(ed_ok), 3),
              "argmin hist", amin.tolist(), "argmax hist", amax.tolist())
    fig.text(0.01, 0.005, f"Deployable sweep, {a.rhythm}, Task114 seg of each output. Thin: one subject. "
             "Black: mean ± SD. Dashed: the label definition.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
