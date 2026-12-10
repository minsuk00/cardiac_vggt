"""docs/142 §10: per-plane vote weights for val subjects, every plane (from fig_conf_vs_phase.py's frames.npz).
Grey = ideal weight (equal on the frames within +-0.5 frame of the target phase), blue = R's weight (heart-pixel mean).
One figure per subject.

    python latent/scripts/fig_conf_planes.py [subject_idx ...]      # -> figs/142_conf_planes_s<idx>.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = np.load("temp/owned1/iter2/conf_vs_phase/frames.npz")
ok = ~np.isnan(A["w_R"])
all_s = sorted(set(A["subject"][ok]))
subs = [int(s) for s in sys.argv[1:]] or [6, int(all_s[len(all_s) // 2])]
INK, MUTED, GRIDC, IDEAL, PRED = "#0b0b0b", "#52514e", "#e6e5e0", "#c3c2b7", "#2a78d6"
NC = 4
for s in subs:
    planes = sorted(set(A["plane"][ok & (A["subject"] == s)]))
    nr = -(-len(planes) // NC)
    fig, axes = plt.subplots(nr, NC, figsize=(4.2 * NC, 2.9 * nr), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= len(planes):
            ax.axis("off")
            continue
        p = planes[i]
        sel = (A["subject"] == s) & (A["plane"] == p)
        x = np.arange(sel.sum())
        near = A["dphi"][sel] <= 0.5
        ideal = near / max(near.sum(), 1)
        w = A["w_R"][sel]
        dist = int(A["dist"][sel][0])
        ax.bar(x, ideal, width=1.0, color=IDEAL, label="ideal (target-phase frames)")
        ax.bar(x, w, width=0.6, color=PRED, label="R's weight")
        ax.set_ylim(0, 1.05 if dist == 0 else 0.3)
        ax.set_title(f"plane {p}" + ("  (reference)" if dist == 0 else f"  (±{dist} from reference)"), fontsize=11,
                     color=INK, loc="left")
        ax.text(0.98, 0.95, f"on-phase {w[near].sum():.0%}", transform=ax.transAxes, ha="right", va="top", fontsize=10,
                color=INK)
        ax.grid(axis="y", color=GRIDC, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.set_xlim(-1, 60)
        if i % NC == 0:
            ax.set_ylabel("vote weight", color=MUTED)
        if i >= len(planes) - NC:
            ax.set_xlabel("frame (60 ≈ 5 beats)", color=MUTED)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=11, loc="upper right", ncol=2)
    fig.suptitle(f"val subject {s}: where R puts its vote weight, plane by plane", fontsize=13, weight="bold",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"figs/142_conf_planes_s{s}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
print(subs)
