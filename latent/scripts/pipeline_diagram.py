#!/usr/bin/env python
"""Pipeline diagram of the 'every frame votes' model (latent fusion trunk + per-frame Δ/confidence + splat).
    python -m latent.scripts.pipeline_diagram  ->  figs/latent_vote_pipeline.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                   # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C_FR, C_LAT, C_HEAD, C_OUT, C_CONF = "#cfe2f3", "#f9cb9c", "#d9ead3", "#ead1dc", "#f4cccc"


def box(ax, x, y, w, h, text, color, fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="k", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, a, b, text="", color="k", rad=0.0, fs=9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.5, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha="center", va="bottom", fontsize=fs, color=color)


def stack(ax, x, y, n, w, h, color, dx=0.07, dy=0.07, front=None):
    for i in range(n)[::-1]:
        ax.add_patch(Rectangle((x + i * dx, y + i * dy), w, h, fc=front if (front and i == 0) else color, ec="k", lw=0.8))


def main():
    fig, ax = plt.subplots(figsize=(16.7, 6.2))
    ax.set_xlim(0, 16.7); ax.set_ylim(0, 6.2); ax.axis("off")

    # 1. inputs
    for k, yy in enumerate((3.9, 2.5, 1.1)):
        stack(ax, 0.3, yy, 4, 0.8, 0.8, "#ffffff", front="#ffd966" if k == 1 else None)
        ax.text(1.65, yy + 0.4, f"z{k}", fontsize=9, va="center")
    ax.text(0.7, 2.9, "★", ha="center", va="center", fontsize=14, color="#7f6000")
    ax.text(0.95, 5.25, "Input\nD planes × N frames\n(z only, no phase)", ha="center", fontsize=10)
    ax.text(0.95, 0.55, "★ 1 reference frame\n= target phase", ha="center", fontsize=8, color="#7f6000")

    # 2. patch embed
    box(ax, 2.3, 2.4, 1.1, 1.2, "patch\nembed", C_FR)
    arrow(ax, (1.95, 3.0), (2.3, 3.0))

    # 3. the 24 blocks
    ax.add_patch(FancyBboxPatch((3.8, 0.7), 5.6, 4.9, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#f7f7f7", ec="0.4", lw=1.2, ls="--"))
    ax.text(6.6, 5.3, "× 24 blocks (latent fusion)", ha="center", fontsize=12, weight="bold")
    box(ax, 4.0, 3.6, 2.2, 1.1, "① frame attention\n(each frame alone)", C_FR, fs=10)
    ax.text(5.1, 4.85, "frame tokens (N·D maps)", ha="center", fontsize=9, color="#1f4e79")
    # latent
    stack(ax, 6.9, 2.2, 3, 0.9, 0.9, C_LAT)
    ax.text(7.45, 1.75, "latent\n1 map / plane", ha="center", fontsize=9, color="#7f3f00")
    box(ax, 4.0, 1.0, 2.2, 1.1, "④ read\n(frames ← latent)", C_FR, fs=10)
    arrow(ax, (6.2, 4.15), (6.9, 3.2), "② write", color="#b45f06", rad=-0.2, fs=10)
    ax.add_patch(FancyArrowPatch((8.1, 3.4), (8.1, 2.5), arrowstyle="-|>", mutation_scale=14, lw=1.5,
                                 color="#b45f06", connectionstyle="arc3,rad=-1.2"))
    ax.text(8.45, 4.0, "③ 3D self-attn\n(across planes)", fontsize=10, color="#b45f06", ha="center")
    arrow(ax, (6.9, 2.5), (6.2, 1.55), "", color="#b45f06", rad=-0.2)
    arrow(ax, (4.0, 1.55), (4.0, 4.15), "", color="0.5", rad=-0.5)
    ax.text(3.9, 0.85, "next block", fontsize=8, color="0.4", ha="center")
    arrow(ax, (3.4, 3.0), (4.0, 4.0))

    # 4. DPT head -> two per-pixel maps per frame
    box(ax, 9.8, 2.4, 1.4, 1.2, "DPT head\n(every frame)", C_HEAD, bold=True)
    arrow(ax, (9.4, 3.0), (9.8, 3.0))
    box(ax, 11.7, 3.45, 1.25, 0.8, "Δ\nwhere to move", C_HEAD, fs=9)
    ax.add_patch(FancyBboxPatch((11.7, 1.75), 1.25, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=C_CONF, ec="#990000", lw=2.2))
    ax.text(12.325, 2.15, "c  confidence\nhow much\nthis pixel counts", ha="center", va="center", fontsize=9,
            weight="bold", color="#660000")
    arrow(ax, (11.2, 3.2), (11.7, 3.85))
    arrow(ax, (11.2, 2.8), (11.7, 2.15), color="#990000")
    ax.text(12.325, 1.6, "learned, no labels\nequal weights instead: −4 dB", ha="center", va="top",
            fontsize=8.5, color="#990000")

    # 5. splat: confidence-weighted vote of all frames
    box(ax, 13.4, 2.3, 1.65, 1.4, "splat\npixel → z + Δ\n\nweight = softmax(c)\nover the plane's\nframes", C_OUT, fs=9)
    arrow(ax, (12.95, 3.85), (13.4, 3.3))
    arrow(ax, (12.95, 2.15), (13.4, 2.7), color="#990000")
    stack(ax, 15.45, 2.5, 4, 0.75, 0.75, "#e6e6e6", dx=0.06, dy=0.08)
    ax.text(15.85, 2.1, "3D volume\nat target phase", ha="center", va="top", fontsize=9)
    arrow(ax, (15.05, 3.0), (15.45, 3.0))
    # raw pixel bypass
    ax.add_patch(FancyArrowPatch((1.0, 5.0), (14.2, 3.7), arrowstyle="-|>", mutation_scale=12, lw=1.0, ls=":",
                                 color="0.35", connectionstyle="arc3,rad=-0.12"))
    ax.text(12.0, 5.3, "raw pixels (only real pixels in the output)", fontsize=9, color="0.35", ha="center")

    fig.tight_layout()
    out = os.path.join(ROOT, "figs", "latent_vote_pipeline.png")
    fig.savefig(out, dpi=140); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
