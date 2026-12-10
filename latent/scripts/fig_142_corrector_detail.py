"""docs/142 §15f: inside the ENS corrector (kinds dres / dcres, latent/trunk_corrector.py TrunkCorrector.step + Inject).
    python -m latent.scripts.fig_142_corrector_detail   ->  figs/142_corrector_detail.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

FROZEN, TRAIN, NEW, PLAIN, ERR, UPD = "#CFD6DD", "#BBDEFB", "#FFF3C4", "#FFFFFF", "#FFE0B2", "#FDECEA"
EDGE, RED, GREY, ORANGE = "#444444", "#B23A48", "#5C6370", "#E65100"

fig, ax = plt.subplots(figsize=(16, 6.6))
ax.set_xlim(0, 16); ax.set_ylim(0, 6.6); ax.axis("off")


def box(x, y, w, h, text, fc, fs=15, bold=False, ec=EDGE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arr(x1, y1, x2, y2, color=EDGE, lw=2.4):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=24))


ax.text(0.3, 6.2, "Inside the corrector (one pass)", fontsize=21, weight="bold", va="center")

# top row: features path
Y, H = 3.9, 1.2
box(0.3, Y, 3.2, H, "R's block-11 tokens\n(frozen, computed once)", FROZEN, fs=14)
ax.add_patch(Circle((4.3, Y + H / 2), 0.3, fc="white", ec=ORANGE, lw=2.6))
ax.text(4.3, Y + H / 2, "+", ha="center", va="center", fontsize=24, color=ORANGE, weight="bold")
box(5.1, Y, 2.9, H, "copy of R's\nblocks 12–23", TRAIN)
box(8.6, Y, 2.3, H, "copy of R's\nhead", TRAIN)
box(11.5, Y, 2.2, H, "Δ_copy,\nc_copy", PLAIN, fs=16, bold=True)
arr(3.5, Y + H / 2, 4.0, Y + H / 2)
arr(4.6, Y + H / 2, 5.1, Y + H / 2)
arr(8.0, Y + H / 2, 8.6, Y + H / 2)
arr(10.9, Y + H / 2, 11.5, Y + H / 2)

# bottom row: error path and output
Yb, Hb = 1.4, 1.3
box(0.3, Yb, 2.6, Hb, "error map E\n(per frame)", ERR, fs=15, bold=True)
box(3.4, Yb, 3.9, Hb, "injector (new)\n14×14 patch conv → GELU\n→ linear (zero-init)", NEW, fs=14)
arr(2.9, Yb + Hb / 2, 3.4, Yb + Hb / 2)
arr(4.3, Yb + Hb, 4.3, Y + H / 2 - 0.3)
ax.text(4.45, 3.3, "added to every\npatch token of that frame", fontsize=12, color=ORANGE, va="center")

box(9.6, Yb, 6.1, Hb, "output = 0.05 · (Δ_copy − Δ_R)\nadded to the current Δ   (dcres: same for c)", UPD, fs=14, ec=RED)
arr(12.6, Y, 12.6, Yb + Hb)
ax.text(12.75, 3.3, "subtract R's own\nΔ_R, c_R", fontsize=12, color=GREY, va="center")

# legend / notes
for x, fc, t in ((0.3, FROZEN, "frozen (from R)"), (3.6, TRAIN, "trainable, starts as R's weights (335M)"),
                 (9.4, NEW, "trainable, new (0.31M)")):
    ax.add_patch(FancyBboxPatch((x, 0.35), 0.45, 0.38, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=EDGE, lw=1.5))
    ax.text(x + 0.65, 0.54, t, fontsize=13, va="center")
ax.text(0.3, -0.15, "At init: injector adds 0 and copy = R  →  output = 0 (corrector starts exactly at R)", fontsize=13,
        color=GREY, va="center")

fig.savefig("figs/142_corrector_detail.png", dpi=110, bbox_inches="tight", facecolor="white")
print("wrote figs/142_corrector_detail.png")
