"""docs/142 §15f: simple schematic of the ENS-style corrector (kinds dres / dcres, latent/trunk_corrector.py).
    python -m latent.scripts.fig_142_ens_corrector   ->  figs/142_ens_corrector.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FROZEN, TRAIN, PLAIN, ERR, UPD = "#CFD6DD", "#BBDEFB", "#FFFFFF", "#FFE0B2", "#FDECEA"
EDGE, RED, GREY = "#444444", "#B23A48", "#5C6370"

fig, ax = plt.subplots(figsize=(16, 6.4))
ax.set_xlim(0, 16); ax.set_ylim(0, 6.4); ax.axis("off")


def box(x, y, w, h, text, fc, fs=16, bold=False, ec=EDGE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arr(x1, y1, x2, y2, color=EDGE, lw=2.4):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=24))


ax.text(0.3, 6.0, "ENS-style corrector: small steps on top of frozen R", fontsize=21, weight="bold", va="center")

# top row
Y, H = 3.9, 1.1
box(0.3, Y, 1.8, H, "frames", PLAIN)
box(2.7, Y, 2.3, H, "R\n(frozen)", FROZEN, bold=True)
box(5.6, Y, 2.0, H, "Δ, c", PLAIN, fs=18, bold=True)
box(8.2, Y, 2.5, H, "vote →\nvolume V", PLAIN)
box(11.3, Y, 4.4, H, "error map E\n= frame − V at its landing pts", ERR, fs=14, bold=True)
for a, b in ((2.1, 2.7), (5.0, 5.6), (7.6, 8.2), (10.7, 11.3)):
    arr(a, Y + H / 2, b, Y + H / 2)

# bottom row (right to left)
Yb, Hb = 1.3, 1.3
box(11.3, Yb, 4.4, Hb, "Corrector (trainable)\nsees E + R's features\nstarts as a copy of R", TRAIN, fs=14)
box(4.9, Yb, 5.6, Hb, "ENS step\nΔ ← Δ + 0.05 · (corrector − R)", UPD, fs=15, ec=RED)
arr(13.5, Y, 13.5, Yb + Hb)
arr(11.3, Yb + Hb / 2, 10.5, Yb + Hb / 2)
arr(6.6, Yb + Hb, 6.6, Y, color=RED, lw=2.8)
ax.text(6.8, 3.25, "repeat ×5", fontsize=16, color=RED, weight="bold", va="center")
ax.text(9.45, Y + H + 0.3, "after 5 passes: final volume", fontsize=13, color=GREY, ha="center", va="center")

ax.text(0.3, 0.45, "dres: corrects Δ only    ·    dcres: corrects Δ and c    ·    control: E = 0 (same model, no feedback)",
        fontsize=14, color=GREY, va="center")

fig.savefig("figs/142_ens_corrector.png", dpi=110, bbox_inches="tight", facecolor="white")
print("wrote figs/142_ens_corrector.png")
