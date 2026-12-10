"""docs/143 figure: 3 cells x 3 metrics at N=60 (test, 20 subjects x af60/hrv60; numbers from refclean_gate.json).

    python latent/scripts/plot_refclean.py   # -> figs/143_refclean.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S = json.load(open("temp/owned1/iter_eval3/refclean_gate.json"))["summary"]
CELLS = [("RN", "original model\noriginal reference", "#257de0"),
         ("RC", "original model\nbreathing-free ref", "#84b9f3"),
         ("CC", "new model\nbreathing-free ref", "#f47230")]
METRICS = [("nmae", "VTC NMAE (%)  — lower is better", None),
           ("psnr", "Heart PSNR (dB)  — higher is better  (axis starts at 30)", (30, 31.4)),
           ("adef", "|ΔEF| (pp)  — lower is better", None)]

fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (k, title, ylim) in zip(axs, METRICS):
    v = [S[c]["m60"][k] for c, _, _ in CELLS]
    base = ylim[0] if ylim else 0
    ax.bar(range(3), [x - base for x in v], 0.6, bottom=base, color=[c for _, _, c in CELLS])
    for i, x in enumerate(v):
        ax.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(3), [n for _, n, _ in CELLS], fontsize=8.5)
    ax.set_title(title, fontsize=10, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
fig.suptitle("Breathing-free reference frame (docs/143) — N = 60, 20 test subjects × 2 rhythms", x=0.01, ha="left")
fig.tight_layout()
fig.savefig("figs/143_refclean.png", dpi=150)
