"""docs/141 §6 results figure: R, fine-tuned R (t_ft, no feedback), loop (t_iter) and inter (t_inter) feedback.
Heart PSNR (val 90; test 20 subjects, af60/hrv60 averaged), |dEF|, EF slope, VTC NMAE (40 test bundles).

    python latent/scripts/fig_141_feedback_results.py     # from the worktree root -> figs/141_feedback_results.png
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = [("R", "temp/owned1/iter_eval/R", "#8a8984"), ("fine-tuned R\n(no feedback)", "temp/owned1/iter_eval2/t_ft", "#2a78d6"),
        ("+ loop\nfeedback", "temp/owned1/iter_eval2/t_iter", "#eb6834"),
        ("+ inter\nfeedback", "temp/owned1/iter_eval2/t_inter", "#1baf7a")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def val(d):
    return {r["id"]: r["m60"]["psnr"] for r in (json.load(open(p)) for p in glob.glob(f"{d}/val/*.json"))}


def test(d):
    out = {}
    for p in glob.glob(f"{d}/test/*/*.json"):
        r = json.load(open(p))
        out.setdefault(r["subject"], []).append(r["mean"]["m60"]["psnr"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def ef(d):
    rows = sum((json.load(open(f"{d}/ef_{rh}/rows.json")) for rh in ("af60", "hrv60")), [])
    ok = [r for r in rows if r["arms"]["m60"].get("ef") is not None]
    g = np.array([r["arms"]["gt"]["ef"] for r in ok]); p = np.array([r["arms"]["m60"]["ef"] for r in ok])
    return float(np.abs(p - g).mean()), float(np.polyfit(g, p, 1)[0]), float(np.mean([r["arms"]["m60"]["nmae"] for r in ok]))


def ci(x):
    rng = np.random.default_rng(0)
    b = [rng.choice(x, len(x)).mean() for _ in range(4000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


data = {}
for split, fn in (("val", val), ("test", test)):
    per = [fn(d) for _, d, _ in ARMS]
    keys = sorted(set.intersection(*(set(p) for p in per)))
    data[split] = [np.array([p[k] for k in keys]) for p in per]
efs = [ef(d) for _, d, _ in ARMS]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
x = np.arange(len(ARMS))
cols = [c for *_, c in ARMS]
labels = [n for n, *_ in ARMS]


def style(ax, title, ylab):
    ax.set_title(title, fontsize=12, color=INK, loc="left", weight="bold")
    ax.set_ylabel(ylab, color=MUTED)
    ax.set_xticks(x, labels, fontsize=9.5, color=INK)
    ax.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


for ax, split, title in ((axes[0], "test", "Heart PSNR (higher better)"),):
    m = [v.mean() for v in data[split]]
    ax.bar(x, m, color=cols, width=0.62, edgecolor="#fcfcfb", lw=2)
    lo = min(m) - 0.6
    ax.set_ylim(lo, max(m) + 0.45)
    base = data[split][1]
    for i, v in enumerate(m):
        s = f"{v:.2f}"
        if i >= 2:
            s += f"\nΔ {(data[split][i] - base).mean():+.2f}"
        ax.text(i, v + 0.04, s, ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_ylim(lo, max(m) + 0.5)
    style(ax, title, "dB")

ax = axes[1]
v = [e[0] for e in efs]
ax.bar(x, v, color=cols, width=0.62, edgecolor="#fcfcfb", lw=2)
for i, (a, s, _) in enumerate(efs):
    ax.text(i, a + 0.05, f"{a:.2f}", ha="center", va="bottom", fontsize=9.5, color=INK)
ax.set_ylim(0, max(v) + 0.8)
style(ax, "EF error |ΔEF| (lower better)", "pp")

ax = axes[2]
v = [e[2] for e in efs]
ax.bar(x, v, color=cols, width=0.62, edgecolor="#fcfcfb", lw=2)
for i, a in enumerate(v):
    ax.text(i, a + 0.05, f"{a:.2f}", ha="center", va="bottom", fontsize=9.5, color=INK)
ax.set_ylim(0, max(v) + 0.8)
style(ax, "VTC error NMAE (lower better)", "%")

fig.text(0.01, -0.04, "Test set: 20 subjects × 2 rhythms. Δ: paired difference vs fine-tuned R (no feedback).",
         fontsize=9.5, color=MUTED)
fig.tight_layout()
fig.savefig("figs/141_feedback_results.png", dpi=160, bbox_inches="tight")
print({s: [round(float(a.mean()), 3) for a in data[s]] for s in data}, efs)
