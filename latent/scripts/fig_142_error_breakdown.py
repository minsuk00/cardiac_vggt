"""docs/142 §16b: one simple chart - own error vs true error on frames R trusts vs frames R ignores
(per-frame heart-mean |error|, non-reference planes, from fig_142_error_maps.py stats.json).
    python -m latent.scripts.fig_142_error_breakdown
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rs = json.load(open("temp/owned1/iter3/errmaps30/stats.json"))
groups = [("Frames R trusts\n(weight > 2x average)", 2, np.inf), ("Frames R ignores\n(weight < 0.2x average)", 0, 0.2)]
own, true, n = [], [], []
for _, lo, hi in groups:
    s, g = [], []
    for r in rs:
        p = {k: np.asarray(v) for k, v in r["per"].items()}
        w = p["wshare"] * r["K"]
        m = (w >= lo) & (w < hi) & (p["plane"] != r["ref"])
        s += list(p["self"][m]); g += list(p["gt"][m])
    own.append(np.mean(s)); true.append(np.mean(g)); n.append(len(s))
x = np.arange(2)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.bar(x - 0.2, true, 0.4, label="True error (vs ground truth)", color="#F58518")
ax.bar(x + 0.2, own, 0.4, label="Own error (vs own volume)", color="#4C78A8")
for i in x:
    ax.text(i + 0.2, own[i] + 0.002, f"{own[i] / true[i]:.0%}\nof true", ha="center", fontsize=10)
ax.set_xticks(x, [f"{g[0]}\n{k} frames" for g, k in zip(groups, n)])
ax.set_ylabel("average error per frame")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
ax.set_title(f"Own error captures less of the true error on the frames R trusts\n({len(rs)} val subjects)", fontsize=11)
fig.tight_layout()
fig.savefig("figs/142_error_breakdown.png", dpi=120)
