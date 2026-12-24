#!/usr/bin/env python
"""LV-curve grids behind the split-v4 rule (docs/149): one panel per subject = CineMA LV volume over t0..t11 plus
the dashed t11 -> t0 wrap the multi-beat simulation renders. Three sets, sorted by wrap = |f(t11) - f(t0)|:
removed (wrap >= 0.6, red), kept closest to the cut (0.5 <= wrap < 0.6, blue), kept typical (random 24, green).
    python tools/plot_cycle_grids.py training/splits/cycle_check_v3_cinema.csv docs/149_sources
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TT = np.arange(13)


def grid(sub, color, title, out, ncol=8, per=40):
    sub = sub.sort_values("wrap").reset_index(drop=True)
    parts = [np.arange(len(sub))[i:i + per] for i in range(0, len(sub), per)]
    for p, rows in enumerate(parts):
        nr = int(np.ceil(len(rows) / ncol))
        fig, ax = plt.subplots(nr, ncol, figsize=(3.4 * ncol, 3 * nr), squeeze=False)
        for a, i in zip(ax.flat, rows):
            r = sub.loc[i]
            v = r[[f"lv{t}" for t in range(12)]].to_numpy(float)
            a.plot(TT[:12], v, "o-", ms=3, color=color)
            a.plot([11, 12], [v[11], v[0]], "--", color="k", lw=1.5)
            a.plot(12, v[0], "o", ms=3, mfc="w", color=color)
            sid = r.id.replace("CMRx25_", "25_").replace("_Center", "_C").replace("Siemens_", "").replace("UIH_", "")
            a.set_title(f"{sid}\n[{r.split}] jump = {r.wrap:.0%} of range", fontsize=8)
            a.set_xticks(TT); a.set_xticklabels([str(t) for t in range(12)] + ["t0"], fontsize=6)
            a.tick_params(axis="y", labelsize=6)
        for a in ax.flat[len(rows):]:
            a.axis("off")
        fig.suptitle(f"{title}  ({len(sub)} subjects, image {p + 1} of {len(parts)}; dashed = t11 -> t0)", fontsize=13)
        fig.tight_layout()
        fig.savefig(f"{out}_{p + 1}.png", dpi=70)
        plt.close(fig)


def main():
    d = pd.read_csv(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    lv = d[[f"lv{t}" for t in range(12)]].to_numpy(float)
    f = (lv - lv.min(1, keepdims=True)) / (lv.max(1) - lv.min(1))[:, None]
    d["wrap"] = np.abs(f[:, 11] - f[:, 0])
    grid(d[d.wrap >= 0.6], "r", "REMOVED in v4: t11->t0 jump >= 60% of LV range", f"{out}/v4_removed")
    grid(d[(d.wrap >= 0.5) & (d.wrap < 0.6)], "b", "KEPT in v4, closest to the cut: jump 50-60% of LV range",
         f"{out}/v4_kept_borderline")
    grid(d[d.wrap < 0.5].sample(24, random_state=0), "g", "KEPT in v4, typical (random 24 with jump < 50%)",
         f"{out}/v4_kept_typical")


if __name__ == "__main__":
    main()
