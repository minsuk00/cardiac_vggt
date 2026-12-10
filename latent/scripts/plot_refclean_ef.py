"""docs/143: why max/min EF gets worse with the breathing-free reference while VTC improves (N=60 test).

    python latent/scripts/plot_refclean_ef.py   # -> figs/143_ef_explained.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = "temp/owned1/iter_eval3"
CELLS = [("R_rerun_normal", "original model, original ref", "#257de0"),
         ("R_rerun_clean", "original model, breathing-free ref", "#84b9f3"),
         ("Rclean_clean", "new model, breathing-free ref", "#f47230")]


def ef(v):
    return 100 * (v.max() - v.min()) / v.max()


def load(cell):
    out = {}
    for rh in ("af60", "hrv60"):
        for r in json.load(open(f"{E}/{cell}/ef_{rh}/rows.json")):
            out[(r["subject"], rh)] = (np.asarray(r["arms"]["m60"]["lv_ml"], float),
                                       np.asarray(r["arms"]["gt"]["lv_ml"], float))
    return out


D = {c: load(c) for c, _, _ in CELLS}


def adef(p, g, true_idx):
    if not true_idx:
        return abs(ef(p) - ef(g))
    ie, is_ = g.argmax(), g.argmin()
    return abs(100 * (p[ie] - p[is_]) / p[ie] - ef(g))


def per_subj(c, true_idx):
    s = {}
    for (subj, _), (p, g) in D[c].items():
        s.setdefault(subj, []).append(adef(p, g, true_idx))
    return np.mean([np.mean(v) for v in s.values()])


fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1, 1.4]))

# left: |dEF| read two ways
for j, (c, lab, col) in enumerate(CELLS):
    v = [per_subj(c, False), per_subj(c, True)]
    x = np.arange(2) + (j - 1) * 0.27
    a1.bar(x, v, 0.25, color=col, label=lab, edgecolor="white")
    for xi, vi in zip(x, v):
        a1.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=8.5)
a1.set_xticks([0, 1], ["standard EF\n(max / min of the predicted curve)",
                       "EF at the true ED/ES frames\n(GT timing; diagnostic only)"], fontsize=9)
a1.set_title("|ΔEF| (pp), lower is better", fontsize=10, loc="left")
a1.legend(fontsize=8, frameon=False, loc="upper left")
a1.set_ylim(0, 5.3)

# right: example LV curve = the subject-rhythm where the original-ref max overshoots the GT max most beyond the
# breathing-free cells (the clearest case; 14/40 subject-rhythms have > 3 ml of such extra overshoot)
def extra(k):
    o = [D[c][k][0].max() - D[c][k][1].max() for c, _, _ in CELLS]
    return o[0] - max(o[1:])


ov = {k: extra(k) for k in D["R_rerun_normal"]}
key = max(ov, key=ov.get)
t = np.arange(60)
p0, g = D["R_rerun_normal"][key]
a2.plot(t, g, color="#191919", lw=2.2, label="ground truth")
for c, lab, col in CELLS:
    a2.plot(t, D[c][key][0], color=col, lw=1.6, label=lab)
im = int(p0.argmax())
a2.scatter([im], [p0[im]], s=90, facecolor="none", edgecolor="#257de0", lw=1.8, zorder=5)
a2.annotate(f"false peak (+{p0[im] - g.max():.0f} ml over true max)\n→ standard EF uses it", (im, p0[im]),
            xytext=(12, -2), textcoords="offset points", fontsize=8.5)
a2.set_ylim(g.min() - 10, max(p0.max(), g.max()) + 15)
a2.set_xlabel("target frame", fontsize=9)
a2.set_ylabel("LV volume (ml)", fontsize=9)
a2.set_title(f"Example LV volume curve (clearest of 40 test subject-rhythms, {key[1]})", fontsize=10, loc="left")
a2.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
for ax in (a1, a2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("figs/143_ef_explained.png", dpi=150)
print(key, ov[key])
