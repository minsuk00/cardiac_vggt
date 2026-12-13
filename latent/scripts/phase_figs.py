"""Figures for docs/148 (arm P vs R) from phase_compare.py outputs.

    python latent/scripts/phase_figs.py --final temp/p146/phase_cmp/final.json \
        --cache temp/p146/phase_cmp/motion --out temp/p146/figs

final.json supplies the paired effects, cycle-part strata and counterfactual; the per-record EF scatter re-reads the
eval dirs through phase_compare.load_arm (same records the compare used).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_compare as PC  # noqa: E402

# key -> (label, rule threshold on the paired mean, "le" = must be <= threshold, "ge" = >=)
PANELS = (("abs_edv_err", "|EDV err| (ml)", 2.0, "le"), ("abs_esv_err", "|ESV err| (ml)", 2.0, "le"),
          ("adef", "|ΔEF| (pp)", 0.5, "le"), ("nmae", "VTC NMAE (pp)", 0.5, "le"),
          ("psnr", "heart PSNR (dB)", -0.2, "ge"), ("mpsnr", "motion PSNR (dB)", None, None),
          ("hole", "hole frac", 0.0005, "le"))


def fig_paired(res, out):
    arms = list(res["paired"])
    fig, axs = plt.subplots(1, len(PANELS), figsize=(3.0 * len(PANELS), 0.6 * len(arms) + 1.6), sharey=True)
    for ax, (k, lab, thr, side) in zip(axs, PANELS):
        labelled = False
        for i, n in enumerate(arms):
            p = res["paired"][n]["all"]["m60"][k]
            ax.errorbar(p["mean"], i, xerr=[[p["mean"] - p["ci"][0]], [p["ci"][1] - p["mean"]]], fmt="o", color="k")
            if k == "adef" and "q60_vs_ctrl_m60" in res["paired"][n]["all"]:
                q = res["paired"][n]["all"]["q60_vs_ctrl_m60"][k]
                ax.errorbar(q["mean"], i + 0.25, xerr=[[q["mean"] - q["ci"][0]], [q["ci"][1] - q["mean"]]],
                            fmt="s", color="tab:blue", label=None if labelled else "sweep vs R m60")
                labelled = True
        ax.axvline(0, color="0.6", lw=0.8)
        if thr is not None:
            ax.axvline(thr, color="tab:red", ls="--", lw=1)
        ax.set_title(lab, fontsize=9)
        if k == "adef":
            ax.legend(fontsize=7, loc="lower right")
    axs[0].set_yticks(range(len(arms)), arms)
    axs[0].invert_yaxis()
    fig.suptitle(f"paired arm − {res['control']} (m60, n={res['n_subjects']} subjects; 95% bootstrap CI; "
                 "red = docs/145 §6 margin)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "paired_effects.png"), dpi=130)
    plt.close(fig)


def fig_parts(res, out):
    arms = list(res["parts"])
    parts = [p for p, _ in PC.PARTS]
    keys = (("psnr", "heart PSNR (dB)"), ("mpsnr", "motion PSNR (dB)"), ("lverr_pp", "LV err (% GT range)"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    w = 0.8 / len(arms)
    for ax, (k, lab) in zip(axs, keys):
        for j, n in enumerate(arms):
            st = res["parts"][n]["m60"]
            m = np.array([st[p][k]["mean"] for p in parts])
            ci = np.array([st[p][k]["ci"] for p in parts])
            x = np.arange(len(parts)) + (j - (len(arms) - 1) / 2) * w
            ax.bar(x, m, w, yerr=[m - ci[:, 0], ci[:, 1] - m], label=n, capsize=2)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(parts)), parts, fontsize=8)
        ax.set_title(f"Δ {lab}", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"arm − {res['control']} by cycle part (time2 φ of the target), m60", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cycle_parts.png"), dpi=130)
    plt.close(fig)


def fig_ef_scatter(res, cache, out):
    names = [res["control"]] + [n for n in res["arms"] if n != res["control"] and not n.startswith("R_seed")]
    fig, axs = plt.subplots(2, len(names), figsize=(3.4 * len(names), 6.6), sharex=True, sharey=True)
    axs = np.atleast_2d(axs)
    for j, n in enumerate(names):
        c = PC.load_arm(n, res["arms"][n], cache)
        for i, row in enumerate(("m60", "q60")):
            ax = axs[i, j]
            arm = "m60" if n == res["control"] else row        # R has no sweep: its deployable EF is its 60 targets
            pts = np.array([(r["ef_gt"], r[arm]["ef"]) for r in c.values()
                            if r.get(arm) is not None and r[arm].get("ef") is not None])
            if len(pts) >= 3:
                g, p = pts.T
                b = np.polyfit(g, p, 1)
                ax.scatter(g, p, s=5, alpha=0.5)
                ax.set_title(f"{n} {arm}: n={len(g)} slope {b[0]:.2f} MAE {np.abs(p - g).mean():.2f}", fontsize=8)
            ax.plot([10, 80], [10, 80], color="0.5", lw=0.8)
            ax.set_xlim(10, 80), ax.set_ylim(10, 80)
            if i == 1:
                ax.set_xlabel("GT EF (%)")
            if j == 0:
                ax.set_ylabel(f"{row} EF (%)")
    fig.suptitle("EF per (subject, rhythm); m60 = GT-timing matched query, q60 = deployable 24-φ sweep "
                 "(R: from its 60 targets)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ef_scatter.png"), dpi=130)
    plt.close(fig)


def fig_counterfactual(res, cache, out):
    cf = res.get("counterfactual", {})
    names = [n for n in cf if "x60" in cf[n]]
    if not names:
        return
    fig, axs = plt.subplots(1, 2 * len(names), figsize=(6.4 * len(names), 3.4), squeeze=False)
    for j, n in enumerate(names):
        c = PC.load_arm(n, res["arms"][n], cache)
        xs = np.array([(r["x60"]["ef"], r["ef_gt"], c[(r["partner"], rh)]["ef_gt"]) for (s, rh), r in c.items()
                       if r.get("x60") is not None and (r["partner"], rh) in c])
        ef, own, par = xs.T
        for ax, ref, lab, key in ((axs[0, 2 * j], par, "partner GT EF (inputs' owner)", "r_partner"),
                                  (axs[0, 2 * j + 1], own, "own GT EF (φ's owner)", "r_own")):
            ax.scatter(ref, ef, s=8)
            ax.plot([10, 80], [10, 80], color="0.5", lw=0.8)
            ax.set_xlabel(lab), ax.set_ylabel("x60 swept EF (%)")
            ax.set_title(f"{n}: r={cf[n]['x60'][key]:.2f} (n={cf[n]['x60']['n']})", fontsize=9)
    fig.suptitle("counterfactual: partner's 60-frame inputs queried at this subject's φ — EF should follow inputs",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "counterfactual.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = json.load(open(a.final))
    fig_paired(res, a.out)
    fig_parts(res, a.out)
    fig_ef_scatter(res, a.cache, a.out)
    fig_counterfactual(res, a.cache, a.out)
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
