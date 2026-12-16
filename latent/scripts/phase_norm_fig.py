#!/usr/bin/env python
"""docs/148: how the Pvol label is built, as a figure. Real LV curves from latent/phase_lv_curves.json.
Row 1: two subjects, LV volume (mL) -> fill fraction f = (v - min) / (max - min) -> phi (systole 0.5(1-f),
diastole 0.5 + 0.5 f) via latent.phase_label.phi. Row 2: a subject whose diastolic curve dips (seg noise), raw phi vs
a monotone f (running max in diastole, running min in systole) - the proposed fix, not what was trained.
    python latent/scripts/phase_norm_fig.py --out temp/p146/figs/phi_normalisation.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import latent.phase_label as PL

C1, C2, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#8a8a8a"   # dataviz slots 1-2 (validated), text inks
A = "ACDC_sax/ACDC_patient002"
B = "CMRxRecon2023/Cine_combined/CMRx23_Train_P008"
FOLD = "ACDC_sax/ACDC_patient082"


def curves(v, n=241):
    """Dense positions from ED (u = 0..12) -> (u, volume, f, phi_vol, es_u)."""
    v = np.asarray(v, float)
    ed, es = int(v.argmax()), int(v.argmin())
    u = np.linspace(0, 12, n)
    vol = PL._interp(v, ed + u)
    f = (vol - v.min()) / (v.max() - v.min())
    phi = PL.phi(v, ed + u, "vol")
    phi[-1] = 1.0                                                     # draw the cycle's end at 1, not wrapped to 0
    return u, vol, f, phi, (es - ed) % 12


def monotone_f(u, f, es_u):
    sys_ = u < es_u
    fm = f.copy()
    fm[sys_] = np.minimum.accumulate(f[sys_])
    fm[~sys_] = np.maximum.accumulate(f[~sys_])
    return fm


def monotone_phi(u, f, es_u):
    fm = monotone_f(u, f, es_u)
    return np.where(u < es_u, 0.5 * (1 - fm), 0.5 + 0.5 * fm)


def style(ax, ylabel, ylim=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.set_xlabel("time from ED (cine phase)", color=MUTED, fontsize=8)
    ax.set_xlim(0, 12)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = json.load(open(PL.TABLE))
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.6), dpi=130)
    for key, col, name in ((A, C1, "A"), (B, C2, "B")):
        u, vol, f, phi, esu = curves(t[key])
        for k, y in enumerate((vol, f, phi)):
            ax[0, k].plot(u, y, color=col, lw=2)
            ax[0, k].plot([esu], [np.interp(esu, u, y)], "o", ms=8, color=col, mec="white", mew=2)
        ax[0, 0].text(12.1, vol[-1], f"{name}  {vol.max():.0f}→{vol.min():.0f} mL", color=INK, fontsize=8, va="center")
    style(ax[0, 0], "LV volume (mL)")
    style(ax[0, 1], "f = (v − min) / (max − min)", (-0.05, 1.05))
    style(ax[0, 2], "φ", (-0.05, 1.05))
    ax[0, 2].axhline(0.5, color=MUTED, lw=0.8, ls=":")
    for y, s in ((0, "ED"), (0.5, "ES"), (1, "ED")):
        ax[0, 2].text(12.15, y, s, color=INK, fontsize=8, va="center")
    ax[0, 2].text(0.3, 0.85, "systole: φ = 0.5(1 − f)", color=MUTED, fontsize=8)
    ax[0, 2].text(6.8, 0.15, "diastole: φ = 0.5 + 0.5 f", color=MUTED, fontsize=8)
    ax[0, 0].set_title("① own LV curve", loc="left", fontsize=10, color=INK)
    ax[0, 1].set_title("② ÷ own range → 0..1", loc="left", fontsize=10, color=INK)
    ax[0, 2].set_title("③ systole → 0..0.5, diastole → 0.5..1", loc="left", fontsize=10, color=INK)

    u, vol, f, phi, esu = curves(t[FOLD])
    ax[1, 0].plot(u, f, color=C1, lw=2)
    ax[1, 0].plot(u, monotone_f(u, f, esu), color=INK, lw=1, ls="--")
    style(ax[1, 0], "f", (-0.05, 1.05))
    ax[1, 0].set_title("④ seg-noise dip in diastole", loc="left", fontsize=10, color=INK)
    ax[1, 1].plot(u, phi, color=C1, lw=2, label="φ now")
    ax[1, 1].plot(u, monotone_phi(u, f, esu), color=INK, lw=1, ls="--", label="φ monotone")
    style(ax[1, 1], "φ", (-0.05, 1.05))
    ax[1, 1].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1, 1].set_title("⑤ φ goes backward → monotone fix", loc="left", fontsize=10, color=INK)
    for key, col, ls, lw in ((A, C1, "-", 4), (B, C2, "--", 2)):
        u, vol, f, phi, esu = curves(t[key])
        o = np.argsort(phi)
        ax[1, 2].plot(phi[o], f[o], color=col, ls=ls, lw=lw)
    style(ax[1, 2], "f (LV fill state)", (-0.05, 1.05))
    ax[1, 2].set_xlim(0, 1)
    ax[1, 2].set_xlabel("φ", color=MUTED, fontsize=8)
    ax[1, 2].set_title("⑥ f vs φ: identical by definition", loc="left", fontsize=10, color=INK)
    ax[1, 2].text(0.5, 0.9, "A ━  B ╌", color=INK, fontsize=8, ha="center")
    fig.text(0.01, 0.005, "A: big, low-EF heart (ACDC_patient002)   B: small, normal heart (CMRx23_Train_P008)   "
             "④⑤: ACDC_patient082   dashed in ④⑤ = proposed fix, not trained", fontsize=8, color=MUTED)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
