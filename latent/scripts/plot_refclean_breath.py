"""docs/143: per target frame, the reference frame's breathing shift vs the LV volume error (original model,
original vs breathing-free reference). Same subjects/rhythm as the bundles.

    PYTHONPATH=. python latent/scripts/plot_refclean_breath.py SUBJ:RH [SUBJ:RH ...]   # -> figs/143_spike_vs_breathing.png
"""
import glob
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation.src.engine.build_af_bundle import DT, T_BREATH, breathing_model  # noqa: E402
from training.data.respiratory import lujan_displacement  # noqa: E402

E, B = "temp/owned1/iter_eval3", "scratch/interp/eval60"


def curve(cell, subj, rh):
    r = [x for x in json.load(open(f"{E}/{cell}/ef_{rh}/rows.json")) if x["subject"] == subj][0]
    return np.asarray(r["arms"]["m60"]["lv_ml"], float), np.asarray(r["arms"]["gt"]["lv_ml"], float)


def ref_shift(subj, rh):
    """Signed through-plane shift (mm, + = toward base) of the reference frame used for each target frame."""
    f = [p for p in glob.glob(f"{E}/R_rerun_normal/test/*_{rh}/{subj}.json")][0]
    man = json.load(open(f"{B}/{json.load(open(f))['cohort']}/out/{subj}/manifest.json"))
    ref = int(man["scatter"]["ref_plane"])
    u, amp, r0, n, _ = breathing_model(man)
    return np.array([u[0] * amp * float(lujan_displacement(float((r0[ref] + k * DT / T_BREATH) % 1.0), 1.0, n=n))
                     for k in range(60)])


cases = [a.split(":") for a in sys.argv[1:]]
fig, axs = plt.subplots(3, len(cases), figsize=(7 * len(cases), 7.5), sharex=True, squeeze=False,
                        gridspec_kw=dict(height_ratios=[1, 1.6, 1.2]))
t = np.arange(60)
for j, (subj, rh) in enumerate(cases):
    dz = ref_shift(subj, rh)
    pn, g = curve("R_rerun_normal", subj, rh)
    pc, _ = curve("R_rerun_clean", subj, rh)
    a0, a1, a2 = axs[:, j]
    a0.fill_between(t, 0, dz, color="#9c9c9c", alpha=0.5, lw=0)
    a0.plot(t, dz, color="#666666", lw=1.5)
    a0.set_ylabel("reference shift\n(mm, toward base)", fontsize=9)
    a0.set_title(f"{subj} ({rh})", fontsize=10, loc="left")
    a1.plot(t, g, color="#191919", lw=2.2, label="ground truth")
    a1.plot(t, pn, color="#257de0", lw=1.6, label="original model, original (breathing) ref")
    a1.plot(t, pc, color="#f47230", lw=1.6, label="original model, breathing-free ref")
    a1.set_ylabel("LV volume (ml)", fontsize=9)
    a2.axhline(0, color="#666666", lw=0.8)
    a2.plot(t, pn - g, color="#257de0", lw=1.6)
    a2.plot(t, pc - g, color="#f47230", lw=1.6)
    a2.set_ylabel("volume error\npred − GT (ml)", fontsize=9)
    a2.set_xlabel("target frame (each reconstructed with the reference frame at that time)", fontsize=9)
    for ax in (a0, a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.yaxis.grid(True, color="#e6e6e6")
        ax.set_axisbelow(True)
    print(subj, rh, "corr(|err| diff, dz)", round(np.corrcoef(dz, np.abs(pn - g) - np.abs(pc - g))[0, 1], 2))
axs[1, 0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5 * len(cases), 1.22), ncol=3)
fig.tight_layout()
fig.savefig("figs/143_spike_vs_breathing.png", dpi=150)
