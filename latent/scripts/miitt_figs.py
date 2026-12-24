#!/usr/bin/env python
"""docs/142 figures + through-plane metric from the MIITT RT transfer outputs (latent/eval_miitt_rt.py score first).

    figs/142/allz_<s>.png     all z planes at the ~ED / ~ES target (argmax / argmin LV of each arm's own curve),
                              gated + frame + every model arm, LV seg contour overlaid
    figs/142/reslice_<s>.png  long-axis reslice (z vs y through the LV centroid column) at ~ED and ~ES, per arm
    figs/142/vtc.png          LV volume over the 120 RT targets (25 ms) per arm, detected beats marked, gated EDV/ESV
    temp/owned1/miitt_rt/through_plane.json  per arm: LV-area z-profile roughness (mean |2nd diff| / mean area)
    temp/owned1/miitt_rt/refplane_fac.json   model-free: LV fractional area change on the raw RT reference plane
                                             at each model arm's detected beats (is beat-to-beat EF in the data?)

    python -m latent.scripts.miitt_figs --out temp/owned1/miitt_rt
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                   # noqa: E402
import nibabel as nib                                                             # noqa: E402
import numpy as np                                                                # noqa: E402

COHORT = "miitt"
SFX = os.environ.get("SFX", "_cinema_acdc")          # SFX= for a Task114 run (ef_seg/, rows.json)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORDER = ["gated", "frame", "R", "R336", "R518"]
COL = {"gated": "k", "frame": "0.6", "R": "tab:blue", "R336": "tab:orange", "R518": "tab:green"}


def load(out, sidx, arm, t):
    """-> image (D, H, W), LV mask (D, H, W) (nnU-Net label 1)."""
    stem = f"{COHORT}__s{sidx:03d}__{arm}__t{t:02d}"
    im = np.asarray(nib.load(f"{out}/ef_in/{stem}_0000.nii.gz").dataobj, np.float32).transpose(2, 1, 0)
    sg = np.asarray(nib.load(f"{out}/ef_seg{SFX}/{stem}.nii.gz").dataobj).transpose(2, 1, 0)
    return im, sg == 1


def roughness(lv):
    """LV-area z-profile roughness over the planes that hold LV: mean |second difference| / mean area."""
    a = lv.sum((1, 2)).astype(float)
    zs = np.nonzero(a)[0]
    if len(zs) < 3:
        return None
    a = a[zs[0]:zs[-1] + 1]
    return float(np.abs(np.diff(a, 2)).mean() / a.mean())


def crop_box(lv_any, pad=28):
    ys, xs = np.nonzero(lv_any)
    cy, cx = int(ys.mean()), int(xs.mean())
    return slice(max(0, cy - pad * 2), cy + pad * 2), slice(max(0, cx - pad * 2), cx + pad * 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--figs", default=os.path.join(ROOT, "figs", "142"))
    a = ap.parse_args()
    rows = json.load(open(os.path.join(a.out, f"rows{SFX}.json")))
    man = {m["subject"]: m for m in json.load(open(os.path.join(a.out, "ef_in", "ef_manifest.json")))["subjects"]}
    rough, refpl = {}, {}
    fig_v, axv = plt.subplots(len(rows), 1, figsize=(11, 3.2 * len(rows)))
    for k, r in enumerate(rows):
        s, sidx = r["subject"], man[r["subject"]]["sidx"]
        arms = [x for x in ORDER if x == "gated" or r["arms"].get(x, {}).get("ef") is not None]
        curves = {x: np.asarray(r["gated"]["lv_ml"] if x == "gated" else r["arms"][x]["lv_ml"]) for x in arms}
        picks = {x: (int(np.argmax(c)), int(np.argmin(c))) for x, c in curves.items()}
        vols = {x: [load(a.out, sidx, x, t) for t in picks[x]] for x in arms}
        # through-plane roughness over ALL targets per arm
        T = {x: len(c) for x, c in curves.items()}
        rough[s] = {x: float(np.nanmean([v if (v := roughness(load(a.out, sidx, x, t)[1])) is not None else np.nan
                                         for t in range(T[x])])) for x in arms}
        boxes = {x: crop_box(vols[x][0][1].any(0)) for x in arms}        # per arm: gated and RT FOVs sit differently
        # model-free check: LV area on the REAL RT reference plane (frame arm = the raw RT frame t there), per beat
        # of each model arm: fractional area change (ED area - ES area) / ED area
        ref = json.load(open(os.path.join(a.out, "recon", arms[-1], f"{s}.json")))["ref_plane"]
        area = np.array([load(a.out, sidx, "frame", t)[1][ref].sum() for t in range(T["frame"])], float)
        refpl[s] = {"ref_plane": ref, "area_px": area.tolist(),
                    "fac": {x: [(ed, es, float((area[ed] - area[es]) / area[ed] * 100)) for ed, es, _ in r["arms"][x]["beats"]]
                            for x in arms[2:]}}
        # ---- all z at ~ED / ~ES
        D = max(v[0][0].shape[0] for v in vols.values())
        fig, ax = plt.subplots(2 * len(arms), D, figsize=(1.25 * D, 1.35 * 2 * len(arms)))
        for i, x in enumerate(arms):
            ys, xs = boxes[x]
            for j, ph in enumerate(("ED", "ES")):
                im, lv = vols[x][j]
                for z in range(D):
                    q = ax[2 * i + j, z]; q.set_xticks([]); q.set_yticks([])
                    for sp in q.spines.values():
                        sp.set_visible(False)
                    if z < len(im):
                        q.imshow(im[z, ys, xs], cmap="gray", vmin=0, vmax=max(im.max(), 1e-3))
                        if lv[z].any():
                            q.contour(lv[z, ys, xs], [0.5], colors="r", linewidths=0.5)
                    if z == 0:
                        q.set_ylabel(f"{x} {ph}\nt{picks[x][j]}", fontsize=7)
                    if i == 0 and j == 0:
                        q.set_title(f"z{z}", fontsize=7)
        fig.suptitle(f"{s}: all z at ~ED / ~ES (argmax / argmin of each arm's LV curve); red = nnU-Net LV", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(a.figs, f"allz_{s}.png"), dpi=110); plt.close(fig)
        # ---- long-axis reslice through the LV centroid column
        fig, ax = plt.subplots(2, len(arms), figsize=(2.2 * len(arms), 4.8))
        for i, x in enumerate(arms):
            ys, xs = boxes[x]
            for j, ph in enumerate(("ED", "ES")):
                im, lv = vols[x][j]
                cx = xs.start + (xs.stop - xs.start) // 2
                dz = 10.0
                q = ax[j, i]; q.axis("off")
                q.imshow(im[:, ys, cx], cmap="gray", aspect=dz / 1.4, origin="lower", vmin=0, vmax=max(im.max(), 1e-3))
                if lv[:, ys, cx].any():
                    q.contour(lv[:, ys, cx].astype(float), [0.5], colors="r", linewidths=0.6)
                q.set_title(f"{x} {ph}", fontsize=8)
        fig.suptitle(f"{s}: long-axis reslice (z up = base, y across) through the LV centre column", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(a.figs, f"reslice_{s}.png"), dpi=120); plt.close(fig)
        # ---- VTC
        q = axv[k]
        ms = np.arange(len(curves[arms[1]])) * 25
        for x in arms[1:]:
            q.plot(ms, curves[x], color=COL[x], lw=1, label=f"{x} EF {r['arms'][x]['ef']:.0f}")
            for ed, es, _ in r["arms"][x]["beats"]:
                q.plot(ms[ed], curves[x][ed], "v", color=COL[x], ms=3)
                q.plot(ms[es], curves[x][es], "^", color=COL[x], ms=3)
        g = r["gated"]
        q.axhline(g["edv"], color="k", ls="--", lw=0.8, label=f"gated EDV/ESV (EF {g['ef']:.0f})")
        q.axhline(g["esv"], color="k", ls="--", lw=0.8)
        q.set_title(s, fontsize=9); q.set_ylabel("LV mL"); q.legend(fontsize=7, ncol=6, loc="upper right")
    axv[-1].set_xlabel("RT target time (ms, 25 ms / frame)")
    fig_v.tight_layout(); fig_v.savefig(os.path.join(a.figs, "vtc.png"), dpi=110); plt.close(fig_v)
    json.dump(rough, open(os.path.join(a.out, "through_plane.json"), "w"), indent=1)
    json.dump(refpl, open(os.path.join(a.out, "refplane_fac.json"), "w"), indent=1)
    for s, d in rough.items():
        print(s, "roughness", {x: round(v, 3) for x, v in d.items()})
        for x, b in refpl[s]["fac"].items():
            print(f"  {x}: beat EF {[round(e[2], 1) for e in rows[[q['subject'] for q in rows].index(s)]['arms'][x]['beats']]}"
                  f"  ref-plane FAC {[round(e[2], 1) for e in b]}")


if __name__ == "__main__":
    main()
