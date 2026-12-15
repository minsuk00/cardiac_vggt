#!/usr/bin/env python
"""Per subject: all slices side by side — GT, one-frame (selector anchors only), 16-frame writer,
and their error maps — from the volumes eval_writer2.py saved (CPU only). Picks bundles by their
writer−selector heart-PSNR gain (largest / median / smallest + one M&Ms) unless --bundles given.

    python tools/writer/render_recon_grid.py --out temp/writer/figs/recon_grid
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
import oracle_probe as P                                                          # noqa: E402

rv = P.rv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=os.path.join(ROOT, "temp", "writer", "eval2_final_main"))
    ap.add_argument("--vols", default=os.path.join(ROOT, "scratch", "writer", "eval_vols", "eval2_final_main"))
    ap.add_argument("--bundles", nargs="*", default=None, help="<cohort>/<subject> list; default = auto pick")
    ap.add_argument("--t", type=int, default=None, help="fixed target frame for all bundles (default: median-gain target)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = [json.load(open(p)) for p in sorted(glob.glob(f"{a.eval_dir}/*/*.json"))]
    gain = {f"{r['cohort']}/{r['subject']}": r["arms"]["sel_writer"]["psnr"] - r["arms"]["sel_anchor"]["psnr"] for r in recs}
    if a.bundles:
        picks = a.bundles
    else:
        order = sorted(gain, key=gain.get)
        picks = [order[-1], order[-2], order[len(order) // 2], order[0]]
        picks += [k for k in order if k.startswith("mnms") and k not in picks][:1]
    for key in picks:
        r = next(x for x in recs if f"{x['cohort']}/{x['subject']}" == key)
        coh, subj = r["cohort"], r["subject"]
        sd = os.path.join(ROOT, "scratch", "interp", "eval60", coh, "out", subj)
        man = json.load(open(f"{sd}/manifest.json"))
        Fn, D, dz = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
        ref = int(man["scatter"]["ref_plane"])
        aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz, 1.0]); shp = (256, 256, D)
        content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        m = heart & content
        gt = rv.load_bundle(sd, Fn, "gt")
        # target with the median per-target gain (representative, not cherry-picked)
        pt = r["per_target"]
        g = np.array(pt["sel_writer"]["psnr"]) - np.array(pt["sel_anchor"]["psnr"])
        ti = int(np.argsort(g)[len(g) // 2]) if a.t is None else r["targets"].index(a.t); t = r["targets"][ti]
        vd = f"{a.vols}/{coh}/{subj}"
        A = np.clip(np.load(f"{vd}/sel_anchor_t{t:02d}.npy").astype(np.float32), 0, 1) * content
        W = np.clip(np.load(f"{vd}/sel_writer_t{t:02d}.npy").astype(np.float32), 0, 1) * content
        G = gt[t]
        ys, xs = np.where(m.any(0)); y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 20, max(xs.min() - 20, 0), xs.max() + 20
        crop = lambda v: v[:, y0:y1, x0:x1]                                     # noqa: E731
        A, W, G, mc = crop(A), crop(W), crop(G), crop(m)

        def ps(v, z):
            return 10 * np.log10(1 / max(((v[z] - G[z]) ** 2)[mc[z]].mean(), 1e-10)) if mc[z].any() else np.nan
        rows = [("GT (target phase)", G, "gray", 1), ("one frame / slice (selector)", A, "gray", 1),
                ("16 frames / slice (writer)", W, "gray", 1), ("|one frame − GT|", np.abs(A - G), "magma", 0.5),
                ("|writer − GT|", np.abs(W - G), "magma", 0.5)]
        fig, axs = plt.subplots(len(rows), D, figsize=(2.2 * D, 2.4 * len(rows)))
        for i, (name, V, cmap, vmax) in enumerate(rows):
            for z in range(D):
                ax = axs[i, z]; ax.imshow(V[z], cmap=cmap, vmin=0, vmax=vmax); ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(f"z{z}" + (" (ref)" if z == ref else ""), fontsize=9)
                if i == 1:
                    ax.set_xlabel(f"{ps(A, z):.1f} dB", fontsize=8)
                if i == 2:
                    ax.set_xlabel(f"{ps(W, z):.1f} dB", fontsize=8)
                if z == 0:
                    ax.set_ylabel(name, fontsize=9)
        fig.suptitle(f"{coh}/{subj}  target t={t}  heart PSNR: one-frame {pt['sel_anchor']['psnr'][ti]:.1f} dB → writer "
                     f"{pt['sel_writer']['psnr'][ti]:.1f} dB  (bundle mean gain {gain[key]:+.1f} dB; per-slice dB under rows 2–3)", fontsize=11)
        fig.tight_layout(); fn = f"{a.out}/{coh}_{subj}_t{t:02d}.png"; fig.savefig(fn, dpi=80); plt.close(fig)
        print(fn, f"gain {gain[key]:+.2f}")


if __name__ == "__main__":
    main()
