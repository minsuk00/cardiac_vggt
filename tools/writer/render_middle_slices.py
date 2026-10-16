#!/usr/bin/env python
"""Gallery of MIDDLE slices (not the end planes, not next-to-end, not the reference plane) from the
saved final-test volumes: the n largest writer gains and the n largest writer losses across all 40
bundles x 12 targets. Columns: GT, one-frame (selector anchors), writer, anchor coverage, |1f-GT|, |writer-GT|.

    python tools/writer/render_middle_slices.py --out temp/writer/figs/middle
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
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = []
    for jp in sorted(glob.glob(f"{a.eval_dir}/*/*.json")):
        r = json.load(open(jp)); coh, subj = r["cohort"], r["subject"]
        sd = os.path.join(ROOT, "scratch", "interp", "eval60", coh, "out", subj)
        man = json.load(open(f"{sd}/manifest.json"))
        Fn, D, dz = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"]); ref = int(man["scatter"]["ref_plane"])
        aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz, 1.0]); shp = (256, 256, D)
        content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        m = heart & content; gt = rv.load_bundle(sd, Fn, "gt")
        vd = f"{a.vols}/{coh}/{subj}"
        for t in r["targets"]:
            W = np.clip(np.load(f"{vd}/sel_writer_t{t:02d}.npy").astype(np.float32), 0, 1) * content
            A = np.clip(np.load(f"{vd}/sel_anchor_t{t:02d}.npy").astype(np.float32), 0, 1) * content
            C0 = np.load(f"{vd}/sel_C0_t{t:02d}.npy").astype(np.float32)
            for z in range(2, D - 2):
                if z == ref or not m[z].any():
                    continue
                pa = 10 * np.log10(1 / max(((A[z] - gt[t, z]) ** 2)[m[z]].mean(), 1e-10))
                pw = 10 * np.log10(1 / max(((W[z] - gt[t, z]) ** 2)[m[z]].mean(), 1e-10))
                items.append((pw - pa, pa, pw, coh, subj, t, z, D, ref, gt[t, z], A[z], W[z], C0[z], m[z],
                              float((C0[z][m[z]] < 0.5).mean())))
    items.sort(key=lambda x: x[0])
    sel = [("largest writer GAINS on middle slices", items[::-1][:a.n]), ("largest writer LOSSES on middle slices", items[:a.n])]
    for title, rows in sel:
        fig, axs = plt.subplots(len(rows), 6, figsize=(16, 2.7 * len(rows)))
        for i, (g, pa, pw, coh, subj, t, z, D, ref, G, A, W, C0, mz, hole) in enumerate(rows):
            ys, xs = np.where(mz); y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 20, max(xs.min() - 20, 0), xs.max() + 20
            c = lambda v: v[y0:y1, x0:x1]                                       # noqa: E731
            panels = [(f"GT  {coh}/{subj[:18]}\nt={t} z={z}/{D-1} (ref z{ref})", c(G), "gray", 1),
                      (f"one frame  {pa:.1f} dB", c(A), "gray", 1), (f"writer  {pw:.1f} dB ({g:+.1f})", c(W), "gray", 1),
                      (f"anchor coverage (hole {hole:.0%})", np.clip(c(C0), 0, 1), "viridis", 1),
                      ("|one frame − GT|", np.abs(c(A) - c(G)), "magma", 0.5), ("|writer − GT|", np.abs(c(W) - c(G)), "magma", 0.5)]
            for j, (nm, im, cmap, vmax) in enumerate(panels):
                ax = axs[i, j]; ax.imshow(im, cmap=cmap, vmin=0, vmax=vmax); ax.contour(c(mz), levels=[0.5], colors="r", linewidths=0.4)
                ax.set_title(nm, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(title + " (all 40 bundles x 12 targets; middle = z in [2, D-3], not the reference plane)", fontsize=11)
        fig.tight_layout(); fn = f"{a.out}/middle_{'gains' if 'GAIN' in title else 'losses'}.png"; fig.savefig(fn, dpi=80); plt.close(fig)
        print(fn)
    g = np.array([x[0] for x in items]); h = np.array([x[-1] for x in items])
    print(f"middle slice-targets: n={len(g)}, mean gain {g.mean():+.2f} dB, median {np.median(g):+.2f}, worse in {np.mean(g < 0):.0%}; "
          f"gain when anchor hole<5%: {g[h < 0.05].mean():+.2f} (n={int((h < 0.05).sum())}), hole>=30%: {g[h >= 0.3].mean():+.2f} (n={int((h >= 0.3).sum())})")


if __name__ == "__main__":
    main()
