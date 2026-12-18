"""Looping GIF of all 12 on-disk phases (t0..t11, then back to t0) for 3 z-planes (apical / mid / basal third) of
train subjects, heart-ROI cropped: a cine that does not close into one cycle jumps visibly at t11 -> t0.
One row per subject, one column per z-plane; the frame index is printed on every tile.
    python latent/scripts/cycle_gif.py <out.gif> <id> [<id> ...]
"""
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
S = 160          # tile size (px)


def main():
    out, ids = sys.argv[1], sys.argv[2:]
    m = pd.read_csv(f"{ROOT}/inputs_traingt_manifest.csv")
    tiles = []   # tiles[row][col] = list of 12 uint8 frames
    for sid in ids:
        g = m[m.id == sid].sort_values("t")
        roi = np.asarray(nib.load(g.roi.iloc[0]).dataobj) > 0
        nz = np.nonzero(roi)
        x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
        zs = sorted(set(nz[2]))
        zs = [zs[len(zs) // 5], zs[len(zs) // 2], zs[4 * len(zs) // 5]]
        I = [np.asarray(nib.load(p).dataobj, float) for p in g.inp]
        lo, hi = np.percentile(np.stack(I)[:, roi], [1, 99.5])
        row = []
        for z in zs:
            fr = []
            for im in I:
                a = np.clip((im[x0:x1, y0:y1, z].T - lo) / (hi - lo), 0, 1)
                fr.append(np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((S, S))))
            row.append(fr)
        tiles.append(row)
    LW, TH = 330, 22     # label column width, header height
    frames = []
    for t in range(12):
        canvas = Image.new("L", (LW + 3 * S, TH + len(ids) * S), 0)
        d = ImageDraw.Draw(canvas)
        d.text((LW + 4, 4), f"t{t}" + ("   (next frame loops back to t0)" if t == 11 else ""), fill=255)
        for r, sid in enumerate(ids):
            d.text((4, TH + r * S + S // 2 - 6), sid.replace("CMRx25_", ""), fill=255)
            for c in range(3):
                canvas.paste(Image.fromarray(tiles[r][c][t]), (LW + c * S, TH + r * S))
        frames.append(canvas)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=[100] * 11 + [400], loop=0)


if __name__ == "__main__":
    main()
