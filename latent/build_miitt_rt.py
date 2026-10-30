#!/usr/bin/env python
"""docs/142: MIITT real-time (RT) + gated cine -> canonical inputs for the vote's RT transfer test.

RT  : scratch/data/MIITT/nifti/<s>/realtime/sax/4d_recon.nii.gz (128², 2.3 mm, dz 10, 180 frames x 25 ms), converted
      from imagesRT.mat by tools/convert_miitt_to_nifti.py. -> run_vggt_rt.build_rt_bundle (canonical 1.4 mm / 256²,
      0.5/99.9 pct normalization): (F, D, 256, 256).
Gated: .../gated/sax/4d_recon.nii.gz (1.5 mm, dz 10, 30 phases, ECG-gated breath-hold) -> the same in-plane resample
      and normalization, all 30 phases (the reference EF needs the true ES; MIITT_sax keeps only 12).
Both headers are LPS but synthetic (diagonal, origin 0): no scanner positions. So slice correspondence is checked from
the IMAGES: per-z NCC of the time-mean RT vs time-mean gated stack (each in-plane mean / std normalized) over every
(order, z offset); the identity (same order, offset 0) must win by a margin. A flipped RT stack is the fault case and
must be rejected. Renders all z side by side -> figs/142/geom_<s>.png.

    python -m latent.build_miitt_rt --out temp/owned1/miitt_rt/inputs
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "engine"), os.path.join(ROOT, "evaluation")]
import run_vggt_rt as rt                                                         # noqa: E402

SUBJECTS = ["Volunteer1", "Volunteer2", "Patient_2024Jan04_Cardiomyopathy_AFib"]
NIFTI = os.path.join(ROOT, "scratch", "data", "MIITT", "nifti")
GATED_MM = 1.5
MARGIN = 0.05                                    # best same-order NCC must beat the best reversed-order NCC by this


def canon(slice2d, mm):
    """One slice -> canonical 256² at 1.4 mm (bilinear + centre crop/pad), as run_vggt_rt.to_canonical_inplane."""
    H, W = slice2d.shape
    sh, sw = int(round(H * mm / rt.rv.INPLANE_MM)), int(round(W * mm / rt.rv.INPLANE_MM))
    r = F.interpolate(torch.from_numpy(slice2d)[None, None].float(), size=(sh, sw), mode="bilinear", align_corners=True)[0, 0]
    out = torch.zeros(256, 256)
    y0s, x0s, y0d, x0d = max(0, (sh - 256) // 2), max(0, (sw - 256) // 2), max(0, (256 - sh) // 2), max(0, (256 - sw) // 2)
    hh, ww = min(sh, 256), min(sw, 256)
    out[y0d:y0d + hh, x0d:x0d + ww] = r[y0s:y0s + hh, x0s:x0s + ww]
    return out.numpy()


def gated_bundle(path):
    """Gated NIfTI (X,Y,Z,T) -> (T, D, 256, 256) in [0,1], normalized as build_rt_bundle (0.5/99.9 pct of > 0)."""
    cine = np.transpose(nib.load(path).get_fdata().astype(np.float32), (3, 2, 1, 0))
    nz = cine[cine > 0]
    lo, hi = float(np.percentile(nz, rt.PCT_LO)), float(np.percentile(nz, rt.PCT_HI))
    return np.stack([[canon(np.clip((cine[t, z] - lo) / (hi - lo), 0, 1), GATED_MM) for z in range(cine.shape[1])]
                     for t in range(cine.shape[0])]).astype(np.float32)


def znorm(st):
    """(D, H, W) -> per-slice mean / std normalized over the central 160² (both FOVs cover it)."""
    c = st[:, 48:208, 48:208]
    return (c - c.mean((1, 2), keepdims=True)) / (c.std((1, 2), keepdims=True) + 1e-6)


def alignments(rt_mean, g_mean):
    """NCC of RT plane z vs gated plane (order(z) + off), averaged over the overlapping planes, for every
    order in (same, reversed) and every offset that keeps all RT planes inside the gated stack.
    Returns {(order, off): ncc}."""
    a, b = znorm(rt_mean), znorm(g_mean)
    Dr, Dg = len(a), len(b)
    out = {}
    for order in ("same", "rev"):
        aa = a if order == "same" else a[::-1]
        for off in range(-2, Dg - Dr + 3):
            zs = [z for z in range(Dr) if 0 <= z + off < Dg]
            if len(zs) >= Dr - 2:
                out[(order, off)] = float(np.mean([(aa[z] * b[z + off]).mean() for z in zs]))
    return out


def check_order(rt_mean, g_mean, want_off):
    """Slice ORDER test: the best same-order alignment must beat the best reversed one by MARGIN. The z offset is
    advisory only: RT vs gated contrast / FOV differ, so NCC barely separates adjacent planes (docs/142 §2:
    renders show offset 0 for the volunteers where NCC prefers +2)."""
    al = alignments(rt_mean, g_mean)
    best = max(al, key=al.get)
    same = max(v for k, v in al.items() if k[0] == "same")
    rev = max(v for k, v in al.items() if k[0] == "rev")
    return same - rev >= MARGIN, best, al


def render(path, rt_b, g_b, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rm, gm = rt_b.mean(0), g_b.mean(0)
    D = max(len(rm), len(gm))
    fig, ax = plt.subplots(4, D, figsize=(1.6 * D, 7.2))
    rows = [("RT frame 0", rt_b[0]), ("RT mean", rm), ("gated ph 0", g_b[0]), ("gated mean", gm)]
    for r, (name, st) in enumerate(rows):
        for z in range(D):
            a = ax[r, z]; a.axis("off")
            if z < len(st):
                a.imshow(st[z, 40:216, 40:216] ** 0.7, cmap="gray", vmin=0, vmax=1)
                a.set_title(f"{name}\nz{z}" if z == 0 else f"z{z}", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--figs", default=os.path.join(ROOT, "figs", "142"))
    ap.add_argument("--subjects", nargs="+", default=SUBJECTS)
    a = ap.parse_args()
    os.makedirs(a.figs, exist_ok=True)
    for s in a.subjects:
        rp, gp = (os.path.join(NIFTI, s, k, "sax", "4d_recon.nii.gz") for k in ("realtime", "gated"))
        hr, hg = nib.load(rp), nib.load(gp)
        zr, zg = (float(h.header.get_zooms()[2]) for h in (hr, hg))
        assert nib.aff2axcodes(hr.affine) == nib.aff2axcodes(hg.affine) == ("L", "P", "S"), s
        assert zr == zg == 10.0, (s, zr, zg)
        rt_b = rt.build_rt_bundle(rp)                                  # (F, D, 256, 256)
        g_b = gated_bundle(gp)                                         # (30, Dg, 256, 256)
        Dr, Dg = rt_b.shape[1], g_b.shape[1]
        want = (Dg - Dr) // 2                                          # central overlap when D differs
        ok, best, al = check_order(rt_b.mean(0), g_b.mean(0), want)
        okf, bestf, _ = check_order(rt_b.mean(0)[::-1].copy(), g_b.mean(0), want)   # fault case: flipped RT
        print(f"{s}: RT {rt_b.shape} gated {g_b.shape} dz {zr} | identity NCC {al.get(('same', want), float('nan')):.3f} "
              f"best {best} {al[best]:.3f} -> {'OK' if ok else 'FAIL'} | flipped-RT fault case "
              f"{'caught' if not okf else 'NOT CAUGHT'} (best {bestf})", flush=True)
        render(os.path.join(a.figs, f"geom_{s}.png"), rt_b, g_b,
               f"{s}: RT (2.3 mm, 180 fr) vs gated (1.5 mm, 30 ph), canonical 1.4 mm; identity NCC "
               f"{al.get(('same', want), float('nan')):.3f}, best {best}")
        od = os.path.join(a.out, s)
        os.makedirs(od, exist_ok=True)
        np.save(os.path.join(od, "rt.npy"), rt_b.astype(np.float16))
        np.save(os.path.join(od, "gated.npy"), g_b.astype(np.float16))
        json.dump({"subject": s, "rt_path": rp, "gated_path": gp, "rt_shape": list(rt_b.shape), "gated_shape": list(g_b.shape),
                   "dz_mm": zr, "frame_ms": rt.FRAME_MS, "gated_offset": want, "order_ok": ok, "fault_caught": not okf,
                   "alignments": {f"{k[0]}{k[1]:+d}": v for k, v in al.items()}},
                  open(os.path.join(od, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
