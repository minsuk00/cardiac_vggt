#!/usr/bin/env python
"""Companion of render_warps.py: is the per-patch residual warp concentrated on the heart?
For the top-weighted NON-anchor candidate of every plane: residual-magnitude heatmap (mm) with the
heart outline, and a quiver zoomed on the heart box (arrows x20). Also prints mean |residual| inside
vs outside the heart mask for all candidates with weight > 0.1.

    python tools/writer/render_warps_heart.py --out temp/writer/figs/warps
"""
import argparse
import json
import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
import oracle_probe as P                                                          # noqa: E402
from eval_writer import SEL_RUN, load_writer                                      # noqa: E402
from frame_selector.model import FrozenPatchEmbed                                 # noqa: E402
from frame_selector.predict import embed_all, load_selector, select_from_tokens   # noqa: E402
from writer import train as WT                                                    # noqa: E402

rv = P.rv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "temp", "writer", "snap_w_d4_selcand_recon_s6000"))
    ap.add_argument("--bundle", default="acdc_af60/out/ACDC_patient102")
    ap.add_argument("--t", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    vggt, cfg = rv.load_model_from_run(os.path.join(ROOT, P.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    emb = FrozenPatchEmbed(vggt).to(dev)
    sel = load_selector(SEL_RUN, dev)
    writer, wa = load_writer(a.run, dev)
    k = int(wa["k"])
    sd = os.path.join(ROOT, "scratch", "interp", "eval60", a.bundle)
    man = json.load(open(f"{sd}/manifest.json"))
    Fn, D, dz = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
    ref = int(man["scatter"]["ref_plane"])
    breath_np = rv.load_bundle(sd, Fn, "breath")
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz, 1.0])
    heart = P.load_canon(f"{sd}/mask_heart.nii.gz", (256, 256, D), aff).transpose(2, 1, 0) > 0.5   # (D,H,W)
    bundle = torch.from_numpy(breath_np).to(dev)
    t = a.t
    o = P.oracle_tables(man, [t])
    tok = embed_all(emb, breath_np, dev)
    sel_tab = select_from_tokens(sel, tok, ref, dz)
    pos = np.asarray(man["rhythm"]["pos_per_plane"], float); ref_pos = np.asarray(man["rhythm"]["ref_pos"], float)
    anchor = sel_tab[t].copy(); anchor[ref] = t
    with tempfile.TemporaryDirectory() as tmp:
        dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
        b = dset.get_data(seq_index=rv.name_seed(man.get("source"), a.bundle.split("/")[-1]), img_per_seq=dset.num_slices)
        b.pop("images", None); b.pop("images_splat", None)
        ep = {"bundle": bundle, "anchor": anchor.copy(), "ref": ref, "f_ref": t, "dz": dz, "pos": pos,
              "disp": o["disp"], "target": ref_pos[t], "tok_all": tok}
        ep = WT.selector_candidates(sel, emb, ep, k, dev)
        for z in range(D):
            if ep["cand"][z, 0] != anchor[z]:
                rest = [f for f in ep["cand"][z] if f != anchor[z]][:k - 1]
                ep["cand"][z] = [anchor[z]] + rest
        ep["anchor"] = anchor.copy()
        with torch.no_grad():
            out = WT.run_writer(vggt, emb, writer, b, ep, dev, train=False)
    mm = np.array(WT.MM_PER_NORM)
    score = out["score"].view(D, k).cpu().numpy()
    w = np.exp(score - score.max(1, keepdims=True))
    res = (out["res"].view(D, k, 37, 37, 3).cpu().numpy() - out["rigid"].view(D, k, 1, 1, 3).cpu().numpy()) * mm
    mag = np.linalg.norm(res, axis=-1)                                           # (D, K, 37, 37) mm
    cand = ep["cand"]
    dphi = o["dphi"][0][np.arange(D)[:, None], cand]
    # heart mask on the 37x37 patch grid
    hp = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(heart.astype(np.float32))[:, None], 37)[:, 0].numpy() > 0.3
    ins, outs = [], []
    for z in range(D):
        for j in range(1, k):
            if w[z, j] > 0.1 and hp[z].any():
                ins.append(mag[z, j][hp[z]].mean()); outs.append(mag[z, j][~hp[z]].mean())
    print(f"used candidates (w>0.1): n={len(ins)}  mean |residual| inside heart {np.mean(ins):.2f} mm, outside {np.mean(outs):.2f} mm, "
          f"max over heart patches {max(mag[z, j][hp[z]].max() for z in range(D) for j in range(1, k) if w[z, j] > 0.1 and hp[z].any()):.2f} mm")
    planes = [z for z in range(D) if z != ref and heart[z].any()]
    fig, axs = plt.subplots(len(planes), 3, figsize=(12, 4 * len(planes)))
    gy, gx = np.mgrid[0:37, 0:37]
    px = (gx + 0.5) * 256 / 37; py = (gy + 0.5) * 256 / 37
    for r, z in enumerate(planes):
        j = 1 + int(np.argmax(w[z, 1:]))                                          # top-weighted non-anchor
        img = breath_np[cand[z, j], z]
        ys, xs = np.where(heart[z]); y0, y1, x0, x1 = ys.min() - 15, ys.max() + 15, xs.min() - 15, xs.max() + 15
        ax = axs[r, 0]; ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.contour(heart[z], levels=[0.5], colors="r", linewidths=0.8)
        ax.set_title(f"z{z} f{cand[z, j]} w={w[z, j]:.2f} phase err {dphi[z, j]:.1f}/12", fontsize=9); ax.axis("off")
        ax = axs[r, 1]; im = ax.imshow(mag[z, j], cmap="magma", vmin=0, vmax=max(0.5, mag[z, j].max()), extent=(0, 256, 256, 0))
        ax.contour(heart[z], levels=[0.5], colors="c", linewidths=0.8); ax.set_title(f"|residual| mm (max {mag[z, j].max():.2f})", fontsize=9); ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax = axs[r, 2]; ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.contour(heart[z], levels=[0.5], colors="r", linewidths=0.8)
        u, v = res[z, j, :, :, 0] / 1.4, res[z, j, :, :, 1] / 1.4
        ax.quiver(px, py, u, v, color="cyan", angles="xy", scale_units="xy", scale=0.05, width=0.006)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_title("heart zoom, arrows x20", fontsize=9); ax.axis("off")
    fig.suptitle(f"{a.bundle} t={t}: top-weighted non-anchor candidate per plane — per-patch residual warp", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{a.out}/warps_heart_{a.bundle.split('/')[-1]}_t{t:02d}.png", dpi=90); plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
