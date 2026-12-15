#!/usr/bin/env python
"""Visualise the writer's per-frame rigid shift and per-patch residual warp on one test bundle
(docs/134 §14 mechanism): for one target, every plane's candidates sorted by score, the frame,
its score / true phase error / true breathing |dz|, the rigid shift (mm) and the per-patch residual
field (quiver, mm, 37x37 grid) + a histogram of residual magnitudes over all candidates.

    python tools/writer/render_warps.py --run temp/writer/snap_w_d4_selcand_recon_s6000 --out temp/writer/figs/warps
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
    ap.add_argument("--n-cand", type=int, default=4, help="candidates per plane to draw (top by score)")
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
    rigid = out["rigid"].view(D, k, 3).cpu().numpy() * mm                     # mm (x, y, z)
    res = (out["res"].view(D, k, 37, 37, 3).cpu().numpy() - out["rigid"].view(D, k, 1, 1, 3).cpu().numpy()) * mm
    cand = ep["cand"]
    dphi = o["dphi"][0][np.arange(D)[:, None], cand]                           # (D, K) phases /12
    dzt = o["dz"][np.arange(D)[:, None], cand]                                 # (D, K) true |dz| mm
    shift = o["disp"][np.arange(D)[:, None], cand][..., ::-1]                   # (D, K, 3) x,y,z mm
    planes = [z for z in range(D) if z != ref]
    nrow, ncol = len(planes), a.n_cand
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow))
    axs = np.atleast_2d(axs)
    gy, gx = np.mgrid[0:37, 0:37]
    px = (gx + 0.5) * 256 / 37; py = (gy + 0.5) * 256 / 37
    for r, z in enumerate(planes):
        order = np.argsort(-score[z])[:ncol]                                   # top by score (anchor usually first)
        for c, j in enumerate(order):
            ax = axs[r, c]
            img = breath_np[cand[z, j], z]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            if j > 0:
                u, v = res[z, j, :, :, 0] / 1.4, res[z, j, :, :, 1] / 1.4       # mm -> px (1.4 mm/px)
                ax.quiver(px, py, u, v, color="cyan", angles="xy", scale_units="xy", scale=0.2, width=0.004)
                rs = rigid[z, j]; ts = shift[z, j]
                sub = (f"rigid pred ({rs[0]:+.1f},{rs[1]:+.1f},{rs[2]:+.1f}) mm | true ({ts[0]:+.1f},{ts[1]:+.1f},{ts[2]:+.1f})\n"
                       f"res |mean| {np.linalg.norm(res[z, j], axis=-1).mean():.2f} mm (x5 drawn)")
            else:
                sub = "ANCHOR (trunk delta, no writer warp)"
            w = np.exp(score[z, j] - score[z].max())
            ax.set_title(f"z{z} f{cand[z, j]}  score {score[z, j]:+.2f} (w {w:.2f})\n"
                         f"phase err {dphi[z, j]:.1f}/12  true |dz| {dzt[z, j]:.1f} mm\n{sub}", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{a.bundle} target t={t}: top-{ncol} candidates per plane by writer score; cyan = per-patch residual warp (x5)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{a.out}/warps_{a.bundle.split('/')[-1]}_t{t:02d}.png", dpi=90); plt.close(fig)
    # magnitudes over all non-anchor candidates
    mag = np.linalg.norm(res[:, 1:], axis=-1).reshape(-1)
    rmag = np.linalg.norm(rigid[:, 1:], axis=-1).reshape(-1)
    tmag = np.linalg.norm(shift[:, 1:], axis=-1).reshape(-1)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    axs[0].hist(mag, bins=50); axs[0].set_title(f"per-patch residual |warp| mm (all patches, non-anchor)\nmedian {np.median(mag):.2f}, p99 {np.percentile(mag, 99):.2f}")
    axs[1].hist(rmag, bins=30, alpha=.7, label="predicted rigid"); axs[1].hist(tmag, bins=30, alpha=.5, label="true breathing shift"); axs[1].legend(); axs[1].set_title("per-frame |shift| mm")
    axs[2].scatter(dzt[:, 1:].reshape(-1), score[:, 1:].reshape(-1), s=8); axs[2].set_xlabel("true |dz| mm"); axs[2].set_ylabel("writer score"); axs[2].set_title("score vs breathing")
    fig.tight_layout(); fig.savefig(f"{a.out}/warp_stats_{a.bundle.split('/')[-1]}_t{t:02d}.png", dpi=100); plt.close(fig)
    print(f"wrote {a.out}; residual median {np.median(mag):.2f} mm, p99 {np.percentile(mag, 99):.2f} mm; rigid median {np.median(rmag):.2f} vs true {np.median(tmag):.2f} mm")


if __name__ == "__main__":
    main()
