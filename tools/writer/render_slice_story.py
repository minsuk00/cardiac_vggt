#!/usr/bin/env python
"""One slice, end to end: the reference frame (slot 0, plane ref, frame t), the selector's anchor
for plane z, all 16 candidates with the writer's score / weight / true phase error / true |dz|,
the anchors-only recon at plane z, the writer recon at plane z, and the GT at plane z.

    python tools/writer/render_slice_story.py --z 4 --t 5 --out temp/writer/figs/story
(z defaults to the plane next to the reference plane.)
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
    ap.add_argument("--z", type=int, default=None)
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
    z = a.z if a.z is not None else (ref + 1 if ref + 1 < D else ref - 1)
    breath_np = rv.load_bundle(sd, Fn, "breath"); gt = rv.load_bundle(sd, Fn, "gt")
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz, 1.0])
    heart = P.load_canon(f"{sd}/mask_heart.nii.gz", (256, 256, D), aff).transpose(2, 1, 0) > 0.5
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
        for zz in range(D):
            if ep["cand"][zz, 0] != anchor[zz]:
                rest = [f for f in ep["cand"][zz] if f != anchor[zz]][:k - 1]
                ep["cand"][zz] = [anchor[zz]] + rest
        ep["anchor"] = anchor.copy()
        with torch.no_grad():
            out = WT.run_writer(vggt, emb, writer, b, ep, dev, train=False)
    score = out["score"].view(D, k).cpu().numpy()
    w = np.exp(score - score.max(1, keepdims=True))
    cand = ep["cand"]
    dphi = o["dphi"][0][np.arange(D)[:, None], cand]; dzt = o["dz"][np.arange(D)[:, None], cand]
    V0, V, C0 = out["V0"].cpu().numpy(), out["V"].cpu().numpy(), out["C0"].cpu().numpy()
    ys, xs = np.where(heart[z]); y0, y1, x0, x1 = max(ys.min() - 30, 0), ys.max() + 30, max(xs.min() - 30, 0), xs.max() + 30
    crop = lambda im: im[y0:y1, x0:x1]                                           # noqa: E731
    def psnr(v):
        m = heart[z]
        return 10 * np.log10(1.0 / max(((np.clip(v, 0, None) - gt[t, z]) ** 2)[m].mean(), 1e-10))
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(4, 8)
    top = [("REFERENCE slot: plane %d frame %d\n(target phase %.1f)" % (ref, t, ref_pos[t]), breath_np[t, ref]),
           ("ANCHOR plane %d: selector pick frame %d\nphase err %.1f/12, true |dz| %.1f mm, w=%.2f" % (z, cand[z, 0], dphi[z, 0], dzt[z, 0], w[z, 0]), breath_np[cand[z, 0], z]),
           ("anchors-only recon plane %d\n(holes black) PSNR %.1f" % (z, psnr(V0[z])), np.clip(V0[z], 0, 1)),
           ("WRITER recon plane %d\nPSNR %.1f" % (z, psnr(V[z])), np.clip(V[z], 0, 1)),
           ("GT plane %d at target phase" % z, gt[t, z]),
           ("|writer - GT|", np.abs(np.clip(V[z], 0, 1) - gt[t, z])),
           ("|anchors-only - GT|", np.abs(np.clip(V0[z], 0, 1) - gt[t, z])),
           ("anchor-only coverage C0\n(hole = C0<0.5: %.0f%% of heart)" % (100 * (C0[z][heart[z]] < 0.5).mean()), np.clip(C0[z], 0, 2) / 2)]
    for i, (title, im) in enumerate(top):
        err = title.startswith("|") or "coverage" in title
        ax = fig.add_subplot(gs[0, i]); ax.imshow(crop(im), cmap="magma" if err else "gray", vmin=0, vmax=0.5 if title.startswith("|") else 1)
        ax.contour(crop(heart[z]), levels=[0.5], colors="r", linewidths=0.6); ax.set_title(title, fontsize=8); ax.axis("off")
    order = np.argsort(-score[z])
    for i, j in enumerate(order[:16]):
        ax = fig.add_subplot(gs[1 + i // 8, i % 8])
        ax.imshow(crop(breath_np[cand[z, j], z]), cmap="gray", vmin=0, vmax=1)
        ax.contour(crop(heart[z]), levels=[0.5], colors="r", linewidths=0.5)
        tag = "ANCHOR " if j == 0 else ""
        ax.set_title(f"{tag}f{cand[z, j]}  score {score[z, j]:+.1f}  w {w[z, j]:.2f}\nphase err {dphi[z, j]:.1f}/12  |dz| {dzt[z, j]:.1f} mm", fontsize=8,
                     color="green" if w[z, j] > 0.5 else "black")
        ax.axis("off")
    # bottom row: the 60 frames' phase vs breathing with the chosen ones marked
    ax = fig.add_subplot(gs[3, :4])
    allphi = o["dphi"][0][z]; alldz = o["dz"][z]
    ax.scatter(allphi, alldz, s=14, c="lightgray", label="all 60 frames of plane %d" % z)
    ax.scatter(dphi[z, 1:], dzt[z, 1:], s=30, c=w[z, 1:], cmap="viridis", vmin=0, vmax=1, label="selector top-16 (color = writer weight)")
    ax.scatter([dphi[z, 0]], [dzt[z, 0]], s=80, marker="*", c="red", label="anchor")
    ax.set_xlabel("true phase error (/12)"); ax.set_ylabel("true breathing |dz| mm"); ax.legend(fontsize=7); ax.set_title("which frames exist vs which get used", fontsize=9)
    ax = fig.add_subplot(gs[3, 4:])
    ax.bar(range(16), w[z, order[:16]]); ax.set_xticks(range(16)); ax.set_xticklabels([f"f{cand[z, j]}" for j in order[:16]], rotation=60, fontsize=7)
    ax.set_ylabel("splat weight"); ax.set_title("writer weights, plane %d (non-anchor share of heart = %.2f)" % (z, float(out["share"][z].cpu().numpy()[heart[z]].mean())), fontsize=9)
    fig.suptitle(f"{a.bundle}: target t={t}, plane z={z} (reference plane {ref})", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{a.out}/story_{a.bundle.split('/')[-1]}_t{t:02d}_z{z}.png", dpi=85); plt.close(fig)
    print("wrote", a.out, f"anchors-only PSNR {psnr(V0[z]):.2f} writer {psnr(V[z]):.2f}")


if __name__ == "__main__":
    main()
