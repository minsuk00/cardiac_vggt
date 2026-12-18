#!/usr/bin/env python
"""docs/148: render arm P's phi sweep as a GIF, prediction (left) next to GT (right), every z-plane, heart crop.
phi is a continuous input (Fourier features), so any step works; also prints how much the volume changes per step.
GT for a sweep phi = the GT target (of the 60) whose own phi (subject's LV curve at ref_pos[t], as the matched eval)
is circularly nearest; its phi is printed under the GT panel.
    PYTHONPATH=. python latent/scripts/phase_sweep_gif.py --ckpt temp/owned1/vote/Pvol_s30000/best.pt \
        --subjects acdc_af60/ACDC_patient102,mnms_af60/MNMs_A1K2P5 --step 0.02 --ms 40 --out temp/p146/figs/sweep
Inputs = the eval's deployable sweep input: all 60 frames of every plane, no frame marked (eval_vote_full q60).
"""
import argparse
import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import latent.phase_label as PL
import latent.train_trunk as TT
from latent.eval_af60_rand import P, rv
from latent.eval_vote import load_model
from latent.eval_vote_full import DEF_ROOT, F60, nested


@torch.no_grad()
def sweep(pred, cfg, trunk, dev, cohort, subject, phis, phase):
    sd = os.path.join(DEF_ROOT, cohort, "out", subject)
    man = json.load(open(f"{sd}/manifest.json"))
    D, dz_mm = int(man["D"]), float(man["dz_mm"])
    breath = rv.load_bundle(sd, F60, "breath"); gt = rv.load_bundle(sd, F60, "gt")
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
    content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    centre = np.random.default_rng(int(man["seed"])).integers(0, F60, size=D)
    cand = nested(centre, F60, F60)
    assert (cand == np.arange(F60)).all()
    phi_t = np.array([float(PL.phi(PL.lv_curve_rel(man["rel_path"]), p, phase)) for p in man["rhythm"]["ref_pos"]])
    vols = []
    real_reset = torch._dynamo.reset
    torch._dynamo.reset = lambda: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", cohort), subject), breath, dev, dz_mm,
                                     man["scatter"])
            images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
            is_ref = torch.zeros(D * F60, dtype=torch.bool, device=dev)
            for p in phis:
                trunk.phi = torch.tensor(float(p), device=dev)
                V, _ = pred(images, z_idx, is_ref, z_plane, frames)
                vols.append(np.clip(V.float().cpu().numpy(), 0, None) * content)
    finally:
        torch._dynamo.reset = real_reset
        real_reset(); torch.cuda.empty_cache()
    dist = np.abs(phis[:, None] - phi_t[None]); dist = np.minimum(dist, 1 - dist)
    tg = dist.argmin(1)                                            # nearest GT target per sweep phi
    gts = np.stack([np.asarray(gt[t], np.float32) * content for t in tg])
    return np.stack(vols), gts, phi_t[tg], heart


def render(vols, gts, gphi, heart, phis, path, ms, title, name="Pvol"):
    D = vols.shape[1]
    ys, xs = np.where(heart.any(0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    nc = int(np.ceil(np.sqrt(D))); nr = int(np.ceil(D / nc))
    vmax = np.percentile(gts[:, heart], 99.5)
    frames = []
    for v, g, gp, p in zip(vols, gts, gphi, phis):
        fig = plt.figure(figsize=(2 * 2.0 * nc + 0.3, 2.0 * nr + 0.7), dpi=80)
        sub = fig.subfigures(1, 2, wspace=0.02)
        for sf, vol, lab in ((sub[0], v, f"{name} pred  phi = {p:.2f}"), (sub[1], g, f"GT (nearest phi = {gp:.2f})")):
            ax = sf.subplots(nr, nc)
            for i, a in enumerate(np.ravel(ax)):
                a.axis("off")
                if i < D:
                    a.imshow(vol[i, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax)
                    a.set_title(f"z{i}", fontsize=6, pad=1)
            sf.suptitle(lab, fontsize=9)
        fig.text(0.01, 0.005, f"{title}   (phi: 0 = ED, 0.5 = ES, 1 = ED)", fontsize=7)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--subjects", default="acdc_af60/ACDC_patient102", help="comma list of <cohort>/<subject>")
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--ms", type=int, default=40, help="ms per GIF frame")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Pvol", help="arm label for the panel title and file name")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    pred, cfg, _, trunk, _ = load_model(a.ckpt, dev)
    phase = json.load(open(os.path.join(os.path.dirname(a.ckpt), "args.json"))).get("phase", "off")
    assert phase != "off"
    n = int(round(1 / a.step))
    phis = np.arange(n + 1) / n                                   # 0 .. 1 inclusive
    os.makedirs(a.out, exist_ok=True)
    for cs in a.subjects.split(","):
        cohort, subject = cs.split("/")
        vols, gts, gphi, heart = sweep(pred, cfg, trunk, dev, cohort, subject, phis, phase)
        d = np.abs(np.diff(vols, axis=0))[:, heart].mean(1)
        print(f"{subject}: step {a.step:g} heart mean |dV| per step mean {d.mean():.4f} max {d.max():.4f}; "
              f"phi 0 vs 1 {np.abs(vols[0] - vols[-1])[heart].mean():.4f}; max GT-phi gap "
              f"{np.max(np.minimum(np.abs(phis - gphi), 1 - np.abs(phis - gphi))):.3f}", flush=True)
        render(vols, gts, gphi, heart, phis, os.path.join(a.out, f"{a.name.lower()}_sweep_{subject}.gif"), a.ms,
               f"{cohort} / {subject}", a.name)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
