#!/usr/bin/env python
"""docs/148: render arm P's phi sweep as a GIF (every z-plane, heart crop). phi is a continuous input (Fourier
features), so any step works; also prints how much the volume changes per step (heart-mask mean |dV|).
    PYTHONPATH=. python latent/scripts/phase_sweep_gif.py --ckpt temp/owned1/vote/Pvol_s30000/best.pt \
        --cohort acdc_af60 --subject ACDC_patient102 --step 0.01 --out temp/p146/figs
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

import latent.train_trunk as TT
from latent.eval_af60_rand import P, rv
from latent.eval_vote import load_model
from latent.eval_vote_full import DEF_ROOT, F60, nested


@torch.no_grad()
def sweep(a, phis):
    dev = torch.device("cuda:0")
    pred, cfg, _, trunk, _ = load_model(a.ckpt, dev)
    assert json.load(open(os.path.join(os.path.dirname(a.ckpt), "args.json"))).get("phase", "off") != "off"
    sd = os.path.join(DEF_ROOT, a.cohort, "out", a.subject)
    man = json.load(open(f"{sd}/manifest.json"))
    D, dz_mm = int(man["D"]), float(man["dz_mm"])
    breath = rv.load_bundle(sd, F60, "breath")
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
    content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    centre = np.random.default_rng(int(man["seed"])).integers(0, F60, size=D)
    cand = nested(centre, F60, F60)
    assert (cand == np.arange(F60)).all()
    vols = []
    real_reset = torch._dynamo.reset
    torch._dynamo.reset = lambda: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", a.cohort), a.subject), breath, dev, dz_mm,
                                     man["scatter"])
            images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
            is_ref = torch.zeros(D * F60, dtype=torch.bool, device=dev)
            for p in phis:
                trunk.phi = torch.tensor(float(p), device=dev)
                V, _ = pred(images, z_idx, is_ref, z_plane, frames)
                vols.append(np.clip(V.float().cpu().numpy(), 0, None) * content)
    finally:
        torch._dynamo.reset = real_reset
    return np.stack(vols), heart


def render(vols, heart, phis, path, ms):
    D = vols.shape[1]
    ys, xs = np.where(heart.any(0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    nc = int(np.ceil(np.sqrt(D))); nr = int(np.ceil(D / nc))
    vmax = np.percentile(vols[:, heart], 99.5)
    frames = []
    for v, p in zip(vols, phis):
        fig, ax = plt.subplots(nr, nc, figsize=(1.6 * nc, 1.6 * nr + 0.5), dpi=90)
        for i, a in enumerate(np.ravel(ax)):
            a.axis("off")
            if i < D:
                a.imshow(v[i, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax)
                a.set_title(f"z{i}", fontsize=7, pad=1)
        tag = "ED" if abs(p) < 1e-6 or abs(p - 1) < 1e-6 else "ES" if abs(p - 0.5) < 1e-6 else ""
        fig.suptitle(f"Pvol  phi = {p:.2f}  {tag}   (0 = ED, 0.5 = ES, 1 = ED)", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cohort", default="acdc_af60")
    ap.add_argument("--subject", default="ACDC_patient102")
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = int(round(1 / a.step))
    phis = np.arange(n + 1) / n                                   # 0 .. 1 inclusive
    vols, heart = sweep(a, phis)
    os.makedirs(a.out, exist_ok=True)
    k = int(round(0.1 / a.step))                                  # the 0.1 grid is a subsample of the same run
    for sub, st in ((1, a.step), (k, 0.1)):
        d = np.abs(np.diff(vols[::sub], axis=0))[:, heart].mean(1)
        print(f"step {st:g}: heart mean |dV| per step  mean {d.mean():.4f}  max {d.max():.4f}")
    print(f"phi 0 vs 1 (both ED): heart mean |dV| {np.abs(vols[0] - vols[-1])[heart].mean():.4f}")
    render(vols, heart, phis, os.path.join(a.out, f"pvol_sweep_{a.subject}_step{a.step:g}.gif"), 60)
    render(vols[::k], heart, phis[::k], os.path.join(a.out, f"pvol_sweep_{a.subject}_step0.1.gif"), 400)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
