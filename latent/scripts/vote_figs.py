"""Goal Step 3 (c, d) figures for one model (latent/eval_vote.load_model kinds: vote or decode).

(c) gated 12-phase cine (scratch/eval/<src>/out/<subj>: 'breath' inputs, 'gt'), targets = phases 0..11, per plane
    N cyclic consecutive phases (manifest seed), reference window centred on t, only t anchored; N = 1, 6, 12
    -> GIF + first-frame PNG (rows GT / N=1 / N=6 / N=12; 4 planes incl. the reference) + psnr.json.
(d) af60/hrv60 bundle at N=60 (every plane all 60 frames), targets given: ALL z planes, rows GT / one frame /
    model / |model - GT| and, for vote models, plain coverage (holes), provenance (the frame index that
    contributes most to each voxel), its share of the voxel's total weight; + per-plane total vote weight per
    frame vs the oracle "right phase & at rest" score (true phase / breathing from the manifest).

    python latent/scripts/vote_figs.py --ckpt <best.pt> --out <fig dir> --cine scratch/eval/cmrx2023/out/CMRx23_Test_P005 \
        --allz scratch/interp/eval60/cmrx2023_hrv60/out/CMRx23_Test_P005:0,30 ...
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
from matplotlib.animation import FuncAnimation, PillowWriter

import latent.train_trunk as TT
from latent.eval_af60_rand import P, rv
from latent.eval_vote import load_model
from latent.splat_v0 import GRID, run_vote
from vggt.utils.splat import splat_to_volume

dev = torch.device("cuda:0")


def bundle(sd, T):
    man = json.load(open(f"{sd}/manifest.json"))
    D, dz_mm = int(man["D"]), float(man["dz_mm"])
    breath = rv.load_bundle(sd, T, "breath"); gt = rv.load_bundle(sd, T, "gt")
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
    content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    return man, D, dz_mm, breath, gt, content, heart & content


def crop(mask):
    ys, xs = np.where(mask.any(0))
    return max(ys.min() - 15, 0), ys.max() + 16, max(xs.min() - 15, 0), xs.max() + 16


@torch.no_grad()
def cine(pred, cfg, sd, out):
    T, NS = 12, (1, 6, 12)
    man, D, dz_mm, breath, gt, content, mask = bundle(sd, T)
    subj, ref = man["subject"], int(man["scatter"]["ref_plane"])
    starts = np.random.default_rng(int(man["seed"])).integers(0, T, size=D)
    vols, psnr = {"GT": gt.astype(np.float32)}, {}
    with tempfile.TemporaryDirectory() as tmp:
        batch = rv.prepare_batch(rv.make_dataset(cfg, man["rel_path"], "test", tmp), rv.name_seed(man["source"], subj),
                                 breath, dev, dz_mm, man["scatter"])
        for n in NS:
            vs = []
            for t in range(T):
                cand = (starts[:, None] + np.arange(n)[None]) % T
                cand[ref] = (t - n // 2 + np.arange(n)) % T
                ts = int(np.where(cand[ref] == t)[0][0])
                images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
                is_ref = torch.zeros(D * n, dtype=torch.bool, device=dev); is_ref[ref * n + ts] = True
                vs.append(np.clip(pred(images, z_idx, is_ref, z_plane, frames)[0].float().cpu().numpy(), 0, None) * content)
            vols[f"N={n}"] = np.stack(vs)
            psnr[f"N={n}"] = [P.psnr(vols[f"N={n}"][t], gt[t], mask, content) for t in range(T)]
    json.dump({"subject": subj, "psnr": psnr, "mean": {k: float(np.mean(v)) for k, v in psnr.items()}},
              open(f"{out}/{subj}_cine12_psnr.json", "w"), indent=1)
    rows = ["GT"] + [f"N={n}" for n in NS]
    zp = sorted({int(round(f * (D - 1))) for f in (0.15, 0.75, 0.95)} | {ref})
    y0, y1, x0, x1 = crop(mask)
    vmax = np.percentile(gt[:, content], 99.5)
    fig, axs = plt.subplots(len(rows), len(zp), figsize=(1.9 * len(zp), 2.0 * len(rows)))
    ims = []
    for r, k in enumerate(rows):
        for c, z in enumerate(zp):
            ax = axs[r, c]
            ims.append(ax.imshow(vols[k][0, z, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(k + ("" if k == "GT" else f"\n{np.mean(psnr[k]):.1f} dB"), fontsize=10, weight="bold")
            if r == 0:
                ax.set_title(f"z{z}" + (" (ref)" if z == ref else ""), fontsize=9)
    title = fig.suptitle("")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(t):
        for i, (r, c) in enumerate((r, c) for r in range(len(rows)) for c in range(len(zp))):
            ims[i].set_data(vols[rows[r]][t, zp[c], y0:y1, x0:x1])
        title.set_text(f"{subj}  gated cine  phase {t}/12")
        return ims
    p = f"{out}/{subj}_cine12.gif"
    FuncAnimation(fig, update, frames=T, blit=False).save(p, writer=PillowWriter(fps=4), dpi=80)
    update(0); fig.savefig(p.replace(".gif", "_first.png"), dpi=80); plt.close(fig)
    print("cine", subj, {k: round(float(np.mean(v)), 2) for k, v in psnr.items()}, flush=True)


@torch.no_grad()
def provenance(frames, x, D):
    """Per voxel: the frame contributing the largest share of the vote weight, and that share."""
    n, S = frames.shape[0], x["logc"].shape[-1]                                    # S = the head's splat_res
    if S != GRID:                                                                    # as run_vote (docs/139)
        frames = torch.nn.functional.interpolate(frames[:, None].float(), size=(S, S), mode="bilinear", align_corners=True)[:, 0]
    xs = torch.linspace(-1, 1, S, device=dev)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    K = n // D                                                                       # weights exactly as vote()
    fov = (frames.view(D, K, S, S) > 1e-3).any(1, keepdim=True).expand(D, K, S, S).reshape(n, S, S)
    w = torch.softmax(x["logc"].view(D, K, S, S), 1).view(n, S, S) * fov.float()
    best = torch.zeros(D, GRID, GRID, device=dev); arg = torch.zeros(D, GRID, GRID, dtype=torch.long, device=dev)
    tot = torch.zeros(D, GRID, GRID, device=dev)
    per_frame = torch.zeros(n, device=dev)
    for f in range(n):
        sc = torch.stack([xx, yy, torch.full_like(xx, float(x["z_frame"][f]))], -1)
        pos = (sc + x["d"][f]).reshape(1, -1, 3)
        _, C = splat_to_volume(pos, frames[f].reshape(1, -1), (D, GRID, GRID), x["z_scale"], weight=w[f].reshape(1, -1))
        C = C[0]
        up = C > best
        best = torch.where(up, C, best); arg = torch.where(up, torch.full_like(arg, f), arg)
        tot += C
        per_frame[f] = w[f].sum()
    return arg.cpu().numpy(), (best / (tot + 1e-12)).cpu().numpy(), per_frame.cpu().numpy()


@torch.no_grad()
def allz(trunk, head, pred, cfg, spec, out, kind):
    sd, ts = spec.split(":")
    F = 60
    man, D, dz_mm, breath, gt, content, mask = bundle(sd, F)
    subj, ref, cohort = man["subject"], int(man["scatter"]["ref_plane"]), sd.split("/")[-3]
    with tempfile.TemporaryDirectory() as tmp:
        batch = rv.prepare_batch(rv.make_dataset(cfg, man["rel_path"], "test", tmp), rv.name_seed(man["source"], subj),
                                 breath, dev, dz_mm, man["scatter"])
        for t in map(int, ts.split(",")):
            cand = np.tile(np.arange(F), (D, 1))
            images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
            is_ref = torch.zeros(D * F, dtype=torch.bool, device=dev); is_ref[ref * F + t] = True
            rows = [("GT", gt[t])]
            one = np.random.default_rng(int(man["seed"])).integers(0, F, size=D); one[ref] = t
            rows.append(("one frame", breath[one, np.arange(D)]))
            splat = kind == "vote" and head.render == "splat"      # V4 (fetch) has no coverage / forward provenance
            if splat:
                V, x = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
                arg, share, pfw = provenance(frames.reshape(D * F, GRID, GRID), x, D)
                cov = x["cov"].cpu().numpy()
            else:
                V = pred(images, z_idx, is_ref, z_plane, frames)[0]
            v = np.clip(V.float().cpu().numpy(), 0, None) * content
            ps = P.psnr(v, gt[t], mask, content)
            rows += [(f"model N=60 {ps:.2f} dB", v), ("|model-GT|", np.abs(v - gt[t]))]
            y0, y1, x0, x1 = crop(mask)
            vmax = np.percentile(gt[t][content], 99.5)
            extra = 3 if splat else 0
            fig, axs = plt.subplots(len(rows) + extra, D, figsize=(1.5 * D, 1.6 * (len(rows) + extra)), squeeze=False)
            for r, (name, vol) in enumerate(rows):
                for z in range(D):
                    axs[r, z].imshow(vol[z, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax * (0.5 if name.startswith("|") else 1))
            if splat:
                r0 = len(rows)
                fr_t = (arg % F)                                                   # frame index within its plane
                for z in range(D):
                    axs[r0, z].imshow(cov[z, y0:y1, x0:x1], cmap="magma", vmin=0, vmax=2)
                    axs[r0 + 1, z].imshow(fr_t[z, y0:y1, x0:x1], cmap="hsv", vmin=0, vmax=F, interpolation="nearest")
                    axs[r0 + 2, z].imshow(share[z, y0:y1, x0:x1], cmap="viridis", vmin=0, vmax=1)
                names = [n for n, _ in rows] + ["coverage (0..2)", "top frame idx (hsv 0..59)", "top-frame share"]
            else:
                names = [n for n, _ in rows]
            for r, name in enumerate(names):
                axs[r, 0].set_ylabel(name, fontsize=7)
                for z in range(D):
                    axs[r, z].set_xticks([]); axs[r, z].set_yticks([])
                    if r == 0:
                        axs[r, z].set_title(f"z{z}" + (" ref" if z == ref else ""), fontsize=7)
            fig.suptitle(f"{cohort}/{subj} target t={t}, N=60 (all frames)", fontsize=9)
            fig.tight_layout()
            p = f"{out}/allz_{cohort}_{subj}_t{t:02d}.png"
            fig.savefig(p, dpi=80); plt.close(fig)
            print("allz", p, f"{ps:.2f}", flush=True)
            if splat:                                                             # learned weight vs oracle score
                o = P.oracle_tables(man, [t])
                zz = [z for z in range(D) if z != ref][:: max(1, (D - 1) // 4)][:4]
                fig, axs = plt.subplots(1, len(zz), figsize=(3.6 * len(zz), 2.6), squeeze=False)
                for ax, z in zip(axs[0], zz):
                    wv = pfw[z * F:(z + 1) * F]
                    ax.bar(np.arange(F), wv / wv.max(), color="C0", label="learned weight (norm.)")
                    ax.plot(np.arange(F), np.exp(o["s"][0, z] - o["s"][0, z].max()), "r.-", ms=3, label="oracle e^s")
                    ax.set_title(f"z{z}", fontsize=8); ax.set_xlabel("frame")
                axs[0, 0].legend(fontsize=6)
                fig.tight_layout(); fig.savefig(f"{out}/weights_{cohort}_{subj}_t{t:02d}.png", dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cine", nargs="*", default=[]); ap.add_argument("--allz", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pred, cfg, kind, trunk, head = load_model(a.ckpt, dev)
    for sd in a.cine:
        cine(pred, cfg, sd, a.out)
    for spec in a.allz:
        allz(trunk, head, pred, cfg, spec, a.out, kind)


if __name__ == "__main__":
    sys.exit(main())
