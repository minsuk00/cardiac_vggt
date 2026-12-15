"""Seq 224 latent fusion on the GATED 12-phase harness bundle (scratch/eval/<src>/out/<subj>: breath/ = 12 phases
with the harness breathing on the inputs, gt/ = the 12 gated GT phases). Targets = phases 0..11. Per plane N
cyclically consecutive phases (random start, seed = manifest seed; the model is permutation-invariant within a
plane); the reference plane's window is centred on the target t with only t anchored. N = 1, 6, 12.
Writes vols.npz + psnr.json + a GIF (rows GT / N=1 / N=6 / N=12, 4 planes incl. the reference).
argv: subj_dir out_dir fig_dir"""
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

import latent.train_trunk_seq  # noqa: F401
import latent.train_trunk as TT
from latent.eval_af60_rand import P, rv

sd, out, figd = sys.argv[1:4]
assert not os.path.exists(out), out
os.makedirs(out); os.makedirs(figd, exist_ok=True)
CK = "temp/owned1/e2/trunk224seq_s10000/best.pt"
NS, T = (1, 6, 12), 12
dev = torch.device("cuda:0")
win = json.load(open(os.path.join(os.path.dirname(CK), "args.json")))["window"]
trunk, head, cfg = TT.build(dev, head_ckpt="", window=win)
TT.load_trainable(trunk, head, torch.load(CK, map_location=dev)["model"])
trunk.eval(); head.eval()

man = json.load(open(f"{sd}/manifest.json"))
subj, D, dz_mm = man["subject"], int(man["D"]), float(man["dz_mm"])
breath = rv.load_bundle(sd, T, "breath"); gt = rv.load_bundle(sd, T, "gt")
aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
mask = heart & content
ref = int(man["scatter"]["ref_plane"])
rng = np.random.default_rng(int(man["seed"]))
starts = rng.integers(0, T, size=D)
vols = {"GT": gt.astype(np.float32)}
psnr = {}
with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
    dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
    batch = rv.prepare_batch(dset, rv.name_seed(man["source"], subj), breath, dev, dz_mm, man["scatter"])
    zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
    assert zs[0] == ref, (zs[0], ref)
    for n in NS:
        out_n = []
        for t in range(T):
            cand = (starts[:, None] + np.arange(n)[None]) % T
            cand[ref] = (t - n // 2 + np.arange(n)) % T
            ts = int(np.where(cand[ref] == t)[0][0])
            images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
            is_ref = torch.zeros(D * n, dtype=torch.bool, device=dev)
            is_ref[ref * n + ts] = True
            v = TT.run_model(trunk, head, images, z_idx, is_ref, z_plane, frames)[0].cpu().numpy()
            v = np.clip(v, 0, None) * content
            out_n.append(v)
        vols[f"N={n}"] = np.stack(out_n)
        psnr[f"N={n}"] = [float(P.psnr(vols[f"N={n}"][t], gt[t], mask, content)) for t in range(T)]
        print(f"N={n}: heart PSNR {np.mean(psnr[f'N={n}']):.2f}", flush=True)
np.savez_compressed(f"{out}/vols.npz", **{k: v.astype(np.float16) for k, v in vols.items()})
json.dump({"subject": subj, "ckpt": CK, "starts": starts.tolist(), "ref": ref, "psnr": psnr,
           "mean": {k: float(np.mean(v)) for k, v in psnr.items()}}, open(f"{out}/psnr.json", "w"), indent=1)

rows = ["GT"] + [f"N={n}" for n in NS]
g = vols["GT"]
zp = sorted({int(round(f * (D - 1))) for f in (0.15, 0.75, 0.95)} | {ref})
ys, xs = np.where(mask.any(0))
y0, y1 = max(ys.min() - 15, 0), ys.max() + 16
x0, x1 = max(xs.min() - 15, 0), xs.max() + 16
vmax = np.percentile(g[:, content], 99.5)
fig, axs = plt.subplots(len(rows), len(zp), figsize=(1.9 * len(zp), 2.0 * len(rows)))
ims = []
for r, n in enumerate(rows):
    for c, z in enumerate(zp):
        ax = axs[r, c]
        ims.append(ax.imshow(vols[n][0, z, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax))
        ax.set_xticks([]); ax.set_yticks([])
        if c == 0:
            ax.set_ylabel(n + ("" if n == "GT" else f"\n{np.mean(psnr[n]):.1f} dB"), fontsize=10, weight="bold")
        if r == 0:
            ax.set_title(f"z{z}" + (" (ref)" if z == ref else ""), fontsize=9)
title = fig.suptitle("")
fig.tight_layout(rect=(0, 0, 1, 0.95))


def update(t):
    for k, (r, c) in enumerate((r, c) for r in range(len(rows)) for c in range(len(zp))):
        ims[k].set_data(vols[rows[r]][t, zp[c], y0:y1, x0:x1])
    title.set_text(f"{subj}  gated cine  phase {t}/12  (frames/slice N = 1, 6, 12)")
    return ims


p = f"{figd}/{subj}_cine12.gif"
FuncAnimation(fig, update, frames=T, blit=False).save(p, writer=PillowWriter(fps=4), dpi=80)
update(0)
fig.savefig(p.replace(".gif", "_first.png"), dpi=80)
print("saved", p)
