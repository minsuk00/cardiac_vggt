"""docs/141 figure: every z-plane of a few val subjects (train_iter's val episodes, N=60), cropped to the heart box.
Rows: GT, then per arm the reconstruction and |error|. Arms: R, FT60, ZERO and ITER at --passes, ORACLE at 1 pass.

    python -m latent.scripts.fig_iter_planes --out figs/141 [--subjects 0,40,80] [--passes 3]
"""
import argparse
import copy
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import latent.head_corrector as HC  # noqa: E402
import latent.iter_corrector as IC  # noqa: E402
import latent.train_splat as TSP  # noqa: E402
from latent import train as L  # noqa: E402
from latent.splat_v0 import vote  # noqa: E402
from latent.train_iter import BASE_R, base_pass, load_base  # noqa: E402
from vggt.utils.checkpoint_stage import stage_checkpoint_to_local  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="temp/owned1/iter")
ap.add_argument("--subjects", default="0,40,80")
ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--out", default="figs/141")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])


def sd(arm):
    return torch.load(stage_checkpoint_to_local(f"{a.runs}/full_{arm}/best.pt"), map_location=dev, weights_only=False)["model"]


ft_head = copy.deepcopy(head)
ft_head.load_state_dict(sd("ft60"))
corr = {}
for arm in ("iter", "zero", "oracle"):
    args = json.load(open(f"{a.runs}/full_{arm}/args.json"))
    corr[arm] = HC.HeadCorrector(head, beta=args["beta"]).to(dev).eval()
    corr[arm].load_state_dict(sd(arm))

vds = L.make_ds(cfg, "val")
sub = L.Subjects(vds, len(vds.subjects), seeded=True)
with torch.no_grad():
    for vi in (int(s) for s in a.subjects.split(",")):
        b = sub[vi]
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
        keep = {}
        fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev, keep=keep)
        V = {"R": vote(fr, zf, d0, c0, zs, D, chunk=IC.VOTE_CHUNK)[0]}
        _, _, _, _, d1, c1 = base_pass(trunk, ft_head, b, ep, dev)
        V["FT60"] = vote(fr, zf, d1, c1, zs, D, chunk=IC.VOTE_CHUNK)[0]
        for arm, n in (("zero", a.passes), ("iter", a.passes), ("oracle", 1)):
            Vs, _, _ = HC.iterate(corr[arm], keep["outs"], keep["images"], fr, zf, d0, c0, zs, D, keep["ref_idx"], n, arm, ep["gt"])
            V[f"{arm.upper()} {n}p"] = Vs[-1]
        del keep
        g, m = ep["gt"], ep["heart"]
        ys, xs = torch.where(m.any(0))
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        rows = [("GT", g)] + [r for k, v in V.items() for r in ((f"{k} {L.heart_psnr(v, g, m):.2f} dB", v), (f"|err| {k}", (v - g).abs()))]
        fig, ax = plt.subplots(len(rows), D, figsize=(1.3 * D, 1.3 * len(rows)), squeeze=False)
        for i, (name, vol) in enumerate(rows):
            for z in range(D):
                img = vol[z, y0:y1, x0:x1].float().cpu().numpy()
                ax[i, z].imshow(img, cmap="magma" if name.startswith("|err|") else "gray", vmin=0, vmax=0.5 if name.startswith("|err|") else 1)
                ax[i, z].set_xticks([]); ax[i, z].set_yticks([])
                if z == 0:
                    ax[i, z].set_ylabel(name, fontsize=6)
                if i == 0:
                    ax[i, z].set_title(f"z{z}", fontsize=7)
        fig.suptitle(f"val subject {vi} ({os.path.basename(os.path.dirname(vds.subjects[vi]))}), N=60, all {D} planes", fontsize=8)
        fig.tight_layout()
        p = os.path.join(a.out, f"planes_val{vi:03d}.png")
        fig.savefig(p, dpi=110); plt.close(fig)
        print(p, {k: round(L.heart_psnr(v, g, m), 2) for k, v in V.items()}, flush=True)
