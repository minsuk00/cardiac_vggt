"""docs/142 §16b: per input frame - input, predicted volume and GT (both read at where R lands the frame's pixels),
own error (input - predicted), true error (input - GT). Rows: the frame R trusts most, a wrong-phase frame R ignores.
From the saved maps (no GPU).
    python -m latent.scripts.fig_142_error_frames --vi 8
"""
import argparse

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vi", type=int, default=8)
ap.add_argument("--trusted", type=int, default=4, help="rows of R's top-weight frames on the plane")
ap.add_argument("--ranks", type=int, nargs="*", help="instead: rows = these weight ranks (1 = most trusted)")
ap.add_argument("--png", default="figs/142_error_frames.png")
a = ap.parse_args()
s = torch.load(f"temp/owned1/iter3/errmaps30/subj_{a.vi}.pt", map_location="cpu", weights_only=False)
D, K, ref = s["meta"]["D"], s["meta"]["K"], s["meta"]["ref"]
per = {k: np.asarray(v) for k, v in s["meta"]["per"].items()}
d = min(ref + 1, D - 1)
idx = np.arange(d * K, (d + 1) * K)
still = idx[per["breath_mm"][idx] < 1]
order = idx[np.argsort(-per["wshare"][idx])]
if a.ranks:
    rows = [(order[k - 1], f"Rank {k} of {K}") for k in a.ranks]
else:
    rows = [(f, f"Trusted #{k + 1}") for k, f in enumerate(order[:a.trusted])]
    rows.append((still[np.argmax(per["dphase"][still])], "Wrong-phase frame\n(R ignores it)"))
S = s["frame"].shape[-1]
hp = s["heart"][d]
yy, xx = torch.nonzero(hp, as_tuple=True)
cy, cx = int(yy.float().mean()), int(xx.float().mean())
y0, x0 = min(max(cy - 56, 0), S - 112), min(max(cx - 56, 0), S - 112)
cr = (slice(y0, y0 + 112), slice(x0, x0 + 112))
h = hp[cr].float()
fig, ax = plt.subplots(len(rows), 5, figsize=(16, 3.5 * len(rows)))
for i, (f, name) in enumerate(rows):
    inp, pred, gt = s["frame"][f].float(), s["y_self"][f].float(), s["y_gt"][f].float()
    cols = [("Input frame", inp, "gray", (0, 1.2)), ("Predicted volume\n(at the frame's position)", pred, "gray", (0, 1.2)),
            ("Ground truth\n(at the frame's position)", gt, "gray", (0, 1.2)),
            ("Own error\ninput − predicted", inp - pred, "RdBu_r", (-.4, .4)),
            ("True error\ninput − ground truth", inp - gt, "RdBu_r", (-.4, .4))]
    for j, (t, im, cm, (lo, hi)) in enumerate(cols):
        x = ax[i, j]
        mappable = x.imshow(im[cr].numpy(), cmap=cm, vmin=lo, vmax=hi)
        if j == 4:
            err_im = mappable
        x.set_xticks([]); x.set_yticks([])
        if i == 0:
            x.set_title(t, fontsize=12)
        if j == 0:
            x.set_ylabel(f"{name}\nweight {per['wshare'][f] * K:.2f}x avg\n{per['dphase'][f] * 30:.0f}° from target"
                         f"\nbreathing {per['breath_mm'][f]:.1f} mm", fontsize=11)
        if j >= 3:
            x.set_xlabel(f"avg size {float((im[cr].abs() * h).sum() / h.sum()):.3f}", fontsize=11)
fig.tight_layout(rect=(0, 0, 0.92, 1))
cb = fig.colorbar(err_im, cax=fig.add_axes((0.935, 0.3, 0.012, 0.4)))
cb.set_label("error (same scale in every error panel; red = input brighter)", fontsize=11)
fig.savefig(a.png, dpi=110, bbox_inches="tight")
