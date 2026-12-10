"""docs/142 §16b: averaged over the frames of one plane with R's vote weights, the own error cancels (the volume IS
that weighted average) while the true error leaves the volume's mistake V - GT. From the saved maps (no GPU).
Per pixel the weights are softmax(c_R) over the plane's K frames (iter_corrector.vote_weights); the average is taken
at the frame's pixel, not at its landing, so the cancellation is approximate (exact only at the landing voxel).
    python -m latent.scripts.fig_142_error_average --vi 8
"""
import argparse

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vi", type=int, default=8)
a = ap.parse_args()
s = torch.load(f"temp/owned1/iter3/errmaps30/subj_{a.vi}.pt", map_location="cpu", weights_only=False)
D, K, ref = s["meta"]["D"], s["meta"]["K"], s["meta"]["ref"]
S = s["frame"].shape[-1]
fr, ys, yg, c = (s[k].float().view(D, K, S, S) for k in ("frame", "y_self", "y_gt", "c_R"))
fov = s["fov"].float().view(D, K, S, S)
w = torch.softmax(c, 1) * fov
d = min(ref + 1, D - 1)
avg_own = (w[d] * (fr[d] - ys[d])).sum(0)
avg_true = (w[d] * (fr[d] - yg[d])).sum(0)
top = int(w[d].mean((1, 2)).argmax())
hp = s["heart"][d]
yy, xx = torch.nonzero(hp, as_tuple=True)
cy, cx = int(yy.float().mean()), int(xx.float().mean())
y0, x0 = min(max(cy - 56, 0), S - 112), min(max(cx - 56, 0), S - 112)
crop = (slice(y0, y0 + 112), slice(x0, x0 + 112))
h = hp[crop].float()
fig, ax = plt.subplots(1, 3, figsize=(11, 4.2))
panels = [("An input frame", fr[d, top], "gray", (0, 1.2)),
          ("Own error, averaged\nover frames (R's weights)", avg_own, "RdBu_r", (-.2, .2)),
          ("True error, averaged\nover frames (R's weights)", avg_true, "RdBu_r", (-.2, .2))]
for i, (t, im, cm, (lo, hi)) in enumerate(panels):
    ax[i].imshow(im[crop].numpy(), cmap=cm, vmin=lo, vmax=hi)
    ax[i].set_title(t, fontsize=12); ax[i].set_xticks([]); ax[i].set_yticks([])
    if i:
        ax[i].set_xlabel(f"avg size {float((im[crop].abs() * h).sum() / h.sum()):.3f}", fontsize=11)
fig.suptitle("Averaged over the frames, the own error cancels out; the true error shows where the volume is wrong",
             fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("figs/142_error_average.png", dpi=120, bbox_inches="tight")
print("plane", d, "own", float((avg_own[crop].abs() * h).sum() / h.sum()), "true", float((avg_true[crop].abs() * h).sum() / h.sum()))
