"""All-z figure of a saved val episode (train_trunk.evaluate's val{i}.pt: V, gt, heart; (D, H, W)).
Rows GT / pred / |err|, one column per z plane, cropped to the heart bbox. argv: val.pt out.png title"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

d = torch.load(sys.argv[1], map_location="cpu")
V, G, H = (d[k].float().numpy() for k in ("V", "gt", "heart"))
D = G.shape[0]
ys, xs = np.where(H.any(0))
y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 21, max(xs.min() - 20, 0), xs.max() + 21
vmax = np.percentile(G[G > 0], 99.5)
fig, axs = plt.subplots(3, D, figsize=(1.5 * D, 4.8))
for z in range(D):
    for r, (img, kw) in enumerate(((G[z], dict(vmin=0, vmax=vmax)), (V[z], dict(vmin=0, vmax=vmax)),
                                   (np.abs(V[z] - G[z]), dict(vmin=0, vmax=vmax / 3)))):
        ax = axs[r, z]
        ax.imshow(img[y0:y1, x0:x1], cmap="gray", **kw); ax.set_xticks([]); ax.set_yticks([])
        if z == 0:
            ax.set_ylabel(("GT", "pred", "|err|")[r], fontsize=9)
    axs[0, z].set_title(f"z{z}", fontsize=8)
fig.suptitle(sys.argv[3], fontsize=10)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=90)
print("saved", sys.argv[2])
