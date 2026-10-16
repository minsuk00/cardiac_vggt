"""Within-window oracle on the seq val episodes (seed 777+i, as train_trunk.evaluate draws them):
per plane, the frame of ITS window closest to the target (phase + breathing score of latent.train),
reference plane = f_ref. Heart PSNR vs GT. Also: the same oracle over all 60 frames, and frame0."""
import os
import sys

import numpy as np
import torch

R = "/home/minsukc/vggt-latent2"
sys.path[:0] = [R]
os.chdir(R)
import latent.train_trunk_seq  # noqa: E402,F401
import latent.train as L  # noqa: E402
from inference.load_run import read_run_config  # noqa: E402

dev = torch.device("cuda:0")
cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
resp = dict(cfg["data"]["augmentation"]["respiratory"])
items = [L.Subjects(L.make_ds(cfg, "val"), 30, seeded=True)[i] for i in range(30)]
res = {}
for K in (6, 12, 60):
    rows = []
    for i, b in enumerate(items):
        ep = L.oracle_episode(b, resp, np.random.default_rng(777 + i), dev, 60, K, rand=True)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        rng = np.random.default_rng(777 + i)                       # replay oracle_episode's first draws
        D = ep["gt"].shape[0]
        pos = L.hrv_positions(D, 60, rng)
        disp = L.fd.sample_breathing(D, 60, resp, rng)
        f_ref = int(ep["cand"][ep["ref"], ep["tslot"]])
        assert int(rng.integers(60)) == f_ref                        # replay is in sync
        t = pos[ep["ref"], f_ref]
        d = np.abs(pos - t) % L.T12
        s = -(np.minimum(d, L.T12 - d) / L.SIG_PHI) ** 2 - (np.abs(disp[..., 0]) / L.SIG_DZ) ** 2
        c = ep["cand"]
        pick = c[np.arange(D), np.take_along_axis(s, c, 1).argmax(1)]
        pick[ep["ref"]] = f_ref
        ar = torch.arange(D, device=dev)
        V = ep["bundle"][torch.as_tensor(pick, device=dev), ar].float()
        f0 = c[:, 0].copy(); f0[ep["ref"]] = f_ref
        V0 = ep["bundle"][torch.as_tensor(f0, device=dev), ar].float()
        rows.append((L.heart_psnr(V, ep["gt"], ep["heart"]), L.heart_psnr(V0, ep["gt"], ep["heart"])))
    r = np.mean(rows, 0)
    print(f"K={K}: oracle-in-window {r[0]:.2f}  frame0 {r[1]:.2f}  n={len(rows)}", flush=True)
