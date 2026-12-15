"""CPU probe: ceiling of a BACKWARD-FETCH output (each output patch = real pixels of ONE frame of the plane's
window, optionally of neighbour planes z+-1, optionally at an integer in-plane offset), patch chosen by ORACLE
(min L2 to GT). Upper bound for 'hard-softmax fetch'; compares to window-oracle single frame per plane.
Seq val episodes exactly as latent/scripts/oracle_window.py + train_trunk_seq.seq_episode."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

R = "/home/minsukc/vggt-latent2"
sys.path[:0] = [R]
os.chdir(R)
import latent.train_trunk_seq as S  # noqa: E402
import latent.train as L  # noqa: E402
from inference.load_run import read_run_config  # noqa: E402

torch.set_num_threads(4)
dev = torch.device("cpu")
NSUB = int(sys.argv[1]) if len(sys.argv) > 1 else 6
P = 8          # patch size (px) for the oracle choice
SH = 3         # max |offset| px
cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
resp = dict(cfg["data"]["augmentation"]["respiratory"])
items = [L.Subjects(L.make_ds(cfg, "val"), 30, seeded=True)[i] for i in range(NSUB)]


def patch_pick(cands, gt):
    """cands (M, H, W), gt (H, W) -> per PxP patch the candidate with min SSE, assembled (H, W)."""
    e = F.avg_pool2d(((cands - gt) ** 2)[:, None], P)[:, 0]                       # (M, H/P, W/P)
    idx = e.argmin(0)
    up = idx.repeat_interleave(P, 0).repeat_interleave(P, 1)
    return torch.gather(cands, 0, up[None])[0]


def shifted(fr):
    out = [torch.roll(fr, (dy, dx), (-2, -1)) for dy in range(-SH, SH + 1) for dx in range(-SH, SH + 1)]
    return torch.cat(out, 0)


res = {}
for K in (12,):
    rows = []
    for i, b in enumerate(items):
        ep = S.seq_episode(b, resp, np.random.default_rng(777 + i), dev, 60, K)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        bund, gt, c, D = ep["bundle"].float(), ep["gt"].float(), ep["cand"], ep["gt"].shape[0]
        # COLLAGE CONTROL: score against the WRONG target (true target phase + 6 = half a cycle away);
        # the window frames are unchanged. A ceiling that stays high here measures collage flexibility.
        ph = torch.as_tensor(np.asarray(b["phases"]), dtype=torch.float32)
        tgt = float(np.argmin(np.abs([(gt - ph[j]).abs().mean().item() for j in range(12)])))
        gt = ph[int(tgt + 6) % 12].float()
        if os.environ.get("CTRL") == "z3":                                   # wrong LEVEL: plane z+3's GT
            gt = ep["gt"].float().roll(-3, 0)
        win = [bund[torch.as_tensor(c[z]), z] for z in range(D)]                  # (K, H, W) per plane
        V = {k: torch.zeros_like(gt) for k in ("own", "own+nb", "own+nb+shift", "own+shift")}
        for z in range(D):
            nb = torch.cat([win[j] for j in (z - 1, z, z + 1) if 0 <= j < D], 0)
            V["own"][z] = patch_pick(win[z], gt[z])
            V["own+nb"][z] = patch_pick(nb, gt[z])
            V["own+shift"][z] = patch_pick(shifted(win[z]), gt[z])
            V["own+nb+shift"][z] = patch_pick(shifted(nb), gt[z])
        r = {k: L.heart_psnr(v, gt, ep["heart"]) for k, v in V.items()}
        # plane-level best single frame (by GT SSE in heart, oracle) for comparison
        best = torch.stack([win[z][((win[z] - gt[z]) ** 2 * ep["heart"][z]).flatten(1).sum(1).argmin()]
                            for z in range(D)])
        r["plane_best1"] = L.heart_psnr(best, gt, ep["heart"])
        rows.append(r)
        print(K, i, {k: round(float(v), 2) for k, v in r.items()}, flush=True)
    res[K] = {k: float(np.mean([float(r[k]) for r in rows])) for k in rows[0]}
    print(f"K={K} n={len(rows)} MEAN", {k: round(v, 2) for k, v in res[K].items()}, flush=True)
