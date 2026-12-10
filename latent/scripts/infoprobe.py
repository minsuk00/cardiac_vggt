"""docs/142 §16 Stage 1 (goal 7): own-error information probe. Train one CNN per arm on the GT-optimal Delta fix T
(latent/scripts/infoprobe_data.py), then evaluate on the 30 stratified val episodes (rng 777+vi, as probe_delta.py).
Arms share the architecture and an 8-channel input layout; only the vote channels differ:
  SELF = [frame, y_self, E_self, Delta_R(3), c_R, fov]   E = (frame - y)*fov, y = R's own vote at the landing point
  NOFB = SELF with the y and E channels zeroed               (no vote information)
  SHUF = SELF with y (and E) taken from a frame of a different episode
  GT   = [frame, y_gt, E_gt, ...]                            (ceiling / plumbing check)
Probe: residual U-Net (3 levels, 48/96/192 ch), output 6*tanh(./6) mm, loss = vote-weighted heart MSE on T.
Eval per subject: EV = 1 - sum m|T - That|^2 / sum m|T|^2 (vs predicting no fix), and the applied-fix heart PSNR:
vote with Delta_R + That at R's c, minus R's. Also TRUE (apply T itself) as the reachable ceiling.

    python -m latent.scripts.infoprobe train --arm SELF --out temp/owned1/iter3/infoprobe
    python -m latent.scripts.infoprobe eval --out temp/owned1/iter3/infoprobe
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = ("SELF", "NOFB", "SHUF", "GT")
CAP = 6.0


def arm_input(x, arm, y_other=None):
    """x (B,8,H,W) = [frame, y_self, y_gt, dR(3), c, fov] -> (B,8,H,W) probe input for `arm`."""
    fr, fov = x[:, 0:1], x[:, 7:8]
    y = {"SELF": x[:, 1:2], "GT": x[:, 2:3], "SHUF": y_other, "NOFB": None}[arm]
    if y is None:
        y = torch.zeros_like(fr)
        e = torch.zeros_like(fr)
    else:
        e = (fr - y) * fov
    return torch.cat([fr, y, e, x[:, 3:7], fov], 1)


class Block(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(ci, co, 3, padding=1), nn.Conv2d(co, co, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, co), nn.GroupNorm(8, co)
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        return F.gelu(self.n2(self.c2(h)) + self.skip(x))


class Probe(nn.Module):
    def __init__(self, ci=8, w=(48, 96, 192)):
        super().__init__()
        self.e1, self.e2, self.e3 = Block(ci, w[0]), Block(w[0], w[1]), Block(w[1], w[2])
        self.m = Block(w[2], w[2])
        self.d2, self.d1 = Block(w[2] + w[1], w[1]), Block(w[1] + w[0], w[0])
        self.out = nn.Conv2d(w[0], 3, 1)
        self.register_buffer("mu", torch.zeros(ci)); self.register_buffer("sd", torch.ones(ci))

    def forward(self, x):
        x = (x - self.mu[None, :, None, None]) / self.sd[None, :, None, None]
        a = self.e1(x)
        b = self.e2(F.avg_pool2d(a, 2))
        c = self.m(self.e3(F.avg_pool2d(b, 2)))
        b = self.d2(torch.cat([F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False), b], 1))
        a = self.d1(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), a], 1))
        return CAP * torch.tanh(self.out(a) / CAP)


def train(a):
    dev = torch.device("cuda:0")
    d = torch.load(os.path.join(a.out, "train.pt"))
    X, T, M, EP = d["x"], d["t"], d["m"], d["ep"]
    n = len(X)
    g = torch.Generator().manual_seed(a.seed)
    torch.manual_seed(a.seed)
    net = Probe().to(dev)
    with torch.no_grad():                                                           # input normalisation (train stats)
        sub = torch.randperm(n, generator=g)[:512]
        xin = arm_input(X[sub].float().to(dev), a.arm, X[torch.randperm(n, generator=g)[:512], 1:2].float().to(dev))
        net.mu.copy_(xin.mean((0, 2, 3))); net.sd.copy_(xin.std((0, 2, 3)).clamp(min=1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    print(f"[{a.arm}] params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M frames {n}", flush=True)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, n, (a.bs,), generator=g)
        x, t, m = X[idx].float().to(dev), T[idx].float().to(dev), M[idx].float().to(dev)
        yo = None
        if a.arm == "SHUF":                                                          # partner frame from another episode
            j = torch.randint(0, n, (a.bs,), generator=g)
            same = EP[j] == EP[idx]
            j[same] = (j[same] + n // 2) % n
            yo = X[j, 1:2].float().to(dev)
        if torch.rand(1, generator=g).item() < 0.5:                                  # flip aug (x and y flip of Delta)
            x, t, m = x.flip(-1), t.flip(-1), m.flip(-1)
            yo = yo.flip(-1) if yo is not None else None
            x[:, 3] = -x[:, 3]; t[:, 0] = -t[:, 0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(arm_input(x, a.arm, yo))
        loss = (((p.float() - t) ** 2).sum(1) * m).sum() / m.sum().clamp(min=1e-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sch.step()
        if step % 250 == 0:
            print(f"[{a.arm}] step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save({"model": net.state_dict(), "arm": a.arm, "seed": a.seed}, os.path.join(a.out, f"probe_{a.arm}_s{a.seed}.pt"))


@torch.no_grad()
def evaluate(a):
    import latent.iter_corrector as IC
    import latent.train_splat as TSP
    from latent import train as L
    from latent.scripts.infoprobe_data import episode_tensors
    from latent.splat_v0 import vote
    from latent.strat_val import stratified_indices
    from latent.train_iter import BASE_R, load_base

    dev = torch.device("cuda:0")
    trunk, head, cfg = load_base(BASE_R, dev)
    head.eval()
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    MM = torch.tensor(IC.MM_PER_NORM, device=dev)
    nets = {}
    for arm in ARMS:
        for s in a.seeds:
            p = os.path.join(a.out, f"probe_{arm}_s{s}.pt")
            net = Probe().to(dev).eval()
            net.load_state_dict(torch.load(p, map_location=dev)["model"])
            nets[f"{arm}_s{s}"] = net
    vds = L.make_ds(cfg, "val")
    vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
    rows, prev_y = [], None
    for k, vi in enumerate(stratified_indices(vds, 6)[:a.n]):
        t0 = time.time()
        b = vsub[vi]
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        e = episode_tensors(trunk, head, b, ep, dev, MM)
        x, T, m = e["x"], e["t"], e["m"]
        n = x.shape[0]
        ysh = None
        if prev_y is not None:                                                       # SHUF partner: previous val episode
            ysh = prev_y[torch.arange(n) % prev_y.shape[0]].to(dev)
        prev_y = x[:, 1:2].cpu()

        def psnr_with(fix):
            V = vote(e["fr"], e["zf"], e["d0"] + fix.permute(0, 2, 3, 1) / MM, e["c0"], e["zs"], e["D"], chunk=IC.VOTE_CHUNK)[0]
            return L.heart_psnr(V, e["gt"], e["heart"])

        def ev(p):
            msum = m.sum()
            return float(1 - (((T - p) ** 2).sum(1) * m).sum() / (((T ** 2).sum(1) * m).sum()).clamp(min=1e-9)), float(msum)

        r = {"subject": int(vi), "D": e["D"], "R": L.heart_psnr(vote(e["fr"], e["zf"], e["d0"], e["c0"], e["zs"], e["D"],
                                                                    chunk=IC.VOTE_CHUNK)[0], e["gt"], e["heart"]),
             "TRUE": psnr_with(T), "arms": {}}
        for name, net in nets.items():
            arm = name.split("_s")[0]
            if arm == "SHUF" and ysh is None:
                continue
            p = torch.cat([net(arm_input(x[i:i + 64], arm, None if ysh is None else ysh[i:i + 64]).float())
                           for i in range(0, n, 64)])
            r["arms"][name] = {"ev": ev(p)[0], "psnr": psnr_with(p)}
        rows.append(r)
        print(f"val {k + 1}/{a.n} D {e['D']} R {r['R']:.2f} TRUE {r['TRUE'] - r['R']:+.2f} " +
              " ".join(f"{nm} ev {v['ev']:.3f} {v['psnr'] - r['R']:+.2f}" for nm, v in r["arms"].items()) +
              f" | {time.time() - t0:.0f}s", flush=True)
        json.dump(rows, open(os.path.join(a.out, "eval_rows.json"), "w"), indent=1)
        del e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--out", default="temp/owned1/iter3/infoprobe")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
