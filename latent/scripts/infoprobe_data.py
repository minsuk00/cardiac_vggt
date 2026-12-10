"""docs/142 §16 Stage 1 (goal 7): data for the own-error information probe. Frozen R, no training.
Per episode (N=60, seq, as probe_delta.py): R's base pass -> Delta_R, c_R; the GT-optimal Delta fix at R's c by the
probe_delta ORACLE procedure (smooth per-frame 32x32 control grid, CAP 6 mm, Adam lr 0.2, 30 detached passes against
the GT residual; = §15c's ORACLE arm at anchor R, +3.63 dB on val). Stored per frame (fp16):
  x : [frame, y_self, y_gt, Delta_R (3, mm), c_R, fov]       y_* = V_self / GT sampled at the frame's landing (Delta_R)
  t : T = Delta* - Delta_R (3, mm)                            target
  m : vote-weighted heart mask (R's c)                         loss / metric weight
train: N_TRAIN episodes from the train split (subject 7*i mod n, rng 9000+i), FPE frames per episode drawn with
       probability ~ heart-weight mass, cropped CROPxCROP around the plane's heart centre.  -> <out>/train.pt
val  : not stored; latent/scripts/infoprobe_eval.py recomputes the 30 stratified val episodes (rng 777+vi).

    python -m latent.scripts.infoprobe_data --out temp/owned1/iter3/infoprobe
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import latent.iter_corrector as IC
import latent.train_splat as TSP
from latent import train as L
from latent.splat_v0 import vote
from latent.train_iter import BASE_R, base_pass, load_base
from vggt.utils.splat import sample_volume

PASSES, G, CAP, LR = 30, 32, 6.0, 0.2
CROP, FPE = 128, 48


def oracle_fix(fr, zf, zs, D, d0, c, gt, hfr, MM):
    """probe_delta.run_arm('ORACLE') at fixed c -> (Delta* - Delta_R in mm (n,S,S,3), vote-weighted heart mask m)."""
    n = fr.shape[0]
    phi = torch.zeros(n, 3, G, G, device=fr.device, requires_grad=True)
    opt = torch.optim.Adam([phi], lr=LR)
    w, fov = IC.vote_weights(fr, c, D)
    m = (w * fov * hfr).detach()
    msum = m.sum().clamp(min=1e-6)

    def fix(p):                                                                      # mm
        up = F.interpolate(p, size=fr.shape[-1], mode="bicubic", align_corners=True)
        return (CAP * torch.tanh(up / CAP)).permute(0, 2, 3, 1)

    for _ in range(PASSES):
        d = d0 + fix(phi) / MM
        y = sample_volume(gt[None], IC.landing(zf, d).reshape(1, -1, 3), zs).view_as(fr)
        loss = ((fr - y).abs() * m).sum() / msum
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return fix(phi).detach(), m, fov


@torch.no_grad()
def episode_tensors(trunk, head, b, ep, dev, MM):
    """-> dict of full-episode fp32 tensors (all frames): x (n,8,S,S), t (n,3,S,S), m (n,S,S), plus vote inputs."""
    fr, zf, zs, D, d0, c0 = base_pass(trunk, head, b, ep, dev)
    fr, d0, c0 = fr.float(), d0.float(), c0.float()
    K = fr.shape[0] // D
    gt = torch.as_tensor(ep["gt"], device=dev).float()
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    hfr = heart.float().repeat_interleave(K, 0)
    with torch.enable_grad():
        t, m, fov = oracle_fix(fr, zf, zs, D, d0, c0, gt, hfr, MM)
    V = vote(fr, zf, d0, c0, zs, D, chunk=IC.VOTE_CHUNK)[0]
    pos = IC.landing(zf, d0).reshape(1, -1, 3)
    y_self = sample_volume(V[None], pos, zs).view_as(fr)
    y_gt = sample_volume(gt[None], pos, zs).view_as(fr)
    x = torch.stack([fr, y_self, y_gt, *(d0 * MM).unbind(-1), c0, fov], 1)
    return {"x": x, "t": t.permute(0, 3, 1, 2), "m": m, "fr": fr, "zf": zf, "zs": zs, "D": D, "d0": d0, "c0": c0,
            "gt": gt, "heart": heart, "K": K}


def crop_frames(e, rng):
    """FPE frames ~ heart-weight mass, each cropped CROPxCROP around its plane's heart centre (fp16, CPU)."""
    mass = e["m"].sum((1, 2)).double().cpu().numpy()
    if mass.sum() <= 0:
        return None
    idx = rng.choice(len(mass), size=min(FPE, int((mass > 0).sum())), replace=False, p=mass / mass.sum())
    S, K = e["x"].shape[-1], e["K"]
    xs, ts, ms = [], [], []
    for i in idx:
        hp = e["heart"][i // K]
        ys, xs_ = torch.nonzero(hp, as_tuple=True)
        cy, cx = (int(ys.float().mean()), int(xs_.float().mean())) if len(ys) else (S // 2, S // 2)
        y0, x0 = min(max(cy - CROP // 2, 0), S - CROP), min(max(cx - CROP // 2, 0), S - CROP)
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        xs.append(e["x"][i][:, sl[0], sl[1]]); ts.append(e["t"][i][:, sl[0], sl[1]]); ms.append(e["m"][i][sl])
    return torch.stack(xs).half().cpu(), torch.stack(ts).half().cpu(), torch.stack(ms).half().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="temp/owned1/iter3/infoprobe")
    ap.add_argument("--n-train", type=int, default=160)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    trunk, head, cfg = load_base(BASE_R, dev)
    head.eval()
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    MM = torch.tensor(IC.MM_PER_NORM, device=dev)
    tds = L.make_ds(cfg, "train")
    tsub = L.Subjects(tds, len(tds.subjects), seeded=True)
    X, T, M, EP = [], [], [], []
    for i in range(a.n_train):
        t0 = time.time()
        si = (7 * i) % len(tds.subjects)
        b = tsub[si]
        ep = TSP.episode(b, resp_cfg, np.random.default_rng(9000 + i), dev, 60, 60, "seq")
        if ep["heart"] is None or not ep["heart"].any():
            continue
        e = episode_tensors(trunk, head, b, ep, dev, MM)
        c = crop_frames(e, np.random.default_rng(9000 + i))
        if c is None:
            continue
        X.append(c[0]); T.append(c[1]); M.append(c[2]); EP += [i] * len(c[0])
        tn = float((e["t"].norm(dim=1) * e["m"]).sum() / e["m"].sum())
        print(f"train {i + 1}/{a.n_train} subj {si} D {e['D']} frames {len(c[0])} |T| {tn:.2f} mm {time.time() - t0:.0f}s",
              flush=True)
        del e
    torch.save({"x": torch.cat(X), "t": torch.cat(T), "m": torch.cat(M), "ep": torch.tensor(EP),
                "channels": ["frame", "y_self", "y_gt", "dR_x", "dR_y", "dR_z", "c_R", "fov"]},
               os.path.join(a.out, "train.pt"))
    print("saved", sum(len(x) for x in X), "frames")


if __name__ == "__main__":
    main()
