"""Debate-4 decisive test (docs/141 §3.6): do R's frozen trunk tokens encode, per frame, the cardiac-phase distance to
the target |dphi| and the breathing offset |dz|? If not, GT-free feedback built on them has no target information
off the reference plane (information limit); if yes, the head corrector failed to use available information.

Per frame: mean-pooled block-11 + block-23 patch tokens (4096-d) -> ridge regression fitted on --n-train train
subjects, scored on the stratified 30 val subjects at N=60 (same episodes as train_iter's val). Score = mean over
planes of the within-plane Spearman rho(pred, truth) -- ranking frames within a plane is what a reweighting needs.
Baselines on the same split: ridge on pixels (16x16 frame + 16x16 reference frame), and R's own per-frame mean c.

    python -m latent.scripts.probe_tokens [--n-train 60] --out temp/owned1/iter/probe_tokens
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import latent.train_splat as TSP
from latent import train as L
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, base_pass, load_base

ap = argparse.ArgumentParser()
ap.add_argument("--n-train", type=int, default=60)
ap.add_argument("--out", default="temp/owned1/iter/probe_tokens")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])

rec = {}
_hrv, _br = L.hrv_positions, L.fd.sample_breathing
def _rec(key, fn):                                            # record the episode's per-frame phase / breathing
    def g(*x):
        rec[key] = fn(*x)
        return rec[key]
    return g


L.hrv_positions = _rec("pos", _hrv)
L.fd.sample_breathing = _rec("disp", _br)


def rankdata(x):
    return torch.argsort(torch.argsort(x, -1), -1).double()


def spearman_planes(pred, true, D, K):
    p, t = rankdata(pred.view(D, K)), rankdata(true.view(D, K))
    p, t = p - p.mean(1, keepdim=True), t - t.mean(1, keepdim=True)
    r = (p * t).sum(1) / (p.norm(dim=1) * t.norm(dim=1)).clamp(min=1e-9)
    return r


@torch.no_grad()
def collect(b, seed):
    rec.clear()
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(seed), dev, 60, 60, "seq")
    pos, disp, cand, ref = rec["pos"], rec["disp"], ep["cand"], ep["ref"]
    D, K = cand.shape
    target = float(pos[ref, cand[ref, ep["tslot"]]])
    f_pos = np.take_along_axis(np.asarray(pos), cand, 1)
    d = np.abs(f_pos - target) % L.T12
    dphi = np.minimum(d, L.T12 - d)
    dz = np.abs(np.take_along_axis(np.asarray(disp)[..., 0], cand, 1))
    keep = {}
    fr, zf, zs, D_, d0, c0 = base_pass(trunk, head, b, ep, dev, keep=keep)
    assert D_ == D
    tok = torch.cat([keep["outs"][1].float().mean(1), keep["outs"][3].float().mean(1)], 1).cpu()
    px = F.adaptive_avg_pool2d(fr[:, None].float(), 16).flatten(1).cpu()
    pref = px[keep["ref_idx"]].expand_as(px)
    cmean = c0.float().mean((1, 2)).cpu()
    del keep
    return dict(tok=tok, pix=torch.cat([px, pref], 1), c=cmean, dphi=torch.tensor(dphi).flatten().double(),
                dz=torch.tensor(dz).flatten().double(), D=D, K=K)


def gather(ds, idx, seed0):
    sub = L.Subjects(ds, len(ds.subjects), seeded=True)
    out = []
    for n, i in enumerate(idx):
        out.append(collect(sub[i], seed0 + i))
        print(f"  {n + 1}/{len(idx)}", flush=True)
    return out


def ridge(Xtr, ytr, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    Z = (Xtr - mu) / sd
    w = torch.linalg.solve(Z.T @ Z + lam * len(Z) * torch.eye(Z.shape[1], dtype=Z.dtype), Z.T @ (ytr - ytr.mean()))
    return lambda X: ((X - mu) / sd) @ w + ytr.mean()


vds, tds = L.make_ds(cfg, "val"), L.make_ds(cfg, "train")
val_idx = stratified_indices(vds, 6)
tr_idx = list(np.random.default_rng(0).choice(len(tds.subjects), a.n_train, replace=False))
print("train", flush=True)
tr = gather(tds, tr_idx, 5000)
print("val", flush=True)
va = gather(vds, val_idx, 777)

res = {}
for feat in ("tok", "pix"):
    Xtr = torch.cat([r[feat] for r in tr]).double()
    for tgt in ("dphi", "dz"):
        ytr = torch.cat([r[tgt] for r in tr])
        best = None
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):              # lam picked on a held-out 20 % of the TRAIN subjects
            cut = int(0.8 * len(tr))
            Xa, ya = torch.cat([r[feat] for r in tr[:cut]]).double(), torch.cat([r[tgt] for r in tr[:cut]])
            f = ridge(Xa, ya, lam)
            s = float(torch.cat([spearman_planes(f(r[feat].double()), r[tgt], r["D"], r["K"]) for r in tr[cut:]]).mean())
            best = max(best or (s, lam), (s, lam))
        f = ridge(Xtr, ytr, best[1])
        per = [float(spearman_planes(f(r[feat].double()), r[tgt], r["D"], r["K"]).mean()) for r in va]
        res[f"{feat}_{tgt}"] = dict(lam=best[1], rho_mean=float(np.mean(per)), rho_per_subject=per)
for tgt in ("dphi", "dz"):                                     # R's own c: high c should mean SMALL distance
    per = [float(spearman_planes(-r["c"].double(), r[tgt], r["D"], r["K"]).mean()) for r in va]
    res[f"Rc_{tgt}"] = dict(rho_mean=float(np.mean(per)), rho_per_subject=per)
json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
for k, v in res.items():
    print(f"{k:10s} within-plane spearman {v['rho_mean']:+.3f}", flush=True)
