"""docs/141 §5 step 3 (frozen R, no training of R): does a GT-free residual add phase information beyond R's tokens?
Per frame (episodes as latent/scripts/probe_tokens.py, N=60): tokens = mean-pooled block-11 + 23 (4096-d), and
spatial maps average-pooled to 16 x 16 (one cell = 16 px = 22 mm, the token grid) over the frame's FOV:
  pix   the frame I and the reference frame I_ref (control: spatial pixels without any residual)
  res   GT-free residuals: |I - y_LOO| at the frame's landing points (y_LOO = R's c-weighted vote of the other
        frames); |I - V(landing z -+ one plane)| for both adjacent planes (cross-plane) and the inward one (toward
        the reference plane; on the reference plane |I - I_ref|); + centre-crop means and mean log1p(LOO weight)
  it    res recomputed after one probe-driven reweight c' = c0 - alpha_1 * pred (the iteration bet)
  gt    positive control: |I - GT(landing)| (NOT GT-free; the probe must reach rho >> 0.42 with it)
Every arm gets |z - z_ref|. One permutation-invariant set-probe per arm, identical architecture (token proj + feature
MLP -> 2 self-attention layers over the plane's frames + the reference frame's token, no positional encoding ->
per-frame |dphi|); an input an arm does not get is zeroed, so capacity is equal across arms.
Arms: tok (ZERO control), tok+pix (spatial-pixel control), tok+pix+res, tok+pix+res+it, tok+pix+shuf (res shuffled
across a plane's frames: negative control), pix+res (no tokens), tok+pix+gt (positive control). Scored on the
stratified 30 val: within-plane Spearman rho to |dphi|, and heart PSNR of the vote with c' = c0 - alpha * pred
(alpha swept), per subject. The residual's effect = tok+pix+res vs max(tok, tok+pix).

    python -m latent.scripts.probe_setprobe [--n-train 200] --out temp/owned1/iter2/setprobe
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import latent.iter_corrector as IC
import latent.train_splat as TSP
from latent import train as L
from latent.splat_v0 import vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, base_pass, load_base
from vggt.utils.splat import sample_volume

ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
ALPHA1 = 1.0                                     # the "it" features' reweight (best alpha of the §3.7 token probe)
G = 16                                           # spatial pooling grid
ap = argparse.ArgumentParser()
ap.add_argument("--n-train", type=int, default=200)
ap.add_argument("--n-hold", type=int, default=20, help="extra train subjects for early stopping")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--max-subjects", type=int, default=0, help="SMOKE: cap train and val subjects")
ap.add_argument("--out", default="temp/owned1/iter2/setprobe")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
rec = {}
_hrv = L.hrv_positions


def _pos(*x):
    rec["pos"] = _hrv(*x)
    return rec["pos"]


L.hrv_positions = _pos


def gmap(x, m):
    """(n, S, S) values, mask -> (n, G*G) mask-weighted cell means."""
    return (F.adaptive_avg_pool2d((x * m)[:, None], G) / F.adaptive_avg_pool2d(m[:, None], G).clamp(min=1e-6)).flatten(1)


def ctr(x, m):
    c = slice(64, 192)
    return ((x * m)[:, c, c].sum((1, 2)) / m[:, c, c].sum((1, 2)).clamp(min=1))[:, None]


@torch.no_grad()
def residual_feats(fr, zf, d, c, zs, D, ref, ref_idx, gt=None):
    """-> GT-free res (n, 4 G^2 + 5), or with gt the positive control (n, G^2 + 1)."""
    n, S = fr.shape[0], fr.shape[-1]
    K = n // D
    I = fr.float()
    _, fov = IC.vote_weights(fr, c, D)
    pos = IC.landing(zf, d)
    if gt is not None:
        e = (I - sample_volume(gt[None].float(), pos.reshape(1, -1, 3), zs).view(n, S, S)).abs()
        return torch.cat([gmap(e, fov), ctr(e, fov)], 1)
    yh, wl = IC.loo_sim(fr, zf, d, c, zs, D)
    mloo = fov * (wl > 0)
    e_loo = (I - yh).abs()
    V = vote(fr, zf, d, c, zs, D, chunk=IC.VOTE_CHUNK)[0]
    plane = torch.arange(D, device=dev).repeat_interleave(K)
    nb = []
    for s in (-1, 1):                                                              # one plane down / up
        p = pos.clone(); p[..., 2] += s / zs
        e = (I - sample_volume(V[None], p.reshape(1, -1, 3), zs).view(n, S, S)).abs()
        nb.append((e, ((plane + s >= 0) & (plane + s < D)).float()[:, None, None] * fov))
    e_ref = (I - I[ref_idx]).abs()
    inward = torch.where((plane < ref)[:, None, None], nb[1][0], nb[0][0])
    inward = torch.where((plane == ref)[:, None, None], e_ref, inward)
    m_in = torch.where((plane == ref)[:, None, None], fov, torch.where((plane < ref)[:, None, None], nb[1][1], nb[0][1]))
    both = (nb[0][0] * nb[0][1] + nb[1][0] * nb[1][1]) / (nb[0][1] + nb[1][1]).clamp(min=1)
    m_both = (nb[0][1] + nb[1][1]).clamp(max=1)
    return torch.cat([gmap(e_loo, mloo), gmap(nb[0][0], nb[0][1]), gmap(nb[1][0], nb[1][1]), gmap(inward, m_in),
                      ctr(e_loo, mloo), ctr(both, m_both), ctr(inward, m_in), ctr(e_ref, fov),
                      ctr(torch.log1p(wl), fov)], 1)


@torch.no_grad()
def run_episode(b, seed, keep=None):
    rec.clear()
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(seed), dev, 60, 60, "seq")
    return ep, base_pass(trunk, head, b, ep, dev, keep=keep)


@torch.no_grad()
def collect(b, seed):
    """Per-frame CPU features of one episode (the GPU vote inputs are rebuilt by run_episode when needed)."""
    keep = {}
    ep, (fr, zf, zs, D, d0, c0) = run_episode(b, seed, keep)
    if ep["heart"] is None or not ep["heart"].any():
        return None
    pos, cand, ref = np.asarray(rec["pos"]), ep["cand"], ep["ref"]
    target = float(pos[ref, cand[ref, ep["tslot"]]])
    dd = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = torch.tensor(np.minimum(dd, L.T12 - dd), dtype=torch.float32).flatten()
    ref_idx = keep["ref_idx"]
    tok = torch.cat([keep["outs"][1].float().mean(1), keep["outs"][3].float().mean(1)], 1).half().cpu()
    del keep
    K = fr.shape[0] // D
    plane = torch.arange(D).repeat_interleave(K)
    one = torch.ones_like(fr, dtype=torch.float32)
    pix = torch.cat([gmap(fr.float(), one), gmap(fr[ref_idx].float().expand_as(fr), one)], 1).half().cpu()
    c = c0.float()
    return dict(tok=tok, pix=pix, geo=((plane - ref).abs().float() / 10.0)[:, None], dphi=dphi, D=D, K=K, ref=ref,
                ref_idx=ref_idx, seed=seed,
                res=residual_feats(fr, zf, d0, c, zs, D, ref, ref_idx).half().cpu(),
                gtf=residual_feats(fr, zf, d0, c, zs, D, ref, ref_idx, gt=ep["gt"]).half().cpu())


class SetProbe(nn.Module):
    """Per plane: [frames' tokens + features] + the reference frame's token (flagged) -> 2 self-attention layers
    (no positional encoding: permutation-equivariant over the frames) -> per-frame |dphi|."""

    def __init__(self, nfeat, d=192):
        super().__init__()
        self.tok = nn.Linear(4096, d)
        self.feat = nn.Sequential(nn.Linear(nfeat, d), nn.GELU(), nn.Linear(d, d))
        self.flag = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)

    def forward(self, tok, feat, ref_tok):
        """tok (P, K, 4096), feat (P, K, F), ref_tok (P, 4096) -> (P, K)."""
        x = self.tok(tok) + self.feat(feat)
        r = (self.tok(ref_tok) + self.flag)[:, None]
        return self.out(self.enc(torch.cat([r, x], 1))[:, 1:])[..., 0]


BLOCKS = ("pix", "res", "res_it", "gtf")


def norm_stats(items):
    out = {}
    for k in BLOCKS + ("tok",):
        x = torch.cat([it[k].float() for it in items])
        out[k] = (x.mean(0), x.std(0).clamp(min=1e-6))
    return out


def arm_inputs(it, arm, st):
    """-> (P, K, 4096), (P, K, F), (P, 4096) for one episode; inputs the arm does not get are zeros."""
    D, K = it["D"], it["K"]
    use = set(arm.split("+"))
    tok = (it["tok"].float() - st["tok"][0]) / st["tok"][1] if "tok" in use else torch.zeros(D * K, 4096)
    parts = [it["geo"]]
    for k, flag in (("pix", "pix"), ("res", "res"), ("res_it", "it"), ("gtf", "gt")):
        if flag in use or (k == "res" and "shuf" in use):
            x = (it[k].float() - st[k][0]) / st[k][1]
            if "shuf" in use and k == "res":
                g = torch.Generator().manual_seed(it["seed"])
                x = x.view(D, K, -1)[:, torch.randperm(K, generator=g)].reshape(D * K, -1)
        else:
            x = torch.zeros(D * K, st[k][0].numel())
        parts.append(x)
    return tok.view(D, K, -1), torch.cat(parts, 1).view(D, K, -1), tok[it["ref_idx"]].expand(D, -1)


def fit(arm, tr, ho, st):
    torch.manual_seed(0)
    m = SetProbe(1 + sum(st[k][0].numel() for k in BLOCKS)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
    best, best_sd = 1e9, None
    for epoch in range(a.epochs):
        m.train()
        for i in np.random.default_rng(epoch).permutation(len(tr)):
            t, f, r = (x.to(dev) for x in arm_inputs(tr[i], arm, st))
            loss = ((m(t, f, r) - tr[i]["dphi"].view(tr[i]["D"], -1).to(dev)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            hl = float(np.mean([((m(*(x.to(dev) for x in arm_inputs(it, arm, st))).cpu() - it["dphi"].view(it["D"], -1)) ** 2).mean()
                                for it in ho]))
        if hl < best:
            best, best_sd = hl, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_sd)
    m.eval()
    print(f"  {arm}: hold-out mse {best:.3f}", flush=True)
    return m


def rho_planes(pred, true, D, K):
    r = lambda x: torch.argsort(torch.argsort(x.view(D, K), -1), -1).double()  # noqa: E731
    p, t = r(pred), r(true)
    p, t = p - p.mean(1, keepdim=True), t - t.mean(1, keepdim=True)
    return float(((p * t).sum(1) / (p.norm(dim=1) * t.norm(dim=1)).clamp(min=1e-9)).mean())


@torch.no_grad()
def predict(m, it, arm, st):
    return m(*(x.to(dev) for x in arm_inputs(it, arm, st))).flatten().float()


@torch.no_grad()
def add_iter_feats(items, m, st):
    """res_it: the GT-free residual features after one reweight with the tok+pix+res probe's prediction."""
    for n, it in enumerate(items):
        _, (fr, zf, zs, D, d0, c0) = run_episode(it["sample"](), it["seed"])
        c1 = c0.float() - ALPHA1 * predict(m, it, "tok+pix+res", st)[:, None, None]
        it["res_it"] = residual_feats(fr, zf, d0, c1, zs, D, it["ref"], it["ref_idx"]).half().cpu()
        print(f"iterate features {n + 1}/{len(items)}", flush=True)


vds, tds = L.make_ds(cfg, "val"), L.make_ds(cfg, "train")
ntr = a.n_train + a.n_hold
if a.max_subjects:
    ntr = min(ntr, a.max_subjects)
tidx = np.random.default_rng(1).choice(len(tds.subjects), ntr, replace=False)
tsub = L.Subjects(tds, len(tds.subjects), seeded=True)
train = []
for n, i in enumerate(tidx):
    it = collect(tsub[i], 5000 + int(i))
    if it is not None:
        it["sample"] = lambda i=int(i): tsub[i]
        train.append(it)
    print(f"train {n + 1}/{ntr}", flush=True)
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
vidx = stratified_indices(vds, 6)[: a.max_subjects or None]
val = []
for n, vi in enumerate(vidx):
    it = collect(vsub[vi], 777 + vi)
    if it is not None:
        it.update(subject=int(vi), sample=lambda vi=vi: vsub[vi])
        val.append(it)
    print(f"val {n + 1}/{len(vidx)}", flush=True)
nho = max(1, round(len(train) * a.n_hold / ntr))
ho, tr = train[:nho], train[nho:]
for it in train + val:                                                         # placeholder until the iterate exists
    it["res_it"] = torch.zeros_like(it["res"])
st = norm_stats(tr)

ARMS = ["tok", "tok+pix", "tok+pix+res", "tok+pix+shuf", "pix+res", "tok+pix+gt"]
models = {arm: fit(arm, tr, ho, st) for arm in ARMS}
add_iter_feats(train + val, models["tok+pix+res"], st)                        # the one-iterate features
st = norm_stats(tr)                                                            # res_it stats (other blocks unchanged)
models["tok+pix+res+it"] = fit("tok+pix+res+it", tr, ho, st)
ARMS.append("tok+pix+res+it")

nres = st["res"][0].numel()
rows = []
for it in val:
    ep, (fr, zf, zs, D, d0, c0) = run_episode(it["sample"](), it["seed"])
    K = it["K"]
    psnr = lambda c: L.heart_psnr(vote(fr, zf, d0, c, zs, D, chunk=IC.VOTE_CHUNK)[0], ep["gt"], ep["heart"])  # noqa: E731
    r = {"subject": it["subject"], "base": psnr(c0), "rho": {},
         "rho_raw": {f"{k}_ctr{j}": rho_planes(it[k][:, j].float(), it["dphi"], D, K)          # single scalars, no fit
                     for k, js in (("res", range(nres - 5, nres)), ("res_it", range(nres - 5, nres)), ("gtf", [G * G]))
                     for j in js}}
    for arm in ARMS:
        p = predict(models[arm], it, arm, st)
        r["rho"][arm] = rho_planes(p.cpu(), it["dphi"], D, K)
        for al in ALPHAS:
            r[f"{arm}@{al}"] = psnr(c0 - al * p[:, None, None])
    rows.append(r)
    print(it["subject"], {k: round(v, 3) for k, v in r["rho"].items()}, flush=True)
json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)

summ = {"n_train": len(tr), "n_hold": len(ho), "n_val": len(rows), "arms": {},
        "rho_raw": {k: float(np.mean([x["rho_raw"][k] for x in rows])) for k in rows[0]["rho_raw"]}}
for arm in ARMS:
    best = max(ALPHAS, key=lambda al: np.mean([x[f"{arm}@{al}"] - x["base"] for x in rows]))
    g = np.array([x[f"{arm}@{best}"] - x["base"] for x in rows])
    summ["arms"][arm] = {"rho": float(np.mean([x["rho"][arm] for x in rows])), "best_alpha": best, "gain": float(g.mean()),
                         "n_ge_0p3": int((g >= 0.3).sum()),
                         "per_alpha": {al: float(np.mean([x[f"{arm}@{al}"] - x["base"] for x in rows])) for al in ALPHAS}}
ctrl = max(("tok", "tok+pix"), key=lambda k: summ["arms"][k]["gain"])          # the residual-free control
summ["control"] = ctrl
ca = summ["arms"][ctrl]["best_alpha"]
for arm in ARMS:
    if arm in ("tok", "tok+pix"):
        continue
    ba = summ["arms"][arm]["best_alpha"]
    d = np.array([x[f"{arm}@{ba}"] - x[f"{ctrl}@{ca}"] for x in rows])
    summ["arms"][arm]["vs_control"] = {"d_rho": summ["arms"][arm]["rho"] - max(summ["arms"]["tok"]["rho"], summ["arms"]["tok+pix"]["rho"]),
                                       "d_db": float(d.mean()), "frac_ge_0p3": float((d >= 0.3).mean())}
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
