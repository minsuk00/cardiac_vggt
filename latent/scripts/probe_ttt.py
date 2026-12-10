"""docs/142 §14: per-subject test-time fit of a confidence offset against the anchor-held-out reference plane (frozen
networks; debate 2026-11-08, the one iterative path not ruled out). Same 30 val episodes, base CTRL (ctrl_ft) for c / Delta;
per-frame features = R's frozen trunk tokens (blocks 11 + 23, mean-pooled, as probe_setprobe.py), PCA'd per subject to k
dims and z-scored. c'_f = c0_f + z_f . w (one w per subject, shared by every plane).
  ttt  : w by Adam on the GT-free loss |V_loo(x + Delta_a) - I_a| over the anchor frame a's pixels in a central crop and FOV,
         V_loo = vote with the anchor excluded (its c set to -1e4); + lam |w|^2. Iterations = Adam steps.
  ceil : w by ridge of -|dphi| (z-scored) on the reference plane's siblings only (LABELS: measurement ceiling of this rule,
         never a method), scaled by alpha (swept, best chosen over the cohort).
  rand : random w with the ttt w's norm (negative control).
Metric: heart PSNR pooled over non-reference planes vs CTRL, per subject; reference-plane siblings' mass within +-0.5 bin
(anchor excluded). Pass (docs/142 §14): ceil >= +1 dB (else the path is dead at its own ceiling); ttt >= +0.3 dB in >= 50 %
of subjects; rand ~ 0.

    python -m latent.scripts.probe_ttt temp/owned1/iter2/ttt temp/owned1/iter2/ctrl_ft:best.pt [n_subjects]
"""
import json
import os
import sys
import time

import numpy as np
import torch

import latent.iter_corrector as IC
import latent.train_splat as TSP
import latent.trunk_corrector as TC
from latent import train as L
from latent.splat_v0 import GRID, vote
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, base_pass, load_base
from vggt.utils.checkpoint_stage import stage_checkpoint_to_local
from vggt.utils.splat import sample_volume

OUT = sys.argv[1]
NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 30
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
run, ck = sys.argv[2].split(":")
tc = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=json.load(open(os.path.join(run, "args.json")))["kind"]).to(dev).eval()
tc.load_state_dict(torch.load(stage_checkpoint_to_local(os.path.join(run, ck)), map_location=dev, weights_only=False)["model"])
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
KDIM, STEPS, LR, LAM = 8, 60, 0.05, 1e-3
ALPHAS = [0.25, 0.5, 1, 2, 4]
rec = {}
_hrv = L.hrv_positions


def _rec(*x):
    rec["pos"] = _hrv(*x)
    return rec["pos"]


L.hrv_positions = _rec
xs = torch.linspace(-1, 1, GRID, device=dev)
yy, xx = torch.meshgrid(xs, xs, indexing="ij")
crop = torch.zeros(GRID, GRID, dtype=torch.bool, device=dev)
crop[80:176, 80:176] = True


def pooled_psnr(V, gt, heart, fov, planes):
    se = sum(float(((V[p] - gt[p]) ** 2)[heart[p] & fov[p]].sum()) for p in planes)
    n = sum(int((heart[p] & fov[p]).sum()) for p in planes)
    return float(-10 * np.log10(max(se / max(n, 1), 1e-12)))


vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
rows = []
for n, vi in enumerate(stratified_indices(vds, 6)[:NMAX]):
    t0 = time.time()
    rec.clear()
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    keep = {}
    with torch.no_grad():
        fr, zf, zs, D, _, _ = base_pass(trunk, head, b, ep, dev, keep=keep)
        tok = torch.cat([keep["outs"][1].float().mean(1), keep["outs"][3].float().mean(1)], 1)
        a_idx = keep["ref_idx"]
        images = keep["images"]
        del keep
        _, z_idx, is_ref, z_plane, _ = TSP.inputs(b, ep, dev)
        K = fr.shape[0] // D
        _, d, c = TC.iterate(tc, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, 1, "ft")
        d, c = d.float(), c.float()
    fr = fr.float()
    ref = ep["ref"]
    pos, cand = np.asarray(rec["pos"]), ep["cand"]
    target = float(pos[ref, cand[ref, ep["tslot"]]])
    dd = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = np.minimum(dd, L.T12 - dd).reshape(-1)                                    # (D*K,) plane-major
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    gt = torch.as_tensor(ep["gt"], device=dev).float()
    fov = (fr.view(D, K, GRID, GRID) > 1e-3).any(1)
    planes = [p for p in range(D) if p != ref and (heart[p] & fov[p]).sum() > 20]
    if not planes:
        continue
    # per-subject PCA of the frame tokens -> z (D*K, KDIM), z-scored
    tc_ = tok - tok.mean(0)
    U, S, _ = torch.linalg.svd(tc_, full_matrices=False)
    z = U[:, :KDIM] * S[:KDIM]
    z = (z - z.mean(0)) / z.std(0).clamp(min=1e-6)
    del tok, tc_, U
    sib = torch.arange(ref * K, (ref + 1) * K, device=dev)
    sib = sib[sib != a_idx]
    # anchor landing points + loss mask (GT-free: central crop, the anchor's own FOV)
    sc = torch.stack([xx, yy, zf[a_idx].float().expand(GRID, GRID)], -1)
    apos = (sc + d[a_idx]).reshape(1, -1, 3)
    I_a = fr[a_idx].reshape(-1)
    am = (crop & (fr[a_idx] > 1e-3)).reshape(-1).float()
    ex = torch.zeros(D * K, device=dev)
    ex[a_idx] = -1e4

    def V_of(w, loo=False):
        cc = c + (z @ w)[:, None, None] + (ex[:, None, None] if loo else 0)
        return vote(fr, zf, d, cc, zs, D, chunk=IC.VOTE_CHUNK)[0]

    def near_mass(w):
        cc = (c + (z @ w)[:, None, None])[sib]
        wt = torch.softmax(cc, 0)[:, heart[ref] & fov[ref]]
        return float((wt * torch.as_tensor(dphi[sib.cpu().numpy()] <= 0.5, device=dev).float()[:, None]).sum(0).mean())

    with torch.no_grad():
        V0 = V_of(torch.zeros(KDIM, device=dev))
    base = pooled_psnr(V0, gt, heart, fov, planes)
    r = {"subject": int(vi), "D": D, "ref": int(ref), "base": base, "mass0": near_mass(torch.zeros(KDIM, device=dev))}
    # ttt
    w = torch.zeros(KDIM, device=dev, requires_grad=True)
    opt = torch.optim.Adam([w], lr=LR)
    losses = []
    for s in range(STEPS):
        Vl = V_of(w, loo=True)
        smp = sample_volume(Vl[None], apos, zs).reshape(-1)
        loss = ((smp - I_a).abs() * am).sum() / am.sum().clamp(min=1) + LAM * (w ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    w = w.detach()
    with torch.no_grad():
        r["ttt"] = {"gain": pooled_psnr(V_of(w), gt, heart, fov, planes) - base, "mass": near_mass(w),
                    "loss0": losses[0], "loss1": losses[-1], "w_norm": float(w.norm())}
        g = torch.Generator(device="cpu").manual_seed(int(vi))
        wr = torch.randn(KDIM, generator=g).to(dev)
        wr = wr / wr.norm() * w.norm()
        r["rand"] = {"gain": pooled_psnr(V_of(wr), gt, heart, fov, planes) - base, "mass": near_mass(wr)}
        # ceiling: ridge of -|dphi| on the reference-plane siblings' z (labels, measurement only)
        Zs, ys = z[sib], -torch.as_tensor(dphi[sib.cpu().numpy()], device=dev).float()
        ys = (ys - ys.mean()) / ys.std().clamp(min=1e-6)
        wc = torch.linalg.solve(Zs.T @ Zs + 1.0 * torch.eye(KDIM, device=dev), Zs.T @ ys)
        pred_all = z @ wc
        wc = wc / pred_all.std().clamp(min=1e-6)
        rho_all = float(np.corrcoef((z @ wc).cpu().numpy(), -dphi)[0, 1])
        r["ceil"] = {"rho_all_planes": rho_all}
        for a in ALPHAS:
            r["ceil"][str(a)] = {"gain": pooled_psnr(V_of(a * wc), gt, heart, fov, planes) - base, "mass": near_mass(a * wc)}
    rows.append(r)
    print(f"val {n + 1}/{NMAX} D {D} base {base:.2f} ttt {r['ttt']['gain']:+.2f} (loss {r['ttt']['loss0']:.4f}->"
          f"{r['ttt']['loss1']:.4f}) rand {r['rand']['gain']:+.2f} ceil " +
          " ".join(f"{r['ceil'][str(a)]['gain']:+.2f}" for a in ALPHAS) + f" rho {rho_all:+.2f} | {time.time() - t0:.0f}s",
          flush=True)
    json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"), indent=1)

gain = lambda k: np.array([x[k]["gain"] for x in rows])  # noqa: E731
summ = {"n_subjects": len(rows), "mass0": float(np.mean([x["mass0"] for x in rows]))}
for k in ("ttt", "rand"):
    g = gain(k)
    summ[k] = {"gain": float(g.mean()), "median": float(np.median(g)), "frac_ge_0.3dB": float((g >= 0.3).mean()),
               "frac_gt0": float((g > 0).mean()), "mass": float(np.mean([x[k]["mass"] for x in rows]))}
ca = {}
for a in ALPHAS:
    g = np.array([x["ceil"][str(a)]["gain"] for x in rows])
    ca[str(a)] = {"gain": float(g.mean()), "median": float(np.median(g)), "frac_ge_0.3dB": float((g >= 0.3).mean()),
                  "mass": float(np.mean([x["ceil"][str(a)]["mass"] for x in rows]))}
best = max(ca, key=lambda a: ca[a]["gain"])
summ["ceil"] = {"best_alpha": best, "best": ca[best], "by_alpha": ca,
                "rho_all_planes": float(np.mean([x["ceil"]["rho_all_planes"] for x in rows]))}
summ["pass"] = {"ceil_ge_1dB": ca[best]["gain"] >= 1.0, "ttt": summ["ttt"]["frac_ge_0.3dB"] >= 0.5,
                "rand_null": abs(summ["rand"]["gain"]) < 0.1}
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
