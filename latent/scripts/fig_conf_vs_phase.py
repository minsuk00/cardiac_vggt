"""docs/142: per-frame vote weight vs distance to the target phase (frozen R and CTRL, no training), the same 30 val
episodes as probe_conf_dist.py. Per plane with heart pixels: each frame's weight = heart-pixel mean of softmax_K(c)*fov.
Phase labels for the plot only. -> temp/owned1/iter2/conf_vs_phase/frames.npz + figs/142_conf_vs_phase.png

    python -m latent.scripts.fig_conf_vs_phase [ctrl=temp/owned1/iter2/ctrl_ft:best.pt]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import latent.train_splat as TSP
import latent.trunk_corrector as TC
from latent import train as L
from latent.splat_v0 import GRID
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, load_base
from vggt.utils.checkpoint_stage import stage_checkpoint_to_local

OUT = "temp/owned1/iter2/conf_vs_phase"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
head.eval()
run, ck = (sys.argv[1].split("=")[1] if len(sys.argv) > 1 else "temp/owned1/iter2/ctrl_ft:best.pt").split(":")
tc = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind=json.load(open(os.path.join(run, "args.json")))["kind"]).to(dev).eval()
tc.load_state_dict(torch.load(stage_checkpoint_to_local(os.path.join(run, ck)), map_location=dev, weights_only=False)["model"])
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
rec = {}
_hrv, _br = L.hrv_positions, L.fd.sample_breathing


def _rec(key, fn):
    def g(*x):
        rec[key] = fn(*x)
        return rec[key]
    return g


L.hrv_positions = _rec("pos", _hrv)
L.fd.sample_breathing = _rec("disp", _br)

vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
P = {k: [] for k in ("subject", "plane", "dist", "is_anchor", "dphi", "dz", "w_R", "w_CTRL")}
for n, vi in enumerate(stratified_indices(vds, 6)):
    rec.clear()
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        continue
    pos, disp, cand, ref, ts = np.asarray(rec["pos"]), np.asarray(rec["disp"]), ep["cand"], ep["ref"], ep["tslot"]
    target = float(pos[ref, cand[ref, ts]])
    d = np.abs(np.take_along_axis(pos, cand, 1) - target) % L.T12
    dphi = np.minimum(d, L.T12 - d)
    dz = np.abs(np.take_along_axis(disp[..., 0], cand, 1))
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    zs = float(1.0 / (z_plane[1] - z_plane[0]))
    fr = frames.reshape(D * K, GRID, GRID)
    heart = torch.as_tensor(ep["heart"], device=dev).bool()
    fov = (frames.float() > 1e-3).any(1)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cR = head(trunk(images, z_idx, is_ref, zf, z_plane, K), images)[1].float()
        cC = TC.iterate(tc, trunk, head, images, z_idx, is_ref, zf, z_plane, K, fr, zs, 1, "ft")[2].float()
    for name, c in (("w_R", cR), ("w_CTRL", cC)):
        w = torch.softmax(c.view(D, K, GRID, GRID), 1)
        m = heart & fov
        wm = torch.stack([w[p][:, m[p]].mean(1) if m[p].sum() > 20 else torch.full((K,), float("nan"), device=dev)
                          for p in range(D)]).cpu().numpy()
        P[name].append(wm)
    for p in range(D):
        P["subject"].append(np.full(K, vi)); P["plane"].append(np.full(K, p)); P["dist"].append(np.full(K, abs(p - ref)))
        P["is_anchor"].append(np.arange(K) == ts if p == ref else np.zeros(K, bool))
        P["dphi"].append(dphi[p]); P["dz"].append(dz[p])
    print(f"val {n + 1}/30", flush=True)
A = {k: np.concatenate([x.reshape(-1) for x in v]) for k, v in P.items()}
np.savez(os.path.join(OUT, "frames.npz"), **A)

# ---------------- figure ----------------
INK, MUTED, GRIDC, NEAR, FAR = "#0b0b0b", "#52514e", "#e6e5e0", "#1baf7a", "#c3c2b7"
ok = ~np.isnan(A["w_R"]) & ~A["is_anchor"] & (A["dist"] > 0)
fig = plt.figure(figsize=(15, 8.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.55, wspace=0.28)

# (a) one example plane per model: per-frame weight, coloured by phase distance
sub0 = A["subject"][ok][0]
cands = [(s, p) for s, p in zip(A["subject"][ok], A["plane"][ok]) if s == sub0]
s_, p_ = sorted(set(cands), key=lambda t: t[1])[len(set(cands)) // 2]
sel = (A["subject"] == s_) & (A["plane"] == p_)
x = np.arange(sel.sum())
near = A["dphi"][sel] <= 0.5
for j, (key, title) in enumerate((("ideal", "Ideal: weight on the target-phase frames"), ("w_R", "R's confidence"),
                                  ("w_CTRL", "Fine-tuned R's confidence"))):
    ax = fig.add_subplot(gs[0, j])
    if key == "ideal":
        w = near / near.sum()
    else:
        w = A[key][sel]
    ax.bar(x, w, color=np.where(near, NEAR, FAR), width=0.85)
    ax.set_title(title, fontsize=11.5, loc="left", weight="bold", color=INK)
    ax.set_xlabel("frame (60 per plane ≈ 5 beats)", color=MUTED, fontsize=9.5)
    if j == 0:
        ax.set_ylabel("vote weight", color=MUTED)
    ax.set_ylim(0, max(0.35, w.max() * 1.1))
    ax.grid(axis="y", color=GRIDC, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    if key != "ideal":
        ax.text(0.98, 0.95, f"on-phase share {w[near].sum():.0%}", transform=ax.transAxes, ha="right", va="top",
                fontsize=10, color=INK)

# (b) pooled over 30 subjects, every non-reference plane: weight mass by phase distance
ax = fig.add_subplot(gs[1, :])
edges = np.arange(0, 6.5, 0.5)
ctr = (edges[:-1] + edges[1:]) / 2
groups = [("uniform (no confidence)", None, "#c3c2b7"), ("R", "w_R", "#2a78d6"), ("fine-tuned R", "w_CTRL", "#eb6834")]
keys = list(zip(A["subject"][ok], A["plane"][ok]))
nplanes = len(set(keys))
bw = 0.13
for i, (lab, key, col) in enumerate(groups):
    w = np.full(ok.sum(), 1 / 60) if key is None else A[key][ok]
    mass = np.histogram(A["dphi"][ok], edges, weights=w)[0] / nplanes
    ax.bar(ctr + (i - 1) * bw, mass, width=bw, color=col, label=lab, edgecolor="#fcfcfb", lw=1)
ax.set_xticks(edges)
ax.set_xlabel("distance of the frame's phase from the target phase (frames; 12 = one beat, max 6)", color=MUTED)
ax.set_ylabel("share of vote weight", color=MUTED)
ax.set_title("All 30 val subjects, all non-reference planes: where the vote weight goes", fontsize=11.5, loc="left",
             weight="bold", color=INK)
ax.legend(frameon=False, fontsize=10)
ax.grid(axis="y", color=GRIDC, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.tick_params(colors=MUTED)
ax.axvspan(0, 0.5, color=NEAR, alpha=0.12, lw=0)
ax.text(0.25, ax.get_ylim()[1] * 0.95, "target\nphase", ha="center", va="top", fontsize=9, color=INK)
fig.savefig("figs/142_conf_vs_phase.png", dpi=150, bbox_inches="tight")
for lab, key, _ in groups:
    w = np.full(ok.sum(), 1 / 60) if key is None else A[key][ok]
    print(lab, "on-phase share", float((w * (A["dphi"][ok] <= 0.5)).sum() / nplanes))
