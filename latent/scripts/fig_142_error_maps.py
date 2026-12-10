"""docs/142 §16b: what the own-error maps actually look like (frozen R, val, no training).
Per val episode (the §16 stratified set, rng 777+vi): R's base pass, then per frame
  E_self = frame - V(landing)          V = R's vote incl. the frame itself (the §15 corrector input)
  E_loo  = frame - V_{-f}(landing)     V without frame f (latent.iter_corrector.loo_sim)
  E_gt   = frame - GT(landing)
  T      = GT-optimal Delta fix (mm, infoprobe_data.oracle_fix), w = R's per-pixel vote weight (softmax over K)
and each frame's true cardiac-phase distance to the target + breathing displacement (captured from the episode RNG).
-> figs/142_error_maps.png (example frames), figs/142_error_stats.png (per-frame scatter), <out>/stats.json

    python -m latent.scripts.fig_142_error_maps --n 6
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import latent.iter_corrector as IC  # noqa: E402
import latent.train_splat as TSP  # noqa: E402
from latent import train as L  # noqa: E402
from latent.scripts.infoprobe_data import episode_tensors  # noqa: E402
from latent.strat_val import stratified_indices  # noqa: E402
from latent.train_iter import BASE_R, load_base  # noqa: E402

CAP = {}
_hrv, _br = L.hrv_positions, L.fd.sample_breathing


def _hrv_cap(*a, **k):
    CAP["pos"] = _hrv(*a, **k)
    return CAP["pos"]


def _br_cap(*a, **k):
    CAP["disp"] = _br(*a, **k)
    return CAP["disp"]


L.hrv_positions, L.fd.sample_breathing = _hrv_cap, _br_cap


def wcorr(a, b, w):
    a, b, w = a.flatten().double(), b.flatten().double(), w.flatten().double()
    w = w / w.sum()
    a, b = a - (w * a).sum(), b - (w * b).sum()
    return float((w * a * b).sum() / ((w * a * a).sum() * (w * b * b).sum()).sqrt().clamp(min=1e-12))


@torch.no_grad()
def one(trunk, head, b, vi, dev, MM):
    ep = TSP.episode(b, RESP, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    if ep["heart"] is None or not ep["heart"].any():
        return None
    pos, disp, ref = CAP["pos"], CAP["disp"], ep["ref"]
    assert (ep["cand"] == np.arange(60)[None]).all()                                 # seq, K = n_frames: frame k = stream k
    e = episode_tensors(trunk, head, b, ep, dev, MM)
    D, K = e["D"], e["K"]
    f_ref = int(ep["cand"][ref, ep["tslot"]])
    target = float(pos[ref, f_ref])
    dph = np.abs(pos - target) % L.T12
    dph = np.minimum(dph, L.T12 - dph).reshape(-1)                                    # (D*K,) plane-major, in 1/12 cycles
    br = np.linalg.norm(disp, axis=-1).reshape(-1)                                    # mm
    fr = e["fr"]
    y_loo, w_loo = IC.loo_sim(fr, e["zf"], e["d0"], e["c0"], e["zs"], D)
    w, fov = IC.vote_weights(fr, e["c0"], D)
    hfr = e["heart"].float().repeat_interleave(K, 0) * fov
    E = {"self": fr - e["x"][:, 1], "loo": torch.where(w_loo > 0, fr - y_loo, torch.zeros_like(fr)), "gt": fr - e["x"][:, 2],
         "VmGT": e["x"][:, 1] - e["x"][:, 2]}                                            # E_gt = E_self + (V - GT)
    Tn = e["t"].norm(dim=1)
    hs = hfr.sum((1, 2)).clamp(min=1)
    per = {"dphase": dph.tolist(), "breath_mm": br.tolist(), "plane": np.repeat(np.arange(D), K).tolist(),
           "wshare": ((w * hfr).sum((1, 2)) / hs).tolist(), "T": ((Tn * hfr).sum((1, 2)) / hs).tolist()}
    for k, v in E.items():
        per[k] = ((v.abs() * hfr).sum((1, 2)) / hs).tolist()
    m = e["m"]                                                                        # vote-weighted heart mask
    cor = {f"|E_{k}|~|T|": wcorr(v.abs(), Tn, m) for k, v in E.items()}
    cor.update({"E_self~E_gt": wcorr(E["self"], E["gt"], m), "E_loo~E_gt": wcorr(E["loo"], E["gt"], m)})
    eng = {k: float((v.abs() * hfr).sum()) for k, v in E.items()}
    low = torch.as_tensor(per["wshare"], device=dev) < 1 / K
    lowfrac = {k: float((v.abs() * hfr)[low].sum()) / max(eng[k], 1e-9) for k, v in E.items()}
    vw = {k: float((v.abs() * m).sum() / m.sum()) for k, v in E.items()}               # vote-weighted mean |E|
    uw = {k: float((v.abs() * hfr).sum() / hfr.sum()) for k, v in E.items()}
    hi = (w > 0.2) & (hfr > 0) & (E["loo"].abs() > 0.02)
    ratio = float((E["self"].abs()[hi] / E["loo"].abs()[hi]).median()) if hi.any() else float("nan")
    low5 = torch.as_tensor(per["wshare"], device=dev) < 0.05
    sq = (E["self"] ** 2 * hfr)
    from scipy.stats import spearmanr
    return {"vi": int(vi), "D": D, "K": K, "ref": ref, "f_ref": f_ref, "per": per, "corr_weighted": cor,
            "median_selfoverloo_w>0.2": ratio, "frac_Eself2_in_w<0.05": float(sq[low5].sum() / sq.sum()),
            "spearman_frame_absEself_vs_dphase": float(spearmanr(per["self"], dph).correlation),
            "spearman_frame_absEgt_vs_dphase": float(spearmanr(per["gt"], dph).correlation),
            "frac_absE_in_lowweight_frames": lowfrac, "absE_voteweighted": vw, "absE_unweighted": uw,
            "_maps": {"fr": fr, "Vs": e["x"][:, 1], "Vg": e["x"][:, 2], **{f"E{k}": v for k, v in E.items()}, "T": Tn,
                      "w": w, "heart": e["heart"]},
            "_save": {"frame": fr, "y_self": e["x"][:, 1], "y_gt": e["x"][:, 2], "y_loo": y_loo, "w_loo": w_loo,
                      "T_mm": e["t"], "c_R": e["c0"], "dR_mm": e["d0"] * MM, "fov": fov, "m": m,
                      "gt": e["gt"], "heart": e["heart"], "z_frame": e["zf"], "z_scale": e["zs"],
                      "pos_phase": torch.as_tensor(pos), "breath_disp_mm": torch.as_tensor(disp)}}


def save_subject(r, path):
    """Everything needed to re-plot / re-analyse without R or the oracle: per-frame (n=D*K, plane-major) maps in fp16
    at full 256^2; T_mm / dR_mm (n,3,S,S) / (n,S,S,3); gt + heart volumes; per-frame stats in 'meta'.
    E_self = frame - y_self, E_gt = frame - y_gt, E_loo = frame - y_loo where w_loo > 0, vote weight = softmax of c_R
    over a plane's K frames (latent.iter_corrector.vote_weights)."""
    s = {k: (v.half().cpu() if torch.is_tensor(v) and v.is_floating_point() and v.dim() >= 3 else
             v.cpu() if torch.is_tensor(v) else v) for k, v in r["_save"].items()}
    s["meta"] = {k: v for k, v in r.items() if not k.startswith("_")}
    torch.save(s, path)


def example_fig(r, path):
    mp, K, ref = r["_maps"], r["K"], r["ref"]
    dph, ws = np.asarray(r["per"]["dphase"]), np.asarray(r["per"]["wshare"])
    planes = [ref, max(0, ref - 2), min(r["D"] - 1, ref + 2)]
    rows = []
    for d in planes:
        idx = np.arange(d * K, (d + 1) * K)
        top = idx[np.argmax(ws[idx])]
        picks = [top] + [idx[np.argmin(np.abs(dph[idx] - q))] for q in (1.5, 3.5, 6.0)]
        rows += [(d, i) for i in picks]
    cols = [("frame", "fr", "gray", (0, 1.2)), ("V at landing", "Vs", "gray", (0, 1.2)),
            ("GT at landing", "Vg", "gray", (0, 1.2)), ("E_self", "Eself", "RdBu_r", (-.5, .5)),
            ("E_loo", "Eloo", "RdBu_r", (-.5, .5)), ("E_gt", "Egt", "RdBu_r", (-.5, .5)),
            ("|T| mm", "T", "magma", (0, 6)), ("vote w", "w", "viridis", (0, None))]
    S = mp["fr"].shape[-1]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(2 * len(cols), 2 * len(rows)))
    for i, (d, f) in enumerate(rows):
        hp = mp["heart"][d]
        ys, xs = torch.nonzero(hp, as_tuple=True)
        cy, cx = (int(ys.float().mean()), int(xs.float().mean())) if len(ys) else (S // 2, S // 2)
        y0, x0 = min(max(cy - 48, 0), S - 96), min(max(cx - 48, 0), S - 96)
        for j, (t, key, cm, (lo, hi)) in enumerate(cols):
            im = mp[key][f, y0:y0 + 96, x0:x0 + 96].float().cpu().numpy()
            a = ax[i, j]
            a.imshow(im, cmap=cm, vmin=lo, vmax=hi if hi is not None else max(im.max(), 1e-6))
            a.contour(hp[y0:y0 + 96, x0:x0 + 96].cpu().numpy(), [0.5], colors="y", linewidths=0.4)
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(t, fontsize=10)
            if j == 0:
                a.set_ylabel(f"plane {d}{' (ref)' if d == ref else ''}\nΔφ={dph[f] * 30:.0f}° w={ws[f]:.3f}", fontsize=8)
    fig.suptitle(f"val subject {r['vi']}: own error vs GT error (rows per plane: top-weight frame, then Δφ≈45°/105°/180°)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def category_fig(r, path):
    """Per plane (mid-base + base): R's most-trusted frame, the most breathing-shifted frame, the farthest-phase still
    frame. Columns: frame, V, GT (both at the frame's landing), own error, GT error, V - GT (= GT error - own error)."""
    mp, K, D, ref = r["_maps"], r["K"], r["D"], r["ref"]
    dph, ws, br = (np.asarray(r["per"][k]) for k in ("dphase", "wshare", "breath_mm"))
    d = min(ref + 1, D - 1)
    idx = np.arange(d * K, (d + 1) * K)
    still = idx[br[idx] < 1] if (br[idx] < 1).any() else idx
    rows = [(d, idx[np.argmax(ws[idx])], "Frame R trusts most"), (d, still[np.argmax(dph[still])], "Wrong-phase frame\n(R ignores it)")]
    cols = [("Input frame", mp["fr"], "gray", (0, 1.2)), ("Own error\n(frame vs own volume)", mp["Eself"], "RdBu_r", (-.4, .4)),
            ("True error\n(frame vs ground truth)", mp["Egt"], "RdBu_r", (-.4, .4))]
    S = mp["fr"].shape[-1]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(3.4 * len(cols), 3.6 * len(rows)))
    for i, (d, f, what) in enumerate(rows):
        hp = mp["heart"][d]
        ys, xs = torch.nonzero(hp, as_tuple=True)
        cy, cx = (int(ys.float().mean()), int(xs.float().mean())) if len(ys) else (S // 2, S // 2)
        y0, x0 = min(max(cy - 56, 0), S - 112), min(max(cx - 56, 0), S - 112)
        h = hp[y0:y0 + 112, x0:x0 + 112].float()
        for j, (t, M, cm, (lo, hi)) in enumerate(cols):
            im = M[f, y0:y0 + 112, x0:x0 + 112].float()
            a = ax[i, j]
            a.imshow(im.cpu().numpy(), cmap=cm, vmin=lo, vmax=hi)
            a.set_xticks([]); a.set_yticks([])
            if j >= 1:
                a.set_xlabel(f"avg error {float((im.abs() * h).sum() / h.sum().clamp(min=1)):.3f}", fontsize=11)
            if i == 0:
                a.set_title(t, fontsize=12)
            if j == 0:
                a.set_ylabel(what, fontsize=12)
    fig.suptitle("Own error is right on frames R ignores, but misses errors on frames R trusts", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.5)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def stats_fig(rs, path):
    P = {k: np.concatenate([r["per"][k] for r in rs]) for k in ("dphase", "wshare", "self", "loo", "gt", "T", "breath_mm")}
    keys = [("self", "|E_self| (heart mean)"), ("loo", "|E_loo|"), ("gt", "|E_gt|"), ("T", "|T| mm (GT-optimal fix)")]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for a, (k, t) in zip(ax, keys):
        sc = a.scatter(P["dphase"] * 30, P[k], c=np.log10(P["wshare"] + 1e-6), s=3, cmap="viridis", vmin=-4, vmax=0)
        a.set_xlabel("phase distance to target (deg)"); a.set_title(t)
    fig.colorbar(sc, ax=ax, label="log10 heart-mean vote weight")
    fig.suptitle(f"per frame, {len(rs)} val episodes")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    global RESP
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="temp/owned1/iter3/errmaps")
    ap.add_argument("--examples-only", action="store_true")
    ap.add_argument("--save", action="store_true", help="store each subject's maps to <out>/subj_<vi>.pt (resumable)")
    ap.add_argument("--first", type=int, default=0, help="index into the stratified val list for the example subject")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    trunk, head, cfg = load_base(BASE_R, dev)
    head.eval()
    RESP = dict(cfg["data"]["augmentation"]["respiratory"])
    MM = torch.tensor(IC.MM_PER_NORM, device=dev)
    vds = L.make_ds(cfg, "val")
    vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
    rs = []
    if a.examples_only:
        a.out = os.path.join(a.out, "examples_tmp")
        os.makedirs(a.out, exist_ok=True)
    for vi in stratified_indices(vds, 6)[a.first:a.first + a.n]:
        sp = os.path.join(a.out, f"subj_{vi}.pt")
        if a.save and os.path.exists(sp):                                             # resume
            rs.append(torch.load(sp, map_location="cpu", weights_only=False)["meta"])
            continue
        r = one(trunk, head, vsub[vi], vi, dev, MM)
        if r is None:
            continue
        if a.examples_only:
            category_fig(r, "figs/142_error_examples.png")
            return
        if a.save:
            save_subject(r, sp + ".tmp")
            os.replace(sp + ".tmp", sp)
        r.pop("_maps"); r.pop("_save")
        rs.append(r)
        print(vi, json.dumps({k: v for k, v in r.items() if k not in ("per",)}), flush=True)
        json.dump(rs, open(os.path.join(a.out, "stats.json"), "w"))
        torch.cuda.empty_cache()
    if not a.save:
        stats_fig(rs, "figs/142_error_stats.png")


if __name__ == "__main__":
    main()
