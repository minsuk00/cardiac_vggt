#!/usr/bin/env python
"""Goal Step 0 (docs/137): can the frozen latent-fusion trunk's post-read frame tokens RANK frames?

Frozen trunk224seq_s10000 (+ its Latent64 decode head, for a matched decode baseline). Every plane shows
ALL 60 frames of its stream (consecutive, N=60); the reference plane's frame t carries the anchor token.
After each DPT depth (4/11/17/23), per frame: score = mean over patch tokens of cos(post-read frame token,
the plane's latent token at that position) -- 'all' 16x16 tokens and 'ctr' the central 8x8 -- and the
pooled elementwise product of the two normalised maps (+ pooled frame token at 23) as linear-probe
features. Label = oracle "right phase & at rest": |dphi| <= 0.5 phase and |dz| <= 2 mm (oracle_probe.py
convention, docs/134). Reference plane excluded.

  forward  : val = source-stratified 30 val subjects x 4 targets (simulated 60-frame HRV + breathing
             streams, latent.train), test = the 40 af60/hrv60 bundles x 4 targets (t = 0, 15, 30, 45).
  analyze  : AUC (pooled, and mean within (target, plane)); probe = logistic regression fit on val;
             tau (per-plane z-scored score / tau) picked on val by heart PSNR of the Delta=0 weighted
             splat; test: weighted splat of all frames' real pixels with Delta=0 ('id') and the TRUE
             breathing shift ('true'), vs the matched decode, oracle score and equal weights.

    python latent/scripts/gate_rank.py --out temp/owned1/gate0/<name>              # forward (GPU)
    python latent/scripts/gate_rank.py --out temp/owned1/gate0/<name> --analyze    # AUC + splats
"""
import argparse
import glob
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
import latent.train_trunk_seq  # noqa: E402,F401  (224 seq trunk patches)
from latent import train as L  # noqa: E402
import latent.train_trunk as TT  # noqa: E402
from latent.strat_val import stratified_indices  # noqa: E402
import oracle_probe as op  # noqa: E402
from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS  # noqa: E402
from vggt.utils.splat import splat_to_volume  # noqa: E402

rv = op.rv
TRUNK = "temp/owned1/e2/trunk224seq_s10000/best.pt"
T12, PHI_TOL, DZ_TOL = 12, 0.5, 2.0
DECODE_REF = 29.12          # latent-fusion decode on af60/hrv60 (docs/137)
TAUS = [0.1, 0.25, 0.5, 1.0, 2.0, 1e9]


def labels(pos_or_dphi, dzabs):
    return (pos_or_dphi <= PHI_TOL) & (dzabs <= DZ_TOL)


def val_stream(sample, resp_cfg, rng, dev, F, n_targets):
    """latent.train.oracle_episode's stream (HRV positions, breathing, rendered bundle), keeping the true
    positions/breathing; n_targets reference frames f_ref, each with its unbreathed GT and dphi."""
    phases = torch.as_tensor(np.asarray(sample["phases"]), dtype=torch.float32, device=dev)
    D = phases.shape[1]
    dz = float(np.asarray(sample["dz_mm"]).reshape(-1)[0])
    ref = int(round(float(np.asarray(sample["slice_indices"][0]).reshape(-1)[0])))
    pos = L.hrv_positions(D, F, rng)
    disp = L.fd.sample_breathing(D, F, resp_cfg, rng)
    bundle = L.render_frac(phases, pos, disp, dz)                                    # (F, D, H, W)
    tg = []
    for f_ref in sorted(rng.choice(F, n_targets, replace=False).tolist()):
        target = float(pos[ref, f_ref])
        lo, w = int(np.floor(target)), target - np.floor(target)
        gt = (1 - w) * phases[lo % T12] + w * phases[(lo + 1) % T12]
        d = np.abs(pos - target) % T12
        tg.append((f_ref, gt, np.minimum(d, T12 - d)))
    return dict(bundle=bundle, disp=disp, dz_mm=dz, ref=ref, D=D, targets=tg)


class Capture:
    """Wraps trunk._block: after each DPT depth, per-frame scores + probe features from the post-read
    frame tokens and the plane latent."""

    def __init__(self, trunk, K):
        self.trunk, self.K, self.orig = trunk, K, trunk._block
        gs = trunk.gs
        c = torch.zeros(gs, gs, dtype=torch.bool)
        c[gs // 4: 3 * gs // 4, gs // 4: 3 * gs // 4] = True
        self.ctr = c.flatten()
        trunk._block = self.block
        self.reset()

    def reset(self):
        self.out = {}

    def block(self, tokens, lat, acc, i, ctx):
        tokens, lat, acc = self.orig(tokens, lat, acc, i, ctx)
        if i in DPT_INTERMEDIATE_LAYERS:
            ps, K = self.trunk.agg.patch_start_idx, self.K
            ln = Fn.normalize(lat.float(), dim=-1)                                     # (D, P, C)
            ca, cc, pp, tp = [], [], [], []
            for s in range(0, tokens.shape[0], 128):
                tn = Fn.normalize(tokens[s:s + 128, ps:].float(), dim=-1)            # (m, P, C)
                prod = tn * ln[torch.arange(s, s + tn.shape[0], device=tn.device) // K]
                cos = prod.sum(-1)                                                   # (m, P)
                ca.append(cos.mean(1)); cc.append(cos[:, self.ctr.to(cos.device)].mean(1))
                pp.append(prod.mean(1).half())
                if i == DPT_INTERMEDIATE_LAYERS[-1]:
                    tp.append(tn.mean(1).half())
            self.out[f"cos_all_L{i}"] = torch.cat(ca).cpu()
            self.out[f"cos_ctr_L{i}"] = torch.cat(cc).cpu()
            self.out[f"prod_L{i}"] = torch.cat(pp).cpu()
            if tp:
                self.out["tok_L23"] = torch.cat(tp).cpu()
        return tokens, lat, acc


def run(trunk, head, cap, batch, F, D, ref, t, dev):
    allf = np.tile(np.arange(F), (D, 1))
    images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, allf, dev)
    is_ref = torch.zeros(D * F, dtype=torch.bool, device=dev)
    is_ref[ref * F + t] = True
    cap.reset()
    V = TT.run_model(trunk, head, images, z_idx, is_ref, z_plane, frames)[0]
    o = {k: v.view(D, F, *v.shape[1:]) for k, v in cap.out.items()}
    return V, o


def forward(a):
    dev = torch.device("cuda:0")
    trunk, head, cfg = TT.build(dev, head_ckpt="", window=3)
    TT.load_trainable(trunk, head, torch.load(os.path.join(ROOT, TRUNK), map_location=dev)["model"])
    trunk.eval(); head.eval()
    F = 60
    cap = Capture(trunk, F)
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    fd_ = os.path.join(a.out, "feats"); os.makedirs(fd_, exist_ok=True)
    # ---- val: stratified 30 x 4 targets
    ds = L.make_ds(cfg, "val")
    for vi in stratified_indices(ds, 6):
        p = os.path.join(fd_, f"val_{vi:03d}.pt")
        if os.path.exists(p):
            continue
        t0 = time.time()
        b = L.Subjects(ds, len(ds.subjects), seeded=True)[vi]
        if b.get("heart_roi_canonical") is None:
            continue
        st = val_stream(b, resp_cfg, np.random.default_rng(777 + vi), dev, F, a.n_targets)
        heart = torch.as_tensor(np.asarray(b["heart_roi_canonical"]), device=dev).bool()
        batch = L.collate(b, dev)
        batch["phases"] = st["bundle"][None]
        rec = []
        with torch.no_grad():
            for f_ref, gt, dphi in st["targets"]:
                V, o = run(trunk, head, cap, batch, F, st["D"], st["ref"], f_ref, dev)
                rec.append(dict(t=f_ref, dphi=dphi, decode=L.heart_psnr(V, gt, heart), **o))
        torch.save(dict(kind="val", vi=vi, ref=st["ref"], D=st["D"], dz=np.abs(st["disp"][..., 0]), targets=rec), p)
        print(f"val {vi} D={st['D']} decode={np.mean([r['decode'] for r in rec]):.2f} {time.time() - t0:.0f}s", flush=True)
    # ---- test: af60/hrv60 x targets 0,15,30,45
    sdirs = sorted(d for d in glob.glob(os.path.join(ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
                   if os.path.exists(f"{d}/manifest.json"))
    assert len(sdirs) == 36, len(sdirs)          # as latent/eval_vote.py
    for si, sd in enumerate(sdirs):
        p = os.path.join(fd_, f"test_{si:03d}.pt")
        if os.path.exists(p):
            continue
        t0 = time.time()
        man = json.load(open(f"{sd}/manifest.json"))
        Fm, D, dz_mm = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
        assert Fm == F
        breath = rv.load_bundle(sd, F, "breath"); gt = rv.load_bundle(sd, F, "gt")
        targets = list(range(0, F, 60 // a.n_targets))
        orc = op.oracle_tables(man, targets)
        ref = int(man["scatter"]["ref_plane"])
        content, mask = masks(sd, D, dz_mm)
        rec = []
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            ds_name, subj = sd.split("/")[-3], sd.split("/")[-1]
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", ds_name), subj), breath, dev, dz_mm, man["scatter"])
            assert int(round(float(batch["slice_indices"][0, 0]))) == ref
            for ii, t in enumerate(targets):
                V, o = run(trunk, head, cap, batch, F, D, ref, t, dev)
                rec.append(dict(t=t, dphi=orc["dphi"][ii], s_oracle=orc["s"][ii],
                                decode=op.psnr(V.cpu().numpy(), gt[t], mask, content), **o))
        torch.save(dict(kind="test", sd=sd, ref=ref, D=D, dz=orc["dz"], disp=orc["disp"], targets=rec), p)
        print(f"test {si} {sd.split('/')[-3]}/{sd.split('/')[-1]} decode={np.mean([r['decode'] for r in rec]):.2f} "
              f"{time.time() - t0:.0f}s", flush=True)


def masks(sd, D, dz_mm):
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
    content = op.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    heart = op.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    return content, heart & content


# ------------------------------------------------------------------------------------------ analysis
def auc(s, y):
    """Mann-Whitney AUC (ties averaged); nan if one class is empty."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / cnt)[inv]
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def items(recs):
    """Flatten -> list of (rec, target) with per-(D,F) label arrays and a non-reference-plane mask."""
    out = []
    for R in recs:
        for T in R["targets"]:
            y = labels(T["dphi"], R["dz"])
            keep = np.ones_like(y); keep[R["ref"]] = False
            out.append((R, T, y, keep))
    return out


def probe_X(T):
    keys = [f"prod_L{i}" for i in DPT_INTERMEDIATE_LAYERS] + ["tok_L23"]
    return torch.cat([T[k].float() for k in keys], -1)                               # (D, F, d)


def fit_probe(its, wd, dev):
    X = torch.cat([probe_X(T)[torch.from_numpy(k)] for _, T, _, k in its]).to(dev)
    Y = torch.cat([torch.from_numpy(y[k]) for _, _, y, k in its]).float().to(dev)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True); b = torch.zeros((), device=dev, requires_grad=True)
    pw = (1 - Y.mean()) / Y.mean()
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = Fn.binary_cross_entropy_with_logits(X @ w + b, Y, pos_weight=pw) + wd * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w, b, mu, sd = w.detach(), b.detach(), mu, sd
    return lambda T: (((probe_X(T).to(dev) - mu) / sd) @ w + b).cpu().numpy()


def aucs(its, score):
    S, Y, per = [], [], []
    for R, T, y, keep in its:
        s = score(T)
        S.append(s[keep]); Y.append(y[keep])
        for z in range(R["D"]):
            if z != R["ref"]:
                per.append(auc(s[z], y[z]))
    return auc(np.concatenate(S), np.concatenate(Y)), float(np.nanmean(per))


def weights(s, ref, t, tau):
    z = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-8)
    w = np.exp((z - z.max(1, keepdims=True)) / tau)
    w[ref] = 0.0; w[ref, t] = 1.0
    return w


@torch.no_grad()
def splat(bundle, w, disp, dz_mm, D, dev):
    """bundle (F, D, H, W) tensor of real frames; w (D, F) weights; disp (D, F, 3) mm or None (Delta=0).
    One forward splat per plane, accumulated as oracle_probe.splat_true: sum V_z C_z / sum C_z."""
    F, H, W = bundle.shape[0], 256, 256
    xs = torch.linspace(-1, 1, W, device=dev)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    zlim = (D - 1) / 2.0 * dz_mm / rv.Z_HALF_MM
    acc = torch.zeros(1, D, H, W, device=dev); cov = torch.zeros_like(acc)
    for z in range(D):
        zn = (z - (D - 1) / 2.0) * dz_mm / rv.Z_HALF_MM
        fz = np.nonzero(w[z] > 1e-6)[0]
        d = torch.zeros(len(fz), 3, device=dev) if disp is None else torch.as_tensor(disp[z, fz], device=dev).float()
        zp = (zn + d[:, 0] / rv.MM_PER_NORM[2]).clamp(-zlim, zlim)
        pos = torch.stack([xx[None] + (d[:, 2] / rv.MM_PER_NORM[0])[:, None, None],
                           yy[None] + (d[:, 1] / rv.MM_PER_NORM[1])[:, None, None],
                           zp[:, None, None].expand(-1, H, W)], -1).reshape(1, -1, 3)
        inten = bundle[torch.as_tensor(fz, device=dev), z].float().reshape(1, -1)
        wt = torch.as_tensor(w[z, fz], device=dev).float().repeat_interleave(H * W)[None] * (inten > 1e-3).float()
        V, C = splat_to_volume(pos, inten, (D, H, W), rv.Z_HALF_MM / dz_mm, weight=wt)
        acc += V * (C + 1e-6); cov += C
    return (acc / (cov + 1e-6))[0]


def analyze(a):
    dev = torch.device("cuda:0")
    fd_ = os.path.join(a.out, "feats")
    val = [torch.load(p, weights_only=False) for p in sorted(glob.glob(f"{fd_}/val_*.pt"))]
    test = [torch.load(p, weights_only=False) for p in sorted(glob.glob(f"{fd_}/test_*.pt"))]
    vi, ti = items(val), items(test)
    print(f"val {len(val)} subjects / {len(vi)} targets, test {len(test)} bundles / {len(ti)} targets; "
          f"positive rate val {np.mean([y[k].mean() for _, _, y, k in vi]):.3f} test {np.mean([y[k].mean() for _, _, y, k in ti]):.3f}")
    res = {"auc": {}, "val_psnr": {}, "test_psnr": {}}
    scores = {k: (lambda T, k=k: T[k].numpy().astype(float)) for k in vi[0][1] if k.startswith("cos_")}
    # probe: weight decay chosen on a held-out fifth of val subjects (by within-plane AUC), refit on all val
    subj = sorted({R["vi"] for R, *_ in vi})
    hold = set(subj[::5])
    tr = [x for x in vi if x[0]["vi"] not in hold]; ho = [x for x in vi if x[0]["vi"] in hold]
    best = max((aucs(ho, fit_probe(tr, wd, dev))[1], wd) for wd in (1e-4, 1e-3, 1e-2, 1e-1))
    print(f"probe wd={best[1]} held-out within-plane AUC {best[0]:.3f}")
    probe_ho = fit_probe(tr, best[1], dev)                         # val AUC of the probe = held-out fifth only
    scores["probe"] = fit_probe(vi, best[1], dev)                  # test: refit on all val
    for k, f in scores.items():
        res["auc"][k] = {"val": aucs(vi, f) if k != "probe" else aucs(ho, probe_ho), "test": aucs(ti, f)}
        print(f"AUC {k:14s} val pooled/within {res['auc'][k]['val'][0]:.3f}/{res['auc'][k]['val'][1]:.3f}   "
              f"test {res['auc'][k]['test'][0]:.3f}/{res['auc'][k]['test'][1]:.3f}", flush=True)
    cos_best = max((k for k in scores if k.startswith("cos_")), key=lambda k: res["auc"][k]["val"][1])
    pick = {"probe": scores["probe"], cos_best: scores[cos_best]}
    # tau on val (Delta=0 splat)
    resp_cfg = None
    from inference.load_run import read_run_config
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    ds = L.make_ds(cfg, "val")
    taus = {}
    for name, f in pick.items():
        ps = {tau: [] for tau in TAUS}
        for R in val:
            b = L.Subjects(ds, len(ds.subjects), seeded=True)[R["vi"]]
            st = val_stream(b, resp_cfg, np.random.default_rng(777 + R["vi"]), dev, 60, len(R["targets"]))
            heart = torch.as_tensor(np.asarray(b["heart_roi_canonical"]), device=dev).bool()
            for T, (f_ref, gt, _) in zip(R["targets"], st["targets"]):
                assert T["t"] == f_ref
                s = f(T)
                for tau in TAUS:
                    V = splat(st["bundle"], weights(s, R["ref"], f_ref, tau), None, st["dz_mm"], R["D"], dev)
                    ps[tau].append(L.heart_psnr(V, gt, heart))
        res["val_psnr"][name] = {str(t): float(np.mean(v)) for t, v in ps.items()}
        taus[name] = max(TAUS, key=lambda t: np.mean(ps[t]))
        print(f"val splat id {name}: " + " ".join(f"tau{t:g}={np.mean(v):.2f}" for t, v in ps.items()) + f" -> tau {taus[name]:g}", flush=True)
    res["val_psnr"]["decode"] = float(np.mean([T["decode"] for R in val for T in R["targets"]]))
    # test
    rows = {}
    for R in test:
        sd = R["sd"]
        D, dz_mm = R["D"], float(json.load(open(f"{sd}/manifest.json"))["dz_mm"])
        breath = torch.as_tensor(rv.load_bundle(sd, 60, "breath"), device=dev)
        gt = rv.load_bundle(sd, 60, "gt")
        content, mask = masks(sd, D, dz_mm)
        for T in R["targets"]:
            t = T["t"]
            arms = {f"{n}_{pl}": (weights(f(T), R["ref"], t, taus[n]), d) for n, f in pick.items()
                    for pl, d in (("id", None), ("true", R["disp"]))}
            wo = np.exp(T["s_oracle"] - T["s_oracle"].max(1, keepdims=True)); wo[R["ref"]] = 0; wo[R["ref"], t] = 1
            weq = np.ones((D, 60)); weq[R["ref"]] = 0; weq[R["ref"], t] = 1
            arms.update(oracle_id=(wo, None), oracle_true=(wo, R["disp"]), equal_id=(weq, None))
            for k, (w, d) in arms.items():
                V = splat(breath, w, d, dz_mm, D, dev).cpu().numpy()
                rows.setdefault(k, []).append(op.psnr(V, gt[t], mask, content))
            rows.setdefault("decode", []).append(T["decode"])
    res["test_psnr"] = {k: float(np.mean(v)) for k, v in rows.items()}
    res["taus"] = {k: float(v) for k, v in taus.items()}
    res["cos_best"] = cos_best
    for k, v in res["test_psnr"].items():
        print(f"TEST {k:22s} {v:.2f} dB", flush=True)
    best_auc = max(res["auc"][k]["test"][1] for k in pick)
    best_vote = max(res["test_psnr"][f"{n}_id"] for n in pick)
    res["gate"] = dict(best_within_plane_auc=best_auc, best_vote_id=best_vote, decode_matched=res["test_psnr"]["decode"],
                       decode_ref=DECODE_REF, passed=bool(best_auc >= 0.7 and best_vote > DECODE_REF))
    print("GATE", json.dumps(res["gate"]), flush=True)
    json.dump(res, open(os.path.join(a.out, "gate.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-targets", type=int, default=4)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze(a) if a.analyze else forward(a)
