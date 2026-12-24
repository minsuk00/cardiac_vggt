#!/usr/bin/env python
"""Goal Step 3 eval of one model: an "every frame votes" arm (latent/train_splat.py ckpt) or the latent-fusion
DECODE control (train_trunk_seq ckpt, Latent64 head) -- the kind is read from the ckpt's args.json.

test : af60 + hrv60 bundles (scratch/interp/eval60, test split). Every one of the 60 reference-plane frames is a
       target (the cine uses EVERY frame). N=12: every non-reference plane shows a FIXED 12-frame consecutive
       window (random start, seed = the bundle's manifest seed, as latent/eval_af60_seq.py); the reference plane
       its 12-frame window around t, only t anchored. N=60: every plane all 60 frames, t anchored.
       Arms m12, m60 (the model), frame (each plane's window first frame, reference plane = t: no fusion).
       Per volume: heart PSNR (oracle_probe.psnr), low-/high-frequency PSNR (Gaussian sigma 2 px in-plane),
       sharpness ratio vs GT, hole fraction in the heart (vote: plain coverage < 0.5), s/volume.
       Every volume x mask_heart_pad10 -> <out>/ef_in in ef_dice's layout (+ the GT of all 60 targets).
val  : every curated-v2 val subject (90), its training-val episode (seed 777 + dataset index) at N=12 and
       N=60 consecutive; same metrics. Subsets: all 90, the old fixed 30 (dataset index < 30), stratified 30.
finalize : psnr_summary.json (per rhythm, per source, per N; val subsets) + ef_in/ef_manifest.json (with gt).

    python -m latent.eval_vote test --ckpt <best.pt> --out <dir>
    python -m latent.eval_vote val  --ckpt <best.pt> --out <dir>
    python -m latent.eval_vote finalize --out <dir>
    bash evaluation/src/engine/run_seg.sh <dir>/ef_in <dir>/ef_seg
    python -m latent.ef_score_gt score --inp <dir>/ef_in --seg <dir>/ef_seg --out <dir>/ef_af60 --figs <dir>/ef_af60 --cohort-suffix af60
"""
import argparse
import gc
import glob
import json
import os
import tempfile
import time
import uuid

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import latent.phase_label as PL
import latent.train_splat as TSP
from latent import train as L
import latent.train_trunk as TT
from latent.ef_eval_seq import ref_window
from latent.eval_af60_rand import P, rv
from latent.splat_v0 import run_vote
from latent.strat_val import stratified_indices

F60, NS = 60, (12, 60)


def load_model(ckpt, dev):
    args = json.load(open(os.path.join(os.path.dirname(ckpt), "args.json")))
    sd = torch.load(ckpt, map_location=dev, weights_only=False)["model"]
    if "conf" in args:                                                              # train_splat arm
        PL.use_table(args.get("phase_table"))                                       # phi table the arm trained on
        trunk, head, cfg = TSP.build(dev, args["conf"], args.get("rigid", False), args["window"], args.get("render", "splat"),
                                     not args.get("no_delta", False), args.get("img", 224), args.get("init", ""),
                                     args.get("splat_res", 0), args.get("phase", "off"))
        TT.load_trainable(trunk, head, sd)
        trunk.eval(); head.eval()

        def pred(*x):
            V, aux = run_vote(trunk, head, *x, aux=True)
            return V, aux["cov"]
        return pred, cfg, "vote", trunk, head
    trunk, head, cfg = TT.build(dev, head_ckpt="", window=args["window"])          # latent-fusion decode (C2)
    TT.load_trainable(trunk, head, sd)
    trunk.eval(); head.eval()
    return (lambda *x: (TT.run_model(trunk, head, *x)[0], None)), cfg, "decode", trunk, head


def metrics(v, g, mask, content, cov=None):
    v = np.clip(v, 0, None) * content
    bl = lambda x: gaussian_filter(x, (0, 2, 2))                                     # noqa: E731
    lv, lg = bl(v), bl(g)
    r = {"psnr": P.psnr(v, g, mask, content), "psnr_lf": P.psnr(lv, lg, mask, content),
         "psnr_hf": float(10 * np.log10(1.0 / max((((v - lv) - (g - lg)) ** 2)[mask].mean(), 1e-10))),
         "sharp": P.sharp(v, mask) / max(P.sharp(g, mask), 1e-9)}
    if cov is not None:
        r["hole"] = float((cov[mask] < 0.5).mean())
    return r


def timed(pred, *x):
    """Wall time incl. any recompile after a dynamo reset (labelled sec_wall); the inference cost is sec_warm."""
    torch.cuda.synchronize(); t0 = time.perf_counter()
    V, cov = pred(*x)
    torch.cuda.synchronize()
    return V.float().cpu().numpy(), None if cov is None else cov.float().cpu().numpy(), time.perf_counter() - t0


def warm_time(pred, *x, reps=3):
    """s/volume without compilation: 1 warm-up + reps forwards with torch._dynamo.reset disabled (run_vote /
    run_model reset after every K > 16 forward to free dynamo's ~13 GB), min over reps; then one real reset."""
    real = torch._dynamo.reset
    torch._dynamo.reset = lambda: None
    try:
        ts = []
        for r in range(reps + 1):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pred(*x)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    finally:
        torch._dynamo.reset = real
    real(); torch.cuda.empty_cache()
    return min(ts[1:])


@torch.no_grad()
def test(a, pred, cfg, dev):
    sdirs = sorted(d for d in glob.glob(os.path.join(L.ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
                   if os.path.exists(f"{d}/manifest.json"))[a.shard::a.nshard]
    efd = os.path.join(a.out, "ef_in"); os.makedirs(efd, exist_ok=True)
    allsd = sorted(d for d in glob.glob(os.path.join(L.ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
                   if os.path.exists(f"{d}/manifest.json"))
    assert len(allsd) == 36, len(allsd)          # 20 probe subjects x af60/hrv60, minus 2 split-v3 exclusions
    for sd in sdirs:
        sidx = allsd.index(sd)
        ds, subj = sd.split("/")[-3], sd.split("/")[-1]
        op_ = os.path.join(a.out, "test", ds, f"{subj}.json")
        if os.path.exists(op_):
            continue
        man = json.load(open(f"{sd}/manifest.json"))
        F, D, dz_mm = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
        assert F == F60
        breath = rv.load_bundle(sd, F, "breath"); gt = rv.load_bundle(sd, F, "gt")
        aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
        content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        mask = heart & content
        roi = np.asarray(nib.load(f"{sd}/mask_heart_pad10.nii.gz").dataobj) > 0.5
        ref = int(man["scatter"]["ref_plane"])
        rng = np.random.default_rng(int(man["seed"]))
        win = {12: rng.integers(0, F - 12 + 1, size=D)[:, None] + np.arange(12)[None], 60: np.tile(np.arange(F), (D, 1))}
        rows, t0 = {}, time.time()
        with tempfile.TemporaryDirectory() as tmp:
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", ds), subj), breath, dev, dz_mm, man["scatter"])
            assert int(round(float(batch["slice_indices"][0, 0]))) == ref
            ar = torch.arange(D, device=dev)
            T = a.max_targets or F

            def save(arm, t, v, cov, sec, g):
                r = metrics(v, gt[t], mask, content, cov)
                r["sec_wall"] = sec
                for k, x in r.items():
                    rows.setdefault(arm, {}).setdefault(k, []).append(x)
                arr = (np.clip(v, 0, None) * content).astype(np.float32).transpose(2, 1, 0) * roi
                nib.save(nib.Nifti1Image(arr, g.affine), f"{efd}/{ds}__s{sidx:03d}__{arm}__t{t:02d}_0000.nii.gz")

            ph = batch["phases"][0]
            ph0 = ph.clone() if a.ref_clean else None
            n_chk = 0

            def clean_ref(t):
                """--ref-clean (docs/143): frame t of the reference plane -> its unbreathed slice gt[t][ref] (the
                target's clean volume at the reference plane). Returns the breathed original, to restore."""
                nonlocal n_chk
                orig = ph[t, ref].clone()
                ph[t, ref] = torch.as_tensor(gt[t][ref], device=dev).to(ph.dtype)
                assert torch.equal(ph[t, ref], torch.as_tensor(gt[t][ref], device=dev).to(ph.dtype))
                if n_chk < 2:                         # full check: only (frame t, plane ref) differs from the bundle
                    diff = (ph != ph0).flatten(2).any(-1).nonzero().tolist()
                    assert diff == [[t, ref]] or (diff == [] and torch.equal(orig, ph[t, ref])), diff
                    n_chk += 1
                return orig

            gts = {}
            for t in range(T):
                g = gts[t] = nib.load(f"{sd}/gt/gt_t{t:02d}.nii.gz")
                nib.save(nib.Nifti1Image(np.asarray(g.dataobj, dtype=np.float32) * roi, g.affine),
                         f"{efd}/{ds}__s{sidx:03d}__gt__t{t:02d}_0000.nii.gz")
                fr = win[12][:, 0].copy(); fr[ref] = t
                orig = clean_ref(t) if a.ref_clean else None
                save("frame", t, ph[torch.as_tensor(fr, device=dev), ar].float().cpu().numpy(), None, 0.0, g)
                if a.ref_clean:
                    ph[t, ref] = orig
            warm = {}
            real_reset = torch._dynamo.reset    # run_vote resets dynamo after every K > 16 forward (a training-val
            torch._dynamo.reset = lambda: None  # memory guard): each of the 60 N=60 targets then recompiled
            try:                                # (~15 s vs 3.4 s). Keep the compile for the subject; reset once
                for n, t in [(n, t) for n in NS for t in range(T)]:     # at its end.
                    cand = win[n].copy()
                    cand[ref], ts = ref_window(t, n, F)
                    assert cand[ref, ts] == t
                    orig = clean_ref(t) if a.ref_clean else None
                    images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
                    if a.ref_clean:
                        ph[t, ref] = orig
                    is_ref = torch.zeros(D * n, dtype=torch.bool, device=dev)
                    is_ref[ref * n + ts] = True
                    if t == 0:
                        warm[f"m{n}"] = warm_time(pred, images, z_idx, is_ref, z_plane, frames)
                    save(f"m{n}", t, *timed(pred, images, z_idx, is_ref, z_plane, frames), gts[t])
            finally:
                torch._dynamo.reset = real_reset
            real_reset(); gc.collect(); torch.cuda.empty_cache()
            if a.ref_clean:
                assert torch.equal(ph, ph0), "ref-clean swap not restored"
                del ph0
        res = {"ref_clean": a.ref_clean,"cohort": ds, "subject": subj, "source": man.get("source", ds), "sidx": sidx, "targets": list(range(T)),
               "D": D, "sec_warm": warm, "per_target": rows,
               "mean": {arm: {k: float(np.mean(x)) for k, x in r.items()} for arm, r in rows.items()}}
        os.makedirs(os.path.dirname(op_), exist_ok=True)
        json.dump(res, open(op_, "w"), indent=1)
        print(ds, subj, " ".join(f"{arm}={m['psnr']:.2f}" for arm, m in res["mean"].items()), f"{time.time() - t0:.0f}s", flush=True)


@torch.no_grad()
def val(a, pred, cfg, dev):
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    ds = L.make_ds(cfg, "val")
    sub = L.Subjects(ds, len(ds.subjects), seeded=True)
    os.makedirs(os.path.join(a.out, "val"), exist_ok=True)
    for vi in range(len(ds.subjects))[a.shard::a.nshard]:
        p = os.path.join(a.out, "val", f"{vi:03d}.json")
        if os.path.exists(p):
            continue
        b = sub[vi]
        rec = {"vi": vi, "id": os.path.basename(os.path.dirname(ds.subjects[vi]))}
        for n in NS:
            ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, F60, n, "seq", ref_clean=a.ref_clean)
            if ep["heart"] is None or not ep["heart"].any():
                break
            images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
            v, cov, sec = timed(pred, images, z_idx, is_ref, z_plane, frames)
            m = ep["heart"].cpu().numpy()
            g = ep["gt"].cpu().numpy()
            r = metrics(v, g, m, np.ones_like(m), cov)
            r.update(sec_wall=sec, D=int(ep["gt"].shape[0]))
            rec[f"m{n}"] = r
        if f"m{NS[-1]}" in rec:
            json.dump(rec, open(p, "w"), indent=1)
            print("val", vi, " ".join(f"m{n}={rec[f'm{n}']['psnr']:.2f}" for n in NS), flush=True)


def finalize(a):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "test", "*", "*.json")))]
    assert len(recs) == 36, f"{len(recs)} test bundle jsons"
    efd = os.path.join(a.out, "ef_in")
    manifest = [{"cohort": r["cohort"], "subject": r["subject"], "sidx": r["sidx"], "T": len(r["targets"]),
                 "targets": r["targets"], "arms": ["gt"] + sorted(r["mean"]), "gt_cached": False} for r in recs]
    meta = {"method": "eval_vote", "dump_id": uuid.uuid4().hex, "roi": "mask_heart_pad10"}
    json.dump({"meta": meta, "subjects": manifest}, open(f"{efd}/ef_manifest.json", "w"), indent=1)
    out = {"test": {}, "val": {}}
    for rh in ("af60", "hrv60"):
        rs = [r for r in recs if r["cohort"].endswith(rh)]
        avg = lambda rr: {arm: {k: float(np.mean([r["mean"][arm][k] for r in rr])) for k in rr[0]["mean"][arm]}  # noqa: E731
                          for arm in rr[0]["mean"]}
        out["test"][rh] = {"all": avg(rs), "n_bundles": len(rs),
                           "per_source": {s: avg([r for r in rs if r["source"] == s]) for s in sorted({r["source"] for r in rs})}}
    vr = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "val", "*.json")))]
    if vr:
        from inference.load_run import read_run_config
        cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
        strat = set(stratified_indices(L.make_ds(cfg, "val"), 6))
        for name, keep in (("all", lambda r: True), ("old30", lambda r: r["vi"] < 30), ("strat30", lambda r: r["vi"] in strat)):
            rr = [r for r in vr if keep(r)]
            out["val"][name] = {f"m{n}": {k: float(np.mean([r[f"m{n}"][k] for r in rr])) for k in rr[0][f"m{n}"]} for n in NS}
            out["val"][name]["n"] = len(rr)
    json.dump(out, open(os.path.join(a.out, "psnr_summary.json"), "w"), indent=1)
    print(json.dumps({k: (v if k == "val" else {rh: v[rh]["all"] for rh in v}) for k, v in out.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "val", "finalize"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--max-targets", type=int, default=0, help="SMOKE only: first n targets (0 = all 60)")
    ap.add_argument("--ref-clean", action="store_true",
                    help="docs/143: the anchored reference frame unbreathed (test: gt[t][ref]; val: train_splat's)")
    a = ap.parse_args()
    if a.cmd == "finalize":
        return finalize(a)
    dev = torch.device("cuda:0")
    pred, cfg, kind, _, _ = load_model(a.ckpt, dev)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"ckpt": a.ckpt, "kind": kind, **({"ref_clean": True} if a.ref_clean else {})},
              open(os.path.join(a.out, f"model_{a.cmd}.json"), "w"))
    (test if a.cmd == "test" else val)(a, pred, cfg, dev)


if __name__ == "__main__":
    main()
