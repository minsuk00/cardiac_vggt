#!/usr/bin/env python
"""docs/142: the every-frame vote on REAL real-time free-breathing data (MIITT), vs the subject's own gated cine.

Inputs: latent/build_miitt_rt.py (<inp>/<s>/rt.npy (F=180, D, 256, 256) canonical RT, gated.npy (30, Dg, 256, 256)).
Geometry (dz, scanner coords, slot-0 reference plane = the dataset's z_mid) comes from run_vggt_rt.make_rt_scaffold:
the RT recording itself, preprocessed by MRIDataset (docs/79). The model sees z only (no cardiac / respiratory t).

Targets: TARGETS contiguous RT frames on the reference plane (frames 30..149). Per target t the reference plane gets
the N-frame consecutive window holding t (latent.ef_eval_seq.ref_window, only t marked); every other plane a FIXED
N-frame consecutive window (centre ~ rng(name seed), latent.eval_vote_full.nested), as in eval_vote_full. N = 60.
Arms: <arm name> (the model), 'frame' (no model: each plane's window-centre frame, reference plane = t), 'gated'
(the gated cine, 30 phases, same canonical preprocessing). All volumes x content x heart ROI (RT / gated heart_roi,
max over time, + 7 px in-plane) -> one segmenter input dir (ef_dice layout, cohort 'miitt'), scored with CineMA-acdc.

    python -m latent.eval_miitt_rt recon --ckpt <best.pt> --arm R336 --out temp/owned1/miitt_rt
    python -m latent.eval_miitt_rt refs --out temp/owned1/miitt_rt
    python -m latent.eval_miitt_rt manifest --out temp/owned1/miitt_rt
    SEG_CFG=cinema_acdc CINEMA_ROI_ROOTS=temp/owned1/miitt_rt/roi \
        bash evaluation/src/engine/run_seg.sh temp/owned1/miitt_rt/ef_in temp/owned1/miitt_rt/ef_seg_cinema_acdc
    python -m latent.eval_miitt_rt score --out temp/owned1/miitt_rt
"""
import argparse
import glob
import json
import os
import sys
import tempfile
import time
import uuid

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_dilation

import latent.train_trunk as TT
from latent.build_miitt_rt import GATED_MM, NIFTI, SUBJECTS, canon, rt
from latent.ef_eval_seq import ref_window
from latent.eval_vote import load_model, timed
from latent.eval_vote_full import N_SWEEP, nested

COHORT = "miitt"
N, T0, TARGETS = 60, 30, 120
DEF_INP = "temp/owned1/miitt_rt/inputs"


def roi_canon(s, kind, mm):
    """heart_roi (X,Y,Z[,T]) -> canonical (D, 256, 256) bool, max over time, dilated 7 px (~10 mm) in-plane."""
    a = np.asarray(nib.load(os.path.join(NIFTI, s, kind, "sax", "heart_roi.nii.gz")).dataobj, np.float32)
    a = a.max(3) if a.ndim == 4 else a
    m = np.stack([canon(a[:, :, z].T.copy(), mm) > 0.5 for z in range(a.shape[2])])
    return binary_dilation(m, np.ones((1, 15, 15), bool))


def fov_canon(shape_hw, mm, D):
    """Geometric content mask: where the acquired FOV lands on the canonical grid (not an intensity threshold)."""
    return np.repeat((canon(np.ones(shape_hw, np.float32), mm) > 0.5)[None], D, 0)


def save(efd, sidx, arm, t, v, dz):
    arr = np.ascontiguousarray(v.astype(np.float32).transpose(2, 1, 0))
    nib.save(nib.Nifti1Image(arr, np.diag([rt.rv.INPLANE_MM, rt.rv.INPLANE_MM, dz, 1.0])),
             f"{efd}/{COHORT}__s{sidx:03d}__{arm}__t{t:02d}_0000.nii.gz")


@torch.no_grad()
def recon(a):
    dev = torch.device("cuda:0")
    pred, cfg, kind, trunk, _ = load_model(a.ckpt, dev)
    assert kind == "vote", kind
    phase = json.load(open(os.path.join(os.path.dirname(a.ckpt), "args.json"))).get("phase", "off")
    if phase != "off":
        return recon_phase(a, pred, cfg, trunk, dev)
    efd = os.path.join(a.out, "ef_in"); os.makedirs(efd, exist_ok=True)
    for sidx, s in enumerate(SUBJECTS):
        op = os.path.join(a.out, "recon", a.arm, f"{s}.json")
        if os.path.exists(op) or (a.subject and s != a.subject):
            continue
        bundle = np.load(os.path.join(a.inp, s, "rt.npy")).astype(np.float32)        # (F, D, 256, 256)
        F, D = bundle.shape[:2]
        content = fov_canon((128, 128), rt.INPLANE_MM_RT, D)
        heart = roi_canon(s, "realtime", rt.INPLANE_MM_RT) & content
        seed = rt.rv.name_seed("miitt", f"MIITT_{s}")
        with tempfile.TemporaryDirectory() as tmp:
            rp = os.path.join(NIFTI, s, "realtime", "sax", "4d_recon.nii.gz")
            ds = rt.rv.make_dataset(cfg, rt.make_rt_scaffold(rp, f"MIITT_{s}", tmp), "val", tmp)
            batch = rt.rv.build_batch(ds, seed, bundle, dev)
        dz = float(batch["dz_mm"].reshape(-1)[0])
        ref = int(round(float(batch["slice_indices"][0, 0])))
        centre = np.random.default_rng(seed).integers(0, F, size=D)
        win = nested(centre, N, F)
        rows, t0 = [], time.time()
        real_reset = torch._dynamo.reset        # as eval_vote_full: no per-forward dynamo reset (recompiles),
        torch._dynamo.reset = lambda: None      # one reset per subject
        try:
            for t in range(T0, T0 + TARGETS):
                cand = win.copy()
                cand[ref], ts = ref_window(t, N, F)
                images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
                is_ref = torch.zeros(D * N, dtype=torch.bool, device=dev)
                is_ref[ref * N + ts] = True
                v, cov, sec = timed(pred, images, z_idx, is_ref, z_plane, frames)
                v = np.clip(v, 0, None) * content
                rows.append({"t": t, "sec_wall": sec, "hole": float((cov[heart] < 0.5).mean())})
                save(efd, sidx, a.arm, t - T0, v * heart, dz)
        finally:
            torch._dynamo.reset = real_reset
        real_reset(); torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump({"subject": s, "sidx": sidx, "arm": a.arm, "ckpt": a.ckpt, "D": D, "dz_mm": dz, "ref_plane": ref,
                   "centre": centre.tolist(), "N": N, "targets": list(range(T0, T0 + TARGETS)), "rows": rows,
                   "sec_wall_median": float(np.median([r["sec_wall"] for r in rows[1:]])),
                   "hole_mean": float(np.mean([r["hole"] for r in rows]))}, open(op, "w"), indent=1)
        print(f"{a.arm} {s} D={D} ref={ref} {time.time() - t0:.0f}s, s/vol {np.median([r['sec_wall'] for r in rows[1:]]):.2f}, "
              f"hole {np.mean([r['hole'] for r in rows]):.4f}", flush=True)


@torch.no_grad()
def recon_phase(a, pred, cfg, trunk, dev):
    """Arm P (docs/148): no frame marked; the deployable sweep phi = q / N_SWEEP. The 180 RT frames are cut into
    F // N non-overlapping N-frame windows (every plane the same frame range); each window is one sweep, saved as
    arm '<arm>_w<k>' with N_SWEEP targets. Window-to-window EF spread is P's only beat-like variation."""
    efd = os.path.join(a.out, "ef_in"); os.makedirs(efd, exist_ok=True)
    for sidx, s in enumerate(SUBJECTS):
        op = os.path.join(a.out, "recon", a.arm, f"{s}.json")
        if os.path.exists(op) or (a.subject and s != a.subject):
            continue
        bundle = np.load(os.path.join(a.inp, s, "rt.npy")).astype(np.float32)        # (F, D, 256, 256)
        F, D = bundle.shape[:2]
        content = fov_canon((128, 128), rt.INPLANE_MM_RT, D)
        heart = roi_canon(s, "realtime", rt.INPLANE_MM_RT) & content
        seed = rt.rv.name_seed("miitt", f"MIITT_{s}")
        with tempfile.TemporaryDirectory() as tmp:
            rp = os.path.join(NIFTI, s, "realtime", "sax", "4d_recon.nii.gz")
            ds = rt.rv.make_dataset(cfg, rt.make_rt_scaffold(rp, f"MIITT_{s}", tmp), "val", tmp)
            batch = rt.rv.build_batch(ds, seed, bundle, dev)
        dz = float(batch["dz_mm"].reshape(-1)[0])
        ref = int(round(float(batch["slice_indices"][0, 0])))
        centre = np.random.default_rng(seed).integers(0, F, size=D)                    # only for refs' 'frame' arm
        is_ref = torch.zeros(D * N, dtype=torch.bool, device=dev)
        rows, t0 = [], time.time()
        real_reset = torch._dynamo.reset
        torch._dynamo.reset = lambda: None
        try:
            for w in range(F // N):
                cand = np.repeat((w * N + np.arange(N))[None], D, 0)
                images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
                for q in range(N_SWEEP):
                    trunk.phi = torch.tensor(q / N_SWEEP, device=dev)
                    v, cov, sec = timed(pred, images, z_idx, is_ref, z_plane, frames)
                    v = np.clip(v, 0, None) * content
                    rows.append({"w": w, "q": q, "sec_wall": sec, "hole": float((cov[heart] < 0.5).mean())})
                    save(efd, sidx, f"{a.arm}_w{w}", q, v * heart, dz)
        finally:
            torch._dynamo.reset = real_reset
        real_reset(); torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump({"subject": s, "sidx": sidx, "arm": a.arm, "ckpt": a.ckpt, "D": D, "dz_mm": dz, "ref_plane": ref,
                   "centre": centre.tolist(), "N": N, "n_sweep": N_SWEEP, "windows": F // N, "rows": rows,
                   "sec_wall_median": float(np.median([r["sec_wall"] for r in rows[1:]])),
                   "hole_mean": float(np.mean([r["hole"] for r in rows]))}, open(op, "w"), indent=1)
        print(f"{a.arm} {s} D={D} {time.time() - t0:.0f}s, hole {np.mean([r['hole'] for r in rows]):.4f}", flush=True)


def refs(a):
    """No-model 'frame' arm (same windows / reference plane as recon) + the gated cine 'gated' arm."""
    efd = os.path.join(a.out, "ef_in"); os.makedirs(efd, exist_ok=True)
    for sidx, s in enumerate(SUBJECTS):
        rec = json.load(open(sorted(glob.glob(os.path.join(a.out, "recon", "*", f"{s}.json")))[0]))
        bundle = np.load(os.path.join(a.inp, s, "rt.npy")).astype(np.float32)
        F, D = bundle.shape[:2]
        content = fov_canon((128, 128), rt.INPLANE_MM_RT, D)
        heart = roi_canon(s, "realtime", rt.INPLANE_MM_RT) & content
        mid = nested(np.asarray(rec["centre"]), 1, F)[:, 0]
        for t in range(T0, T0 + TARGETS):
            fr = mid.copy(); fr[rec["ref_plane"]] = t
            save(efd, sidx, "frame", t - T0, bundle[fr, np.arange(D)] * content * heart, rec["dz_mm"])
        g = np.load(os.path.join(a.inp, s, "gated.npy")).astype(np.float32)               # (30, Dg, 256, 256)
        gp = os.path.join(NIFTI, s, "gated", "sax", "4d_recon.nii.gz")
        gc = fov_canon(nib.load(gp).shape[1::-1], GATED_MM, g.shape[1])
        gh = roi_canon(s, "gated", GATED_MM) & gc
        for t in range(g.shape[0]):
            save(efd, sidx, "gated", t, g[t] * gc * gh, rec["dz_mm"])
        print(f"refs {s}: frame x{TARGETS}, gated x{g.shape[0]}", flush=True)


def write_rois(a):
    """<out>/roi/miitt/out/<s>/mask_heart_pad10.nii.gz: where seg_cinema centres its in-plane crop. One box per
    subject covers the RT and the gated volumes (different D), so the ROI is the in-plane union of both hearts."""
    for s in SUBJECTS:
        r = roi_canon(s, "realtime", rt.INPLANE_MM_RT)
        m = np.repeat((r.any(0) | roi_canon(s, "gated", GATED_MM).any(0))[None], len(r), 0)
        dz = json.load(open(sorted(glob.glob(os.path.join(a.out, "recon", "*", f"{s}.json")))[0]))["dz_mm"]
        p = os.path.join(a.out, "roi", COHORT, "out", s, "mask_heart_pad10.nii.gz")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        nib.save(nib.Nifti1Image(np.ascontiguousarray(m.transpose(2, 1, 0).astype(np.uint8)),
                                 np.diag([rt.rv.INPLANE_MM, rt.rv.INPLANE_MM, dz, 1.0])), p)


def manifest(a):
    write_rois(a)
    arms, arm_T = [], {}
    for d in sorted(glob.glob(os.path.join(a.out, "recon", "*"))):
        r = json.load(open(sorted(glob.glob(os.path.join(d, "*.json")))[0]))
        if "windows" in r:                                         # arm P: one sweep arm per window
            for w in range(r["windows"]):
                arms.append(f"{r['arm']}_w{w}"); arm_T[f"{r['arm']}_w{w}"] = r["n_sweep"]
        else:
            arms.append(os.path.basename(d))
    subs = [{"cohort": COHORT, "subject": s, "sidx": i, "T": TARGETS, "arms": arms + ["frame"], "gated_T": 30,
             "arm_T": arm_T} for i, s in enumerate(SUBJECTS)]
    p = os.path.join(a.out, "ef_in", "ef_manifest.json")
    if os.path.exists(p) and json.load(open(p))["subjects"] == subs:
        print("manifest kept", p); return
    json.dump({"meta": {"method": "eval_miitt_rt", "dump_id": uuid.uuid4().hex}, "subjects": subs}, open(p, "w"), indent=1)
    print("manifest written", p, arms)


def beats(c, min_gap=12):
    """Per-beat EF from an LV curve sampled every 25 ms: ED = local max, the next ES = min until the next local max.
    Peaks at least min_gap frames (300 ms) apart. Returns [(ed_i, es_i, ef%), ...]."""
    from scipy.signal import find_peaks
    pk, _ = find_peaks(c, distance=min_gap, prominence=0.1 * (c.max() - c.min()))
    out = []
    for i, j in zip(pk, list(pk[1:]) + [len(c)]):
        es = i + int(np.argmin(c[i:j]))
        if es > i:
            out.append((int(i), int(es), float((c[i] - c[es]) / c[i] * 100)))
    return out


def score(a):
    sys.path[:0] = [os.path.join(TT.L.ROOT, "evaluation", "src", "score")]
    import ef_dice as E
    seg = os.path.join(a.out, "ef_seg_cinema_acdc")        # Task114 results from before 2026-12-23: ef_seg/, rows.json
    man = json.load(open(os.path.join(a.out, "ef_in", "ef_manifest.json")))
    assert open(f"{seg}/ef_dump_id").read().strip() == man["meta"]["dump_id"]
    rows = []
    for m in man["subjects"]:
        g, gv = E.curve(seg, COHORT, m["sidx"], "gated", m["gated_T"])
        edv, esv = E.vols_of(g, gv)
        r = {"subject": m["subject"], "gated": {"ef": E.ef_of(g), "edv": edv, "esv": esv, "lv_ml": (g * gv / 1000).tolist()}, "arms": {}}
        for arm in m["arms"]:
            sweep = arm in m.get("arm_T", {})
            c, v = E.curve(seg, COHORT, m["sidx"], arm, m["arm_T"][arm] if sweep else m["T"])
            if c is None:
                r["arms"][arm] = {"ef": None}; continue
            edv, esv = E.vols_of(c, v)
            bt = [] if sweep else beats(c)                         # a phi sweep is one cycle, not a time series
            rec = os.path.join(a.out, "recon", arm.rsplit("_w", 1)[0] if sweep else arm, f"{m['subject']}.json")
            rec = json.load(open(rec)) if os.path.exists(rec) else {}
            r["arms"][arm] = {"ef": E.ef_of(c), "edv": edv, "esv": esv, "lv_ml": (c * v / 1000).tolist(),
                              "beats": bt, "beat_ef_mean": float(np.mean([b[2] for b in bt])) if bt else None,
                              "beat_ef_sd": float(np.std([b[2] for b in bt])) if len(bt) > 1 else None,
                              "sec_wall": rec.get("sec_wall_median"), "hole": rec.get("hole_mean")}
        rows.append(r)
    json.dump(rows, open(os.path.join(a.out, "rows_cinema_acdc.json"), "w"), indent=1)
    for r in rows:
        gd = r["gated"]
        print(f"\n{r['subject']}: gated EF {gd['ef']:.1f}  EDV {gd['edv']:.0f}  ESV {gd['esv']:.0f} mL")
        print(f"{'arm':8}{'EF':>7}{'dEF':>7}{'EDV':>7}{'ESV':>7}{'beatEF':>8}{'sd':>6}{'nbeat':>6}{'hole':>8}{'s/vol':>7}")
        for arm, x in r["arms"].items():
            if x["ef"] is None:
                print(f"{arm:8}  seg vanished"); continue
            f = lambda k, fmt: format(x[k], fmt) if x.get(k) is not None else "-"     # noqa: E731
            print(f"{arm:8}{x['ef']:7.1f}{x['ef'] - gd['ef']:+7.1f}{x['edv']:7.0f}{f('esv', '7.0f'):>7}{f('beat_ef_mean', '8.1f'):>8}"
                  f"{f('beat_ef_sd', '6.1f'):>6}{len(x['beats']):6d}{f('hole', '8.4f'):>8}{f('sec_wall', '7.2f'):>7}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["recon", "refs", "manifest", "score"])
    ap.add_argument("--ckpt", default=""); ap.add_argument("--arm", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--inp", default=DEF_INP)
    ap.add_argument("--targets", type=int, default=TARGETS, help="SMOKE only: fewer targets")
    ap.add_argument("--subject", default="", help="recon: only this subject (one array task each)")
    a = ap.parse_args()
    globals()["TARGETS"] = a.targets
    {"recon": recon, "refs": refs, "manifest": manifest, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
