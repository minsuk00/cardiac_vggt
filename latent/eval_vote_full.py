#!/usr/bin/env python
"""docs/138 §8: N sweep on the FULL test split (180 subjects x af60 / hrv60, latent/build_eval60_full.py), one
model (vote arm or the C2 decode, kind read from the ckpt's args.json, as latent/eval_vote.py).

Windows are NESTED across N: per (subject, plane) one centre c (rng = the bundle manifest seed); the N-window is
clip(c - N//2, 0, 60 - N) + arange(N), so 1 ⊂ 6 ⊂ 12 ⊂ 24 ⊂ 60 on every plane and a gain with N comes only from
added frames. Reference plane: the same rule with c = the target frame (= latent.ef_eval_seq.ref_window), only the
target marked. All frames come from the one pre-simulated 60-frame stream, so cardiac / breathing randomness is
identical across N. Every one of the 60 reference-plane frames is a target.
Arms: m<N> (the model) and frame (each plane's N=1 frame, reference plane = t, no model). Metrics as eval_vote.

Work unit = task (cohort, part): <out>/tasks/<cohort>_p<k>/{test/<subj>.json, ef_in/, ef_seg_cinema_acdc/,
ef_cinema_acdc/}. Arms scored before 2026-12-23 hold Task114 results in ef_seg/ and ef/ instead (merge --ef ef).
    python -m latent.eval_vote_full test     --ckpt <best.pt> --out <dir> --task <i>   (i < 10 * nparts)
    python -m latent.eval_vote_full manifest --out <dir> --task <i>
    seg + score: see latent/vote_eval_full.sh
    python -m latent.eval_vote_full merge    --out <dir>
"""
import argparse
import gc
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

from latent import train as L
import latent.train_trunk as TT
from latent.ef_eval_seq import ref_window
from latent.eval_af60_rand import P, rv
from latent.eval_vote import load_model, metrics, timed, warm_time
import latent.phase_label as PL

sys.path.insert(0, os.path.join(L.ROOT, "evaluation"))
import paths                                                                      # noqa: E402

F60 = 60
SOURCES = ("acdc", "cmrx2023", "cmrx2024", "cmrx2025", "mnms")
COHORTS = [f"{s}_{r}" for s in SOURCES for r in ("af60", "hrv60")]
N_SUBJ = {"acdc": 21, "cmrx2023": 26, "cmrx2024": 32, "cmrx2025": 38, "mnms": 46}   # bundles on disk: split v3 = 163 (v2: 38/46/49 = 180)
N_TEST = 144                                                      # what merge reports: split v4 / v5 test
DEF_ROOT = os.path.join(L.ROOT, "temp", "owned1", "eval60_full")
N_SWEEP = 24                                                      # arm P's deployable phi sweep (docs/145 §5)


def task_of(i, nparts):
    return COHORTS[i // nparts], i % nparts


def subjects(root, cohort):
    return sorted(os.listdir(os.path.join(root, cohort, "out")))


def nested(c, n, F=F60):
    s = np.clip(np.asarray(c) - n // 2, 0, F - n)
    return s[..., None] + np.arange(n)


@torch.no_grad()
def test(a, pred, cfg, dev, trunk=None, phase="off"):
    """phase != 'off' (arm P, docs/148): no frame is marked; target t is queried with trunk.phi =
    phi(ref_pos[t]) from the subject's LV curve (a GT-TIMING query); plus the deployable sweep: arm 'q60' = the
    N=60 input queried at phi = k/N_SWEEP, k < N_SWEEP (no GT timing; saved for EF only, not scored vs a GT)."""
    cohort, k = task_of(a.task, a.nparts)
    allsub = subjects(a.root, cohort)
    assert a.max_targets or len(allsub) == N_SUBJ[cohort.split("_")[0]], (cohort, len(allsub))   # smoke: any root
    td = os.path.join(a.out, "tasks", f"{cohort}_p{k}")
    # NIfTI names carry sidx = the position in --root's listing: resuming an --out made with another --root would
    # overwrite other subjects' volumes
    mine = {s: allsub.index(s) for s in allsub[k::a.nparts]}
    for p in glob.glob(os.path.join(td, "test", "*.json")):
        r = json.load(open(p))
        assert mine.get(r["subject"]) == r["sidx"], f"{p}: sidx {r['sidx']} is from another --root; use a fresh --out"
    efd = os.path.join(td, "ef_in"); os.makedirs(efd, exist_ok=True)
    NS =[int(x) for x in a.ns.split(",")]
    for subj in allsub[k::a.nparts]:
        sd = os.path.join(a.root, cohort, "out", subj)
        sidx = allsub.index(subj)
        op_ = os.path.join(td, "test", f"{subj}.json")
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
        centre = np.random.default_rng(int(man["seed"])).integers(0, F, size=D)
        win = {n: nested(centre, n, F) for n in NS + [1]}
        for n1, n2 in zip(sorted(win), sorted(win)[1:]):        # nesting is the design; prove it per subject
            assert all(set(win[n1][z]) <= set(win[n2][z]) for z in range(D)), (n1, n2)
        rows, t0 = {}, time.time()
        with tempfile.TemporaryDirectory() as tmp:
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", cohort), subj), breath, dev, dz_mm, man["scatter"])
            assert int(round(float(batch["slice_indices"][0, 0]))) == ref
            ar = torch.arange(D, device=dev)
            T = a.max_targets or F

            def save(arm, t, v, cov, sec, g):
                r = metrics(v, gt[t], mask, content, cov)
                r["sec_wall"] = sec
                for key, x in r.items():
                    rows.setdefault(arm, {}).setdefault(key, []).append(x)
                arr = (np.clip(v, 0, None) * content).astype(np.float32).transpose(2, 1, 0) * roi
                nib.save(nib.Nifti1Image(arr, g.affine), f"{efd}/{cohort}__s{sidx:03d}__{arm}__t{t:02d}_0000.nii.gz")

            gts = {}
            for t in range(T):
                g = gts[t] = nib.load(f"{sd}/gt/gt_t{t:02d}.nii.gz")
                nib.save(nib.Nifti1Image(np.asarray(g.dataobj, dtype=np.float32) * roi, g.affine),
                         f"{efd}/{cohort}__s{sidx:03d}__gt__t{t:02d}_0000.nii.gz")
                fr = win[1][:, 0].copy(); fr[ref] = t
                save("frame", t, batch["phases"][0][torch.as_tensor(fr, device=dev), ar].float().cpu().numpy(), None, 0.0, g)
            warm = {}
            if phase != "off":
                lv = PL.lv_curve_rel(man["rel_path"])
                phis = [float(PL.phi(lv, man["rhythm"]["ref_pos"][t], phase)) for t in range(T)]
            real_reset = torch._dynamo.reset    # as eval_vote.test: no per-forward dynamo reset (recompiles),
            torch._dynamo.reset = lambda: None  # one reset per subject
            try:
                for n, t in [(n, t) for n in NS for t in range(T)]:
                    cand = win[n].copy()
                    cand[ref], ts = ref_window(t, n, F)
                    assert cand[ref, ts] == t
                    images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
                    is_ref = torch.zeros(D * n, dtype=torch.bool, device=dev)
                    if phase == "off":
                        is_ref[ref * n + ts] = True
                    else:
                        trunk.phi = torch.tensor(phis[t], device=dev)
                    if t == 0:
                        warm[f"m{n}"] = warm_time(pred, images, z_idx, is_ref, z_plane, frames)
                    save(f"m{n}", t, *timed(pred, images, z_idx, is_ref, z_plane, frames), gts[t])
                if phase != "off":                                   # deployable sweep at the full N=60 input
                    cand = nested(centre, F, F)                      # every plane: all 60 frames
                    assert (cand == np.arange(F)).all()
                    images, z_idx, _, z_plane, frames = TT.inputs_from_batch(batch, cand, dev)
                    is_ref = torch.zeros(D * F, dtype=torch.bool, device=dev)
                    for q in range(N_SWEEP):
                        trunk.phi = torch.tensor(q / N_SWEEP, device=dev)
                        v, _, _ = timed(pred, images, z_idx, is_ref, z_plane, frames)
                        arr = (np.clip(v, 0, None) * content).astype(np.float32).transpose(2, 1, 0) * roi
                        nib.save(nib.Nifti1Image(arr, gts[0].affine), f"{efd}/{cohort}__s{sidx:03d}__q60__t{q:02d}_0000.nii.gz")
            finally:
                torch._dynamo.reset = real_reset
            real_reset(); gc.collect(); torch.cuda.empty_cache()
        res = {"cohort": cohort, "subject": subj, "source": man.get("source", cohort.split("_")[0]), "sidx": sidx,
               "targets": list(range(T)), "D": D, "ns": NS, "centre": centre.tolist(), "sec_warm": warm, "per_target": rows,
               "phase": phase, "phi_targets": phis if phase != "off" else None,
               "n_sweep": N_SWEEP if phase != "off" else 0,
               "mean": {arm: {key: float(np.mean(x)) for key, x in r.items()} for arm, r in rows.items()}}
        os.makedirs(os.path.dirname(op_), exist_ok=True)
        json.dump(res, open(op_, "w"), indent=1)
        print(cohort, subj, " ".join(f"{arm}={m['psnr']:.2f}" for arm, m in res["mean"].items()), f"{time.time() - t0:.0f}s", flush=True)


def manifest(a):
    """ef_manifest.json of one task. Idempotent: an existing manifest over the same subjects is kept (its dump_id
    stamps ef_seg; a new id after a requeue would make run_seg refuse the half-filled seg dir)."""
    cohort, k = task_of(a.task, a.nparts)
    td = os.path.join(a.out, "tasks", f"{cohort}_p{k}")
    want = subjects(a.root, cohort)[k::a.nparts]
    recs = [json.load(open(os.path.join(td, "test", f"{s}.json"))) for s in want]
    subs = [{"cohort": r["cohort"], "subject": r["subject"], "sidx": r["sidx"], "T": len(r["targets"]),
             "targets": r["targets"], "arms": ["gt"] + sorted(r["mean"]), "gt_cached": False} for r in recs]
    p = os.path.join(td, "ef_in", "ef_manifest.json")
    if os.path.exists(p) and json.load(open(p))["subjects"] == subs:
        print("manifest kept", p)
        return
    meta = {"method": "eval_vote_full", "dump_id": uuid.uuid4().hex, "roi": "mask_heart_pad10"}
    json.dump({"meta": meta, "subjects": subs}, open(p, "w"), indent=1)
    print("manifest written", p, len(subs))


def sweep(a):
    """Arm P: LV curve (ml) of the q60 sweep -> <task>/<ef>/sweep.json {subject: [N_SWEEP] or None (LV never
    segmented)}. Run before pack_ef.sh removes the loose segs; phase_compare.py reads it."""
    sys.path.insert(0, os.path.join(L.ROOT, "evaluation", "src", "score"))
    import ef_dice as E
    cohort, k = task_of(a.task, a.nparts)
    td = os.path.join(a.out, "tasks", f"{cohort}_p{k}")
    seg, out = os.path.join(td, "ef_seg" + a.ef[2:]), {}
    for p in sorted(glob.glob(os.path.join(td, "test", "*.json"))):
        r = json.load(open(p))
        n = r["n_sweep"]
        if not n:
            continue
        miss = [q for q in range(n) if not os.path.exists(E.seg_path(seg, cohort, r["sidx"], "q60", q))]
        assert not miss, f"{r['subject']}: {len(miss)} q60 segs missing in {seg}"
        c, vox = E.curve(seg, cohort, r["sidx"], "q60", n)
        out[r["subject"]] = None if c is None else (c * vox / 1000).tolist()
    if out:
        json.dump(out, open(os.path.join(td, a.ef, "sweep.json"), "w"))
    print("q60 sweep curves", len(out))


def ef_stats(rows, arm):
    ok = [r for r in rows if r["arms"].get(arm, {}).get("ef") is not None]
    g = np.array([r["arms"]["gt"]["ef"] for r in ok]); p = np.array([r["arms"][arm]["ef"] for r in ok])

    def mean(key):
        v = [r["arms"][arm][key] for r in rows if r["arms"].get(arm, {}).get(key) is not None]
        return float(np.mean(v)) if v else None
    return {"n": len(ok), "n_rows": len(rows), "ef": float(p.mean()), "abs_def": float(np.abs(p - g).mean()),
            "slope": float(np.polyfit(g, p, 1)[0]), "r": float(np.corrcoef(g, p)[0, 1]), "bias": float((p - g).mean()),
            "vtc_nmae": mean("nmae"), "dice_lv_ed": mean("dice_lv_ed"), "dice_lv_es": mean("dice_lv_es"),
            "dice_myo_es": mean("dice_myo_es")}


def merge(a):
    tds = sorted(glob.glob(os.path.join(a.out, "tasks", "*_p*")))
    recs, rows = [], []
    miss = [td for td in tds if not os.path.exists(f"{td}/{a.ef}/rows.json")]
    assert not miss, f"{len(miss)} task dirs have no {a.ef}/rows.json (unscored): {miss[:3]}"
    for td in tds:
        recs += [json.load(open(p)) for p in sorted(glob.glob(f"{td}/test/*.json"))]
        rp = f"{td}/{a.ef}/rows.json"
        cohort = os.path.basename(td).rsplit("_p", 1)[0]
        rows += [dict(r, cohort=cohort, source=cohort.split("_")[0]) for r in json.load(open(rp))]
    qc = paths.qc_excluded()        # report split v5's test: the task dirs also hold subjects dropped by v3 / v4
    recs = [r for r in recs if r["subject"] not in qc]
    rows = [r for r in rows if r["subject"] not in qc]
    rhythms = getattr(a, "rhythms", "af60,hrv60").split(",")
    assert {r["cohort"].rsplit("_", 1)[1] for r in recs} == set(rhythms), f"task dirs hold other rhythms than {rhythms}"
    n_exp = len(rhythms) * N_TEST
    print(f"test jsons {len(recs)}/{n_exp}, EF rows {len(rows)}/{n_exp} (GT-seg drops are logged by the scorer)")
    assert len(recs) == n_exp and len({(r["cohort"], r["subject"]) for r in recs}) == n_exp, \
        "test jsons != v5 test cohort (missing, or duplicated across task dirs: use a FRESH --out)"
    arms = sorted(recs[0]["mean"], key=lambda s: (s != "frame", int(s[1:]) if s[0] == "m" and s[1:].isdigit() else 0))

    def avg(rr):
        return {arm: {key: float(np.mean([r["mean"][arm][key] for r in rr])) for key in rr[0]["mean"][arm]} for arm in arms}

    def warm(rr):
        return {arm: float(np.median([r["sec_warm"][arm] for r in rr])) for arm in arms if arm in rr[0]["sec_warm"]}
    out = {"n_test": len(recs), "n_ef": len(rows), "psnr": {}, "ef": {}, "sec_warm_median": warm(recs)}
    for rh in (*rhythms, "both") if len(rhythms) > 1 else rhythms:
        rs = [r for r in recs if rh == "both" or r["cohort"].endswith(rh)]
        es = [r for r in rows if rh == "both" or r["cohort"].endswith(rh)]
        if not rs:
            continue
        out["psnr"][rh] = {"all": avg(rs), "n": len(rs),
                           "per_source": {s: avg([r for r in rs if r["source"] == s]) for s in SOURCES if any(r["source"] == s for r in rs)}}
        out["ef"][rh] = {"all": {arm: ef_stats(es, arm) for arm in arms} if es else {},
                         "per_source": {s: {arm: ef_stats([r for r in es if r["source"] == s], arm) for arm in arms}
                                        for s in SOURCES if any(r["source"] == s for r in es)}}
    sfx = "" if a.ef == "ef" else a.ef[2:]        # ef_cinema_acdc -> summary_v5_cinema_acdc.json (docs/147 §16)
    # summary.json = the v2-era n=180 merge, summary_v3*.json = split v3's n=163
    json.dump(out, open(os.path.join(a.out, f"summary_v5{sfx}.json"), "w"), indent=1)
    for rh in out["psnr"]:
        print(f"\n== {rh}: n_test {out['psnr'][rh]['n']}")
        print(f"{'arm':7}{'PSNR':>7}{'hole':>7}{'|dEF|':>7}{'slope':>7}{'bias':>7}{'NMAE':>7}{'DiceED':>8}{'n_ef':>6}")
        for arm in arms:
            p, e = out["psnr"][rh]["all"][arm], out["ef"][rh]["all"].get(arm)
            print(f"{arm:7}{p['psnr']:7.2f}{p.get('hole', float('nan')):7.4f}" +
                  (f"{e['abs_def']:7.2f}{e['slope']:7.2f}{e['bias']:+7.1f}{e['vtc_nmae']:7.2f}{e['dice_lv_ed']:8.3f}{e['n']:6d}" if e else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "manifest", "sweep", "merge"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=DEF_ROOT)
    ap.add_argument("--task", type=int, default=0); ap.add_argument("--nparts", type=int, default=3)
    ap.add_argument("--ns", default="1,6,12,24,60")
    ap.add_argument("--max-targets", type=int, default=0, help="SMOKE only: first n targets (0 = all 60)")
    ap.add_argument("--ef", choices=("ef_cinema_acdc", "ef"), default="ef_cinema_acdc",
                    help="sweep / merge: per-task EF dir (ef = Task114, ef_cinema_acdc = CineMA)")
    ap.add_argument("--rhythms", choices=("af60,hrv60", "af60", "hrv60"), default="af60,hrv60",
                    help="merge: the rhythms that were run (af60 only = array tasks 0-2,6-8,12-14,18-20,24-26)")
    a = ap.parse_args()
    if a.cmd != "test":
        return {"manifest": manifest, "sweep": sweep, "merge": merge}[a.cmd](a)
    mj = os.path.join(a.out, "model.json")
    if os.path.exists(mj):
        old = json.load(open(mj))["ckpt"]
        assert os.path.realpath(old) == os.path.realpath(a.ckpt), f"{a.out} holds results of {old}; use a fresh --out"
    dev = torch.device("cuda:0")
    pred, cfg, kind, trunk, _ = load_model(a.ckpt, dev)
    phase = json.load(open(os.path.join(os.path.dirname(a.ckpt), "args.json"))).get("phase", "off")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"ckpt": a.ckpt, "kind": kind, "ns": a.ns, "phase": phase}, open(f"{mj}.{a.task}.tmp", "w"))
    os.replace(f"{mj}.{a.task}.tmp", mj)                          # atomic: the other array tasks read it above
    test(a, pred, cfg, dev, trunk, phase)


if __name__ == "__main__":
    main()
