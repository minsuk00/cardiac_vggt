"""docs/143 (goal 8) analysis: the {R_rerun, Rclean} x {normal, clean-ref} eval -> paired stats, |dz_ref| strata, gate.

Unit = test subject (n = 20), af60 / hrv60 averaged (as docs/142 §10b); arm m60 is the headline, m12 also reported.
Per subject: |dEF|, VTC NMAE, LV Dice ED/ES (ef_<rh>/rows.json), heart PSNR and heart holes (test/*/<subj>.json).
EF bias and slope are pooled over subjects per rhythm. Paired differences: mean, median, 95 % bootstrap CI over
subjects (10k), fraction of subjects improving. Strata: each target's reference-frame |dz| (re-derived from the
bundle manifest's breathing model, as the frozen bundle was built) in <=1 / 1-6 / >6 mm; per-target heart PSNR and
|LV - LV_gt| / LV range, paired per target, bootstrap over subjects. Val: 90 subjects (and stratified 30) at N=12/60.

    python latent/scripts/refclean_gate.py --cells RN=<dir> RC=<dir> CN=<dir> CC=<dir> --out <json>
      RN = R_rerun@normal, RC = R_rerun@clean, CN = Rclean@normal, CC = Rclean@clean
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = "/home/minsukc/vggt"
sys.path.insert(0, ROOT)
from evaluation.src.engine.build_af_bundle import DT, T_BREATH, breathing_model  # noqa: E402
from training.data.respiratory import lujan_displacement  # noqa: E402

B = f"{ROOT}/scratch/interp/eval60"
RH = ("af60", "hrv60")
ARMS = ("m60", "m12")
STRATA = (("<=1", 0.0, 1.0), ("1-6", 1.0, 6.0), (">6", 6.0, 1e9))
rng = np.random.default_rng(0)


def boot(d, n=10000):
    d = np.asarray(d, float)
    i = rng.integers(0, len(d), (n, len(d)))
    m = d[i].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dz_ref(cohort, subj):
    p = f"{B}/{cohort}/out/{subj}/manifest.json"
    man = json.load(open(p if os.path.exists(p) else p.replace("/out/", "/_excluded_v3/")))     # split-v3 QC moved 2
    ref = int(man["scatter"]["ref_plane"])
    u, amp, r0, n, _ = breathing_model(man)
    return np.abs(np.array([u[0] * amp * float(lujan_displacement(float((r0[ref] + k * DT / T_BREATH) % 1.0), 1.0, n=n))
                            for k in range(60)]))


def load_cell(d):
    """-> {subj: {rh: {arm: dict(ef, ef_gt, nmae, dice_ed, dice_es, psnr, hole, psnr_t (60,), lverr_t (60,))}}}"""
    out = {}
    for rh in RH:
        rows = {r["subject"]: r for r in json.load(open(f"{d}/ef_{rh}/rows.json"))}
        for f in sorted(glob.glob(f"{d}/test/*_{rh}/*.json")):
            t = json.load(open(f))
            s = t["subject"]
            g = np.asarray(rows[s]["arms"]["gt"]["lv_ml"], float)
            for arm in ARMS:
                a = rows[s]["arms"][arm]
                lv = np.asarray(a["lv_ml"], float)
                out.setdefault(s, {}).setdefault(rh, {})[arm] = dict(
                    ef=float(a["ef"]), ef_gt=float(rows[s]["arms"]["gt"]["ef"]), nmae=float(a["nmae"]),
                    dice_ed=float(a["dice_lv_ed"]), dice_es=float(a["dice_lv_es"]),
                    psnr=float(t["mean"][arm]["psnr"]), hole=float(t["mean"][arm].get("hole", np.nan)),
                    psnr_t=np.asarray(t["per_target"][arm]["psnr"], float),
                    lverr_t=np.abs(lv - g) / max(g.max() - g.min(), 1e-6) * 100, cohort=t["cohort"])
    assert len(out) == 20 and all(len(v) == 2 for v in out.values()), {s: list(v) for s, v in out.items()}
    return out


def per_subject(cell, arm, key):
    if key == "adef":
        f = lambda m: abs(m["ef"] - m["ef_gt"])  # noqa: E731
    else:
        f = lambda m: m[key]  # noqa: E731
    return {s: float(np.mean([f(cell[s][rh][arm]) for rh in RH])) for s in cell}


def summary(cell, arm):
    r = {k: float(np.mean(list(per_subject(cell, arm, k).values())))
         for k in ("adef", "nmae", "dice_ed", "dice_es", "psnr", "hole")}
    for rh in RH:
        ef = np.array([cell[s][rh][arm]["ef"] for s in cell]); gt = np.array([cell[s][rh][arm]["ef_gt"] for s in cell])
        r[f"bias_{rh}"] = float((ef - gt).mean())
        r[f"slope_{rh}"] = float(np.polyfit(gt, ef, 1)[0])
    return r


# lower is better for these; higher for the rest
LOWER = {"adef", "nmae", "hole"}


def paired(A, Bc, arm):
    """B - A per subject."""
    res = {}
    for k in ("nmae", "adef", "psnr", "dice_ed", "dice_es", "hole"):
        a, b = per_subject(A, arm, k), per_subject(Bc, arm, k)
        d = np.array([b[s] - a[s] for s in sorted(a)])
        better = d < 0 if k in LOWER else d > 0
        res[k] = dict(mean=float(d.mean()), median=float(np.median(d)), ci=boot(d), frac_better=float(better.mean()))
    return res


def strata(A, Bc, arm, dz):
    """Per-target B - A, by the target's reference |dz| (mm); per-subject mean within a stratum, boot over subjects."""
    res = {}
    for name, lo, hi in STRATA:
        dp, dl, nt = [], [], 0
        for s in sorted(A):
            pp, ll = [], []
            for rh in RH:
                m = (dz[(s, rh)] > lo) & (dz[(s, rh)] <= hi) if lo > 0 else dz[(s, rh)] <= hi
                pp += list((Bc[s][rh][arm]["psnr_t"] - A[s][rh][arm]["psnr_t"])[m])
                ll += list((Bc[s][rh][arm]["lverr_t"] - A[s][rh][arm]["lverr_t"])[m])
            if pp:
                dp.append(np.mean(pp)); dl.append(np.mean(ll)); nt += len(pp)
        res[name] = dict(n_subj=len(dp), n_targets=nt,
                         psnr=dict(mean=float(np.mean(dp)), ci=boot(dp), frac_better=float(np.mean(np.array(dp) > 0))),
                         lverr_pp=dict(mean=float(np.mean(dl)), ci=boot(dl), frac_better=float(np.mean(np.array(dl) < 0))))
    return res


def val_cell(d):
    recs = {json.load(open(p))["vi"]: json.load(open(p)) for p in glob.glob(f"{d}/val/*.json")}
    assert len(recs) == 90, len(recs)
    return recs


def val_paired(A, Bc, strat):
    out = {}
    for sub, keep in (("all90", lambda v: True), ("strat30", lambda v: v in strat)):
        for n in ("m12", "m60"):
            d = np.array([Bc[v][n]["psnr"] - A[v][n]["psnr"] for v in sorted(A) if keep(v)])
            out[f"{sub}_{n}"] = dict(mean=float(d.mean()), ci=boot(d), frac_better=float((d > 0).mean()),
                                     frac_ge_0p3=float((d >= 0.3).mean()), n=len(d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs=4, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-val", action="store_true")
    a = ap.parse_args()
    paths = dict(c.split("=", 1) for c in a.cells)
    cells = {k: load_cell(paths[k]) for k in ("RN", "RC", "CN", "CC")}
    dz = {(s, rh): dz_ref(cells["RN"][s][rh]["m60"]["cohort"], s) for s in cells["RN"] for rh in RH}
    comps = {"i_package": ("RN", "CC"), "ii_retrain": ("RC", "CC"), "iii_input": ("RN", "RC"),
             "iv_robust": ("RN", "CN")}
    res = {"cells": paths, "summary": {k: {arm: summary(c, arm) for arm in ARMS} for k, c in cells.items()},
           "paired": {}, "strata": {}}
    for name, (x, y) in comps.items():
        res["paired"][name] = {arm: paired(cells[x], cells[y], arm) for arm in ARMS}
        res["strata"][name] = {arm: strata(cells[x], cells[y], arm, dz) for arm in ARMS}
    allz = np.concatenate(list(dz.values()))
    res["dz_ref_targets"] = {name: float(((allz > lo) & (allz <= hi)).mean() if lo > 0 else (allz <= hi).mean())
                             for name, lo, hi in STRATA}
    p = res["paired"]["i_package"]["m60"]
    vtc_pass = p["nmae"]["mean"] <= -0.7 and p["nmae"]["ci"][1] < 0
    psnr_pass = p["psnr"]["mean"] >= 0.3 and p["psnr"]["frac_better"] >= 0.7
    ef_ok = p["adef"]["ci"][0] <= 0                      # |dEF| not significantly worse
    res["gate"] = dict(vtc_pass=vtc_pass, psnr_pass=psnr_pass, ef_not_worse=ef_ok,
                       PASS=bool((vtc_pass or psnr_pass) and ef_ok))
    if not a.no_val:
        sys.path.insert(0, ROOT)
        from inference.load_run import read_run_config
        from latent import train as L
        from latent.strat_val import stratified_indices
        cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
        strat = set(stratified_indices(L.make_ds(cfg, "val", "training/splits/pooled_curated_v2.txt"), 6))   # the cells' val
        vc = {k: val_cell(paths[k]) for k in ("RN", "RC", "CN", "CC")}
        res["val"] = {name: val_paired(vc[x], vc[y], strat) for name, (x, y) in comps.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"gate": res["gate"], "i_m60": res["paired"]["i_package"]["m60"],
                      "dz_ref_targets": res["dz_ref_targets"]}, indent=1))


if __name__ == "__main__":
    main()
