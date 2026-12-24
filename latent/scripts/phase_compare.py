"""docs/148: arm P (target-phase query) vs R on the full test split (latent/eval_vote_full.py outputs).

Stage `motion` (CPU, cached): per (task, subject, arm in ARMS) the motion PSNR of every target from the saved
NIfTIs (<task>/ef_in, or <task>/ef_nifti.tar when archived): mask = GT swing (max - min over the 60 targets) > 0.05
(training.metrics.MOTION_MASK_TAU) inside the heart ROI the NIfTIs were cut to; PSNR = 10 log10(1 / MSE) as
eval_vote.metrics. Stage `compare`: per subject (af60/hrv60 averaged, as refclean_gate) for each arm vs the
control (R_rerun):
  matched (all arms; P queried at phi(ref_pos[t]) = GT TIMING): EDV/ESV error (60-target max/min of LV, ml), |dEF|,
    EF bias/slope per rhythm, VTC NMAE, LV Dice ED/ES, heart PSNR, holes, motion PSNR;
  deployable (P only): the 24-point phi sweep q60 -> EDV/ESV/EF (no GT timing);
  paired differences: mean, median, 10k bootstrap CI over subjects, fraction better;
  strata: GT-EF tertile, source, cycle part of each target (time2 phi of ref_pos: ED <.05|>.95, systole,
    ES .45-.55, early diastole .55-.75, late diastole .75-.95); flagged subjects (ED->ES not in 3..9 frames) dropped
    as a sensitivity check;
  decision rule docs/145 §6 items 1-4.

    python latent/scripts/phase_compare.py motion  --arm NAME=DIR [...] --cache DIR [--workers 8]
    python latent/scripts/phase_compare.py compare --arm NAME=DIR [...] --control R_rerun --cache DIR --out JSON
  (pass R_seed1 as an ordinary --arm: its paired row vs the control is the seed-noise floor)
  holes: "not increased" is read as a paired mean increase <= 0.0005 (0.05 pp of heart voxels).
"""
import argparse
import glob
import gzip
import json
import os
import shutil
import sys
import tarfile
import tempfile
from multiprocessing import Pool

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import latent.phase_label as PL  # noqa: E402
from latent import train as L  # noqa: E402

RH = ("af60", "hrv60")
ARMS = ("m60",)            # N = 60 only (user decision 2026-12-11: all frames per slice; P evals re-run NS=60)
TAU = 0.05
# Scores to read, the same for every arm: CineMA-acdc, or EF_DIR=ef for the arms scored with Task114 (before
# 2026-12-23). An arm without that dir fails, so the two segmenters are never compared with each other.
EF_DIR = os.environ.get("EF_DIR", "ef_cinema_acdc")
assert EF_DIR in ("ef", "ef_cinema_acdc"), EF_DIR
SEG = EF_DIR[2:]                                                  # suffix of ef_seg / cf60_seg
BUNDLES = os.path.join(L.ROOT, "temp", "owned1", "eval60_full")
PARTS = (("ED", lambda p: (p < 0.05) | (p >= 0.95)), ("systole", lambda p: (p >= 0.05) & (p < 0.45)),
         ("ES", lambda p: (p >= 0.45) & (p < 0.55)), ("early_dia", lambda p: (p >= 0.55) & (p < 0.75)),
         ("late_dia", lambda p: (p >= 0.75) & (p < 0.95)))
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- motion stage
class Src:
    """Read ef_in NIfTIs from a directory or from the archived ef_nifti.tar. The tar is first copied to node-local
    /tmp: random member reads straight from GPFS ran at ~2 % CPU (measured: no task finished in 50 min)."""

    def __init__(self, td):
        self.dir = os.path.join(td, "ef_in")
        self.tar, self.local = None, None
        if not os.path.isdir(self.dir):
            self.local = tempfile.mkdtemp(prefix="phase_cmp_", dir="/tmp")
            try:
                p = os.path.join(self.local, "ef_nifti.tar")
                shutil.copyfile(os.path.join(td, "ef_nifti.tar"), p)
                self.tar = tarfile.open(p)
                self.members = {os.path.basename(m.name): m for m in self.tar.getmembers()
                                if m.name.startswith("ef_in/")}
            except BaseException:
                self.close()
                raise

    def close(self):
        if self.tar is not None:
            self.tar.close()
        if self.local is not None:
            shutil.rmtree(self.local, ignore_errors=True)

    def load(self, name):
        if self.tar is None:
            return np.asarray(nib.load(os.path.join(self.dir, name)).dataobj, dtype=np.float32)
        raw = self.tar.extractfile(self.members[name]).read()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        return np.asarray(img.dataobj, dtype=np.float32)


def motion_task(job):
    td, out = job
    if os.path.exists(out):
        return out
    cohort = os.path.basename(td).rsplit("_p", 1)[0]
    src = Src(td)
    res = {}
    try:
        for f in sorted(glob.glob(f"{td}/test/*.json")):
            t = json.load(open(f))
            s, T = t["sidx"], len(t["targets"])
            name = lambda arm, k: f"{cohort}__s{s:03d}__{arm}__t{k:02d}_0000.nii.gz"  # noqa: E731
            g = np.stack([src.load(name("gt", k)) for k in range(T)])
            m = (g.max(0) - g.min(0)) > TAU
            assert m.any(), f"{td} {t['subject']}: empty motion mask"
            res[t["subject"]] = {"n_vox": int(m.sum())}
            for arm in ARMS:
                if arm not in t["mean"]:
                    continue
                ps = []
                for k in range(T):
                    v = src.load(name(arm, k))
                    ps.append(float(10 * np.log10(1.0 / max(((v - g[k]) ** 2)[m].mean(), 1e-10))))
                res[t["subject"]][arm] = ps
    finally:
        src.close()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    return out


def motion(a):
    jobs = [(td, os.path.join(a.cache, name, os.path.basename(td) + ".json"))
            for name, d in a.arms.items() for td in sorted(glob.glob(f"{d}/tasks/*_p*"))]
    with Pool(a.workers) as p:
        for o in p.imap_unordered(motion_task, jobs):
            print("done", o, flush=True)


# ---------------------------------------------------------------- compare stage
def boot(d, n=10000):
    d = np.asarray(d, float)
    i = rng.integers(0, len(d), (n, len(d)))
    m = d[i].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def sweep_curve(td, cohort, sidx, n, arm="q60", seg="ef_seg" + SEG):
    sys.path.insert(0, os.path.join(L.ROOT, "evaluation", "src", "score"))
    import ef_dice as E
    if not os.path.exists(E.seg_path(os.path.join(td, seg), cohort, sidx, arm, 0)):
        raise FileNotFoundError(f"{td}/{seg}: no {arm} segs of s{sidx:03d} (packed? tar xf {td}/ef_nifti.tar -C {td})")
    cur, vox = E.curve(os.path.join(td, seg), cohort, sidx, arm, n)
    return None if cur is None else cur * vox / 1000


def sweep_rec(c):
    """LV curve (ml) -> EF / EDV / ESV; None when the LV vanishes somewhere (ef_dice.ef_of's rule)."""
    return None if c is None or c.min() <= 0 else dict(
        ef=float((c.max() - c.min()) / c.max() * 100), edv=float(c.max()), esv=float(c.min()))


def load_arm(name, d, cache):
    """-> {(subject, rh): rec}"""
    out = {}
    sys.path.insert(0, os.path.join(L.ROOT, "evaluation"))
    import paths
    qc = paths.qc_excluded()
    PL.use_table("latent/phase_lv_curves_cinema.json" if SEG else None)     # cycle-part strata, same segmenter
    for td in sorted(glob.glob(f"{d}/tasks/*_p*")):
        cohort = os.path.basename(td).rsplit("_p", 1)[0]
        rh = cohort.split("_")[1]
        rows = {r["subject"]: r for r in json.load(open(f"{td}/{EF_DIR}/rows.json"))}
        mot = json.load(open(os.path.join(cache, name, os.path.basename(td) + ".json")))
        for f in sorted(glob.glob(f"{td}/test/*.json")):
            t = json.load(open(f))
            s = t["subject"]
            if SEG and s in qc:                                 # CineMA: split v5's test (144); ef = the v2-era 180
                continue
            if s not in rows:                                  # GT seg dropped by the scorer
                continue
            mp = f"{BUNDLES}/{cohort}/out/{s}/manifest.json"
            if not os.path.exists(mp):                          # split-v3 QC moved it (docs/147 §15); keep v2 n=180
                mp = f"{BUNDLES}/{cohort}/_excluded_v3/{s}/manifest.json"
            man = json.load(open(mp))
            lvtab = PL.lv_curve_rel(man["rel_path"])
            ref_pos = np.asarray(man["rhythm"]["ref_pos"], float)[:len(t["targets"])]
            g = np.asarray(rows[s]["arms"]["gt"]["lv_ml"], float)
            rec = dict(cohort=cohort, source=cohort.split("_")[0], ef_gt=float(rows[s]["arms"]["gt"]["ef"]),
                       edv_gt=float(g.max()), esv_gt=float(g.min()),
                       part_phi=PL.phi(lvtab, ref_pos, "time2"),
                       flagged=not 3 <= (int(np.argmin(lvtab)) - int(np.argmax(lvtab))) % 12 <= 9)
            for arm in ARMS:
                if arm not in t["mean"]:
                    continue
                a_ = rows[s]["arms"][arm]
                # an all-empty LV seg -> ef_eval writes only {lv_ml: None, ef: None}: keep the record, fields NaN
                lv = np.asarray([np.nan] * len(g) if a_.get("lv_ml") is None else a_["lv_ml"], float)
                rec[arm] = dict(ef=a_["ef"], edv=float(np.nanmax(lv)) if np.isfinite(lv).any() else np.nan,
                                esv=float(np.nanmin(lv)) if np.isfinite(lv).any() else np.nan,
                                nmae=a_.get("nmae", np.nan),
                                dice_ed=a_.get("dice_lv_ed", np.nan), dice_es=a_.get("dice_lv_es", np.nan),
                                psnr=float(t["mean"][arm]["psnr"]), hole=float(t["mean"][arm].get("hole", np.nan)),
                                psnr_t=np.asarray(t["per_target"][arm]["psnr"], float),
                                mpsnr_t=np.asarray(mot[s][arm], float),
                                lverr_t=np.abs(lv - g) / max(g.max() - g.min(), 1e-6) * 100)
                rec[arm]["mpsnr"] = float(rec[arm]["mpsnr_t"].mean())
            if t.get("n_sweep"):
                sw = f"{td}/{EF_DIR}/sweep.json"        # eval_vote_full sweep; absent for arms whose segs are unpacked
                if os.path.exists(sw):
                    c = json.load(open(sw))[s]
                    rec["q60"] = sweep_rec(None if c is None else np.asarray(c))
                else:
                    rec["q60"] = sweep_rec(sweep_curve(td, cohort, t["sidx"], t["n_sweep"]))
                if os.path.isdir(os.path.join(td, "cf60_seg" + SEG)):      # counterfactual (eval_phase_static)
                    rec["q60s"] = sweep_rec(sweep_curve(td, cohort, t["sidx"], t["n_sweep"], "q60s", "cf60_seg" + SEG))
                    pa = json.load(open(os.path.join(td, "cf60_partners.json"))).get(s)
                    if pa is not None:                       # x60: partner's inputs, this subject's 60 matched phi
                        rec["x60"] = sweep_rec(sweep_curve(td, cohort, t["sidx"], len(t["targets"]), "x60", "cf60_seg" + SEG))
                        rec["partner"] = pa
            out[(s, rh)] = rec
    return out


KEYS = {  # key -> (getter on (rec, arm), lower_is_better)
    "edv_err": (lambda r, a: r[a]["edv"] - r["edv_gt"], None), "esv_err": (lambda r, a: r[a]["esv"] - r["esv_gt"], None),
    "abs_edv_err": (lambda r, a: abs(r[a]["edv"] - r["edv_gt"]), True),
    "abs_esv_err": (lambda r, a: abs(r[a]["esv"] - r["esv_gt"]), True),
    "ef_err": (lambda r, a: r[a]["ef"] - r["ef_gt"], None), "adef": (lambda r, a: abs(r[a]["ef"] - r["ef_gt"]), True),
    "nmae": (lambda r, a: r[a]["nmae"], True), "dice_ed": (lambda r, a: r[a]["dice_ed"], False),
    "dice_es": (lambda r, a: r[a]["dice_es"], False), "psnr": (lambda r, a: r[a]["psnr"], False),
    "mpsnr": (lambda r, a: r[a]["mpsnr"], False), "hole": (lambda r, a: r[a]["hole"], True)}
SWEEP_KEYS = ("edv_err", "esv_err", "abs_edv_err", "abs_esv_err", "ef_err", "adef")


EF_KEYS = {"ef_err", "adef"}


def per_subject(cell, arm, key, subs):
    """Subject -> mean over rhythms. A subject is kept only when both rhythms give a finite value; only the EF keys
    need a non-None EF. Dropped subjects are visible as n < n_subjects in `paired`, which `rule` treats as FAIL."""
    f = KEYS[key][0]
    vals = {}
    for s in subs:
        v = []
        for rh in RH:
            r = cell.get((s, rh))
            if r is None or r.get(arm) is None or (key in EF_KEYS and r[arm].get("ef") is None):
                continue
            x = f(r, arm)
            if x is not None and np.isfinite(x):
                v.append(x)
        if len(v) == len(RH):
            vals[s] = float(np.mean(v))
    return vals


def summary(cell, arm, subs):
    r = {k: float(np.mean(list(per_subject(cell, arm, k, subs).values())))
         for k in (SWEEP_KEYS if arm.startswith("q") else KEYS)}
    for rh in RH:
        pts = [(cell[(s, rh)]["ef_gt"], cell[(s, rh)][arm]["ef"]) for s in subs if (s, rh) in cell
               and cell[(s, rh)].get(arm) is not None and cell[(s, rh)][arm].get("ef") is not None]
        r[f"n_{rh}"] = len(pts)
        if len(pts) < 3:                                    # e.g. static results for one rhythm only
            r[f"bias_{rh}"] = r[f"slope_{rh}"] = float("nan")
            continue
        g, p = np.array(pts).T
        r[f"bias_{rh}"], r[f"slope_{rh}"] = float((p - g).mean()), float(np.polyfit(g, p, 1)[0])
    return r


def paired(A, arm_a, B, arm_b, subs, keys):
    """B(arm_b) - A(arm_a) per subject."""
    res = {}
    for k in keys:
        a, b = per_subject(A, arm_a, k, subs), per_subject(B, arm_b, k, subs)
        common = sorted(set(a) & set(b))
        d = np.array([b[s] - a[s] for s in common])
        lower = KEYS[k][1]
        if not len(d):
            res[k] = dict(n=0, n_ctrl=len(a), n_arm=len(b), mean=float("nan"), median=float("nan"),
                          ci=[float("nan")] * 2, frac_better=None)
            continue
        better = None if lower is None else float(((d < 0) if lower else (d > 0)).mean())
        res[k] = dict(n=len(d), n_ctrl=len(a), n_arm=len(b), mean=float(d.mean()), median=float(np.median(d)),
                      ci=boot(d), frac_better=better)
    return res


def part_strata(A, B, arm, subs):
    """Per-target B - A heart PSNR, motion PSNR and LV error (% of GT range), by cycle part; boot over subjects."""
    res = {}
    for name, sel in PARTS:
        dp, dm, dl = [], [], []
        for s in subs:
            pp, mm, ll = [], [], []
            for rh in RH:
                ra, rb = A.get((s, rh)), B.get((s, rh))
                if ra is None or rb is None or ra.get(arm) is None or rb.get(arm) is None:
                    continue
                k = sel(ra["part_phi"]) & np.isfinite(rb[arm]["psnr_t"] - ra[arm]["psnr_t"])
                pp += list((rb[arm]["psnr_t"] - ra[arm]["psnr_t"])[k])
                mm += list((rb[arm]["mpsnr_t"] - ra[arm]["mpsnr_t"])[k])
                ll += list((rb[arm]["lverr_t"] - ra[arm]["lverr_t"])[k])
            if pp:
                dp.append(np.mean(pp)); dm.append(np.mean(mm)); dl.append(np.nanmean(ll))
        res[name] = {"n_subj": len(dp),
                     **{key: dict(mean=float(np.mean(x)), ci=boot(x)) for key, x in
                        (("psnr", dp), ("mpsnr", dm), ("lverr_pp", dl))}}
    return res


def rule(p_matched, p_sweep, s_ctrl, s_arm, n_subj, has_sweep):
    """docs/145 §6 items 1-4 (paired P - R; |EF bias| and slope from pooled summaries). A subject the arm cannot be
    scored on (LV seg vanished -> EF None, missing record) counts as a failure: every used key must have n == n_subj
    (`complete`), and an arm with a phi sweep must have the sweep scored for every subject."""
    pm = p_matched
    used = ("abs_edv_err", "abs_esv_err", "adef", "nmae", "psnr", "hole")
    if has_sweep and p_sweep is None:
        p_sweep = {"adef": {"mean": float("nan"), "n": 0}}
    ok = {
        "complete_matched": all(pm[k]["n"] == n_subj for k in used),
        "complete_sweep": None if not has_sweep else p_sweep["adef"]["n"] == n_subj,
        "1_edv": pm["abs_edv_err"]["mean"] <= 2.0, "1_esv": pm["abs_esv_err"]["mean"] <= 2.0,
        "2_bias": all(abs(s_arm[f"bias_{rh}"]) - abs(s_ctrl[f"bias_{rh}"]) <= 0.5 for rh in RH),
        "2_slope": all(abs(s_arm[f"slope_{rh}"] - s_ctrl[f"slope_{rh}"]) <= 0.05 for rh in RH),
        "2_adef_matched": pm["adef"]["mean"] <= 0.5,
        "2_adef_sweep": None if not has_sweep else bool(p_sweep["adef"]["mean"] <= 0.5),
        "3_nmae": pm["nmae"]["mean"] <= 0.5,
        "4_psnr": pm["psnr"]["mean"] >= -0.2, "4_holes": pm["hole"]["mean"] <= 0.0005}
    ok["PASS_1to4"] = all(v for v in ok.values() if v is not None)
    return ok


def counterfactual(c):
    """Does P's EF follow the inputs or phi? (latent/eval_phase_static.py; unit = (subject, rhythm) record.)
    x60: EF from the partner's 60-frame inputs at this subject's phi -> compared with the partner's and this
    subject's GT EF. q60s (no motion in the inputs) vs q60 (the real inputs, eval_vote_full's sweep): swept EF."""
    out = {}
    xs = [(r["x60"]["ef"], r["ef_gt"], c[(r["partner"], rh)]["ef_gt"]) for (s, rh), r in sorted(c.items())
          if r.get("x60") is not None and (r["partner"], rh) in c]
    if xs:
        ef_all, own_all, par_all = np.array(xs).T
        # mirrored-rank partners in mid-ranks often sit within a few EF points -> also the pairs > 10 pp apart
        for key, m in (("x60", np.ones(len(ef_all), bool)), ("x60_gap10", np.abs(own_all - par_all) > 10)):
            ef, own, par = ef_all[m], own_all[m], par_all[m]
            if len(ef) < 4:
                continue
            out[key] = dict(n=len(ef), r_partner=float(np.corrcoef(ef, par)[0, 1]),
                            r_own=float(np.corrcoef(ef, own)[0, 1]),
                            mae_partner=float(np.abs(ef - par).mean()), mae_own=float(np.abs(ef - own).mean()),
                            frac_closer_partner=float((np.abs(ef - par) < np.abs(ef - own)).mean()),
                            slope_on_partner_and_own=np.linalg.lstsq(np.c_[par, own, np.ones_like(par)], ef,
                                                                     rcond=None)[0][:2].tolist())
    for arm in ("q60", "q60s"):
        # q60 restricted to the records that have q60s, so the two rows describe the same records
        v = [(r[arm]["ef"], r["ef_gt"]) for r in c.values() if r.get(arm) is not None and r.get("q60s") is not None]
        if v:
            ef, gt = np.array(v).T
            out[arm] = dict(n=len(ef), ef_mean=float(ef.mean()), ef_gt_mean=float(gt.mean()),
                            r_gt=float(np.corrcoef(ef, gt)[0, 1]), mae=float(np.abs(ef - gt).mean()))
    n_none = {arm: sum(1 for r in c.values() if arm in r and r[arm] is None) for arm in ("q60s", "x60")}
    if out:
        out["n_unscorable"] = n_none
    return out


def compare(a):
    cells = {n: load_arm(n, d, a.cache) for n, d in a.arms.items()}
    ctrl = cells[a.control]
    subs_all = sorted({s for (s, _) in ctrl})
    for n, c in cells.items():
        missing = [s for s in subs_all if any((s, rh) not in c for rh in RH)]
        print(f"{n}: {len({s for (s, _) in c})} subjects, missing vs control {len(missing)}")
    flagged = {s for (s, rh), r in ctrl.items() if r["flagged"]}
    terc = np.percentile([np.mean([ctrl[(s, rh)]["ef_gt"] for rh in RH]) for s in subs_all], [100 / 3, 200 / 3])
    efg = {s: np.mean([ctrl[(s, rh)]["ef_gt"] for rh in RH]) for s in subs_all}
    groups = {"all": subs_all, "unflagged": [s for s in subs_all if s not in flagged],
              "ef_low": [s for s in subs_all if efg[s] < terc[0]],
              "ef_mid": [s for s in subs_all if terc[0] <= efg[s] < terc[1]],
              "ef_high": [s for s in subs_all if efg[s] >= terc[1]],
              **{f"src_{src}": [s for s in subs_all if ctrl[(s, RH[0])]["source"] == src]
                 for src in sorted({r["source"] for r in ctrl.values()})}}
    res = {"arms": a.arms, "control": a.control, "n_subjects": len(subs_all), "flagged": sorted(flagged),
           "ef_tertiles": terc.tolist(), "summary": {}, "paired": {}, "parts": {}, "rule": {}}
    for n, c in cells.items():
        res["summary"][n] = {arm: summary(c, arm, subs_all) for arm in ARMS + ("q60", "q60s")
                             if any(r.get(arm) is not None for r in c.values())}
    for n, c in cells.items():
        if n == a.control:
            continue
        res["paired"][n], res["parts"][n] = {}, {}
        for g, subs in groups.items():
            res["paired"][n][g] = {arm: paired(ctrl, arm, c, arm, subs, list(KEYS)) for arm in ARMS}
            if any("q60" in r for r in c.values()):
                res["paired"][n][g]["q60_vs_ctrl_m60"] = paired(ctrl, "m60", c, "q60", subs, list(SWEEP_KEYS))
        res["parts"][n] = {arm: part_strata(ctrl, c, arm, subs_all) for arm in ARMS}
        pm = res["paired"][n]["all"]["m60"]
        ps = res["paired"][n]["all"].get("q60_vs_ctrl_m60")
        res["rule"][n] = rule(pm, ps, res["summary"][a.control]["m60"], res["summary"][n]["m60"], len(subs_all),
                              any("q60" in r for r in c.values()))
        cf = counterfactual(c)
        if cf:
            res.setdefault("counterfactual", {})[n] = cf
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"rule": res["rule"], "n_subjects": res["n_subjects"], "flagged": len(flagged)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["motion", "compare"])
    ap.add_argument("--arm", action="append", required=True, help="NAME=DIR (an eval_vote_full --out dir)")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--control", default="R_rerun")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.arms = dict(x.split("=", 1) for x in a.arm)
    motion(a) if a.cmd == "motion" else compare(a)


if __name__ == "__main__":
    main()
