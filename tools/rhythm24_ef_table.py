#!/usr/bin/env python
"""EF / Dice comparison table for a rhythm arm (docs/115), from the per-(method, cohort) ef_dice score
jsons that sbatch/rhythm24_seg.sh writes to evaluation/metric_results/test/<src>_<arm>/ef/.

Reports per method: n, EF MAE / bias / slope / r (predicted vs GT EF), EDV/ESV MAE, LV + MYO Dice,
then each VGGT arm PAIRED against fetal_cmr_4d on the subjects both scored (|EF err|, Wilcoxon),
and a per-source breakdown of the paired contrast.

Usage:  python tools/rhythm24_ef_table.py af24 [--json temp/rhythm24_ef/af24_summary.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import linregress, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))
import paths  # noqa: E402
REF = "fetal_cmr_4d"


def short(m):
    return m.replace("vggt_final518_", "").replace("_ep300", "").replace("fetal_cmr_4d", "fetal")


def load(arm, ef="ef"):
    D = {}
    # evaluation/metric_results/test/<src>_<arm>/<ef>/<method>.json (rhythm24_seg.sh since 2026-09-23;
    # older runs wrote temp/rhythm24_ef/<arm>/<method>__<cohort>.json). ef = Task114, ef_cinema_acdc = CineMA.
    for f in sorted(glob.glob(os.path.join(ROOT, "evaluation", "metric_results", "test", f"*_{arm}", ef, "*.json"))):
        m = os.path.basename(f)[:-5]
        for s in json.load(open(f))["per_subject"]:
            # Keep a subject whose EF is undefined (ef_dice: the LV vanished in >= 1 frame, so ESV
            # and EF are None). Its EDV and Dice ARE defined and are part of the method's record --
            # dropping it here would quietly remove the method's worst cases from every column.
            if s.get("ef_gt") is None or s.get("edv_breath") is None or s["subject"] in paths.qc_excluded():
                continue                                           # score jsons made before v4 hold v3's 163
            D.setdefault(m, {})[(s["cohort"], s["subject"])] = s
    return D


def fill_undefined_ef(D, arm):
    """Fill ef_breath / esv_breath where ef_dice left them None, from masks saved on GPFS.

    ef_dice keeps only scalars and the campaign's masks were node-local, so the per-frame LV curve of
    an EF-undefined subject has to come from tools/render_lv_vanish_gif.py's saved re-segmentation
    (scratch/eval/_rhythm24_segs/<arm>/lv_vanish/<subject>/seg -- the same ef_dice crop and the same
    nnU-Net 3d_fullres). EDV and ESV are BOTH taken from those masks so the EF is self-consistent;
    the saved-mask EDV is returned next to the campaign's so the two passes can be seen to agree.
    A subject with no saved masks stays undefined (and is reported by the caller as missing).
    """
    import nibabel as nib
    done = []
    for m, subs in D.items():
        for (cohort, subj), s in subs.items():
            if s.get("ef_breath") is not None:
                continue
            fs = sorted(glob.glob(os.path.join(ROOT, "scratch", "eval", "_rhythm24_segs", arm, "lv_vanish", subj,
                                               "seg", f"{cohort}__s000__{m}__t*.nii.gz")))
            if not fs:
                continue
            ml = np.prod(nib.load(fs[0]).header.get_zooms()[:3]) / 1000.0
            curve = np.array([(np.asarray(nib.load(f).dataobj) == 1).sum() for f in fs], float) * ml
            seen = curve[curve > 0]                       # skip frames with no LV anywhere in the volume
            if seen.size < 2:
                continue
            edv, esv = float(seen.max()), float(seen.min())
            edv_json = s["edv_breath"]
            s.update(ef_breath=100.0 * (edv - esv) / edv, esv_breath=esv, ef_filled=True)
            done.append((m, subj, s["ef_breath"], edv, edv_json, int((curve == 0).sum())))
    return done


def image_metrics(arm):
    """method -> mean unit-peak PSNR / SSIM / NCC over every scored subject of the arm's 5 cohorts."""
    out = {}
    for f in glob.glob(os.path.join(ROOT, "scratch", "eval", f"*_{arm}", "out", "*", "*", "metrics.json")):
        if f.split("/")[-3] in paths.qc_excluded():                  # <cohort>/out/<subject>/<method>/metrics.json
            continue
        j = json.load(open(f))
        if "breath_psnr_unit_peak_mean" in j:
            out.setdefault(f.split("/")[-2], []).append(
                (j["breath_psnr_unit_peak_mean"], j["breath_ssim_mean"], j["breath_ncc_mean"]))
    return {m: dict(zip(("psnr", "ssim", "ncc"), np.mean(v, axis=0).tolist()), n_img=len(v))
            for m, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--json", default=None)
    ap.add_argument("--ef", default="ef_cinema_acdc", help="ef_cinema_acdc (docs/147 §16) | ef (Task114, older)")
    a = ap.parse_args()
    D = load(a.arm, a.ef)
    n_all = max(len(v) for v in D.values())
    # A method another campaign is still scoring into this folder is listed but flagged: its row
    # covers fewer subjects and is not comparable.
    partial = {m: len(v) for m, v in D.items() if len(v) < n_all}
    if partial:
        print(f"PARTIAL (not yet scored on every cohort, NOT comparable): {partial}")
    # EF RULE (agreed 2026-09-21): end-systole is the smallest LV volume over the frames in which the
    # segmenter FOUND an LV; a frame with no LV anywhere in the volume is skipped. An empty mask is a
    # segmenter miss, not a zero-volume ventricle -- counting it makes ESV = 0 and EF = 100 %, which is
    # why ef_dice leaves EF undefined there. Same rule for every method; every subject is kept.
    # The saved lv_vanish masks are Task114: never fill a CineMA table from them (mixed segmenters).
    filled = fill_undefined_ef(D, a.arm) if a.ef == "ef" else []
    for m, subj, ef, edv_saved, edv_json, skipped in filled:
        print(f"EF filled from saved masks: {short(m):9} {subj:22} EF={ef:5.1f}  frames skipped={skipped}  "
              f"EDV check: saved-mask {edv_saved:.1f} mL vs campaign {edv_json:.1f} mL")
    methods = [REF] + sorted(m for m in D if m != REF)
    out = {"arm": a.arm, "methods": {}, "paired_vs_fetal": {}}

    img = image_metrics(a.arm)
    rp = os.path.join(ROOT, "temp", "rhythm24_ef", f"{a.arm}_resp_epe.json")     # evaluation/src/analysis/motion_epe/vggt.py
    resp = json.load(open(rp)) if os.path.exists(rp) else {}
    print(f"=== {a.arm} ===   (motion EPE = breathing through-plane EPE vs the TRUE frame-wise shift; "
          f"VGGT only -- Fetal predicts no per-slice shift)")
    print(f"{'method':10}{'n':>5}{'PSNR':>7}{'SSIM':>7}{'NCC':>7}{'EF MAE':>8}{'bias':>8}{'r':>6}{'EDV MAE':>9}"
          f"{'ESV MAE':>9}{'SV MAE':>8}{'curve%':>8}{'DiceLV ED/ES':>15}{'DiceMYO ED/ES':>15}{'motionEPE mm':>14}")
    for m in methods:
        v = list(D.get(m, {}).values())
        if not v:
            continue
        e = [s for s in v if s.get("ef_breath") is not None]      # EF/ESV: only where they are defined
        g = np.array([s["ef_gt"] for s in e]); p = np.array([s["ef_breath"] for s in e])
        lr = linregress(g, p)
        mean = lambda k: float(np.nanmean([np.nan if s.get(k) is None else s[k] for s in v]))   # noqa: E731
        r = {"n": len(v), "n_ef": len(e), "ef_mae": float(np.abs(p - g).mean()), "ef_bias": float((p - g).mean()),
             "slope": float(lr.slope), "r": float(lr.rvalue), "pred_ef_mean": float(p.mean()),
             "gt_ef_mean": float(g.mean()),
             "edv_mae": float(np.mean([abs(s["edv_breath"] - s["edv_gt"]) for s in v])),
             "esv_mae": float(np.mean([abs(s["esv_breath"] - s["esv_gt"]) for s in e])),
             # SV from EDV/ESV here (not ef_dice's sv_*) so it follows the filled-ESV rule above
             "sv_mae": float(np.mean([abs((s["edv_breath"] - s["esv_breath"]) - (s["edv_gt"] - s["esv_gt"]))
                                      for s in e])),
             # per-frame LV curve error, % of GT EDV (ef_dice >= 45a72fa; nan on older jsons)
             "lv_curve_nmae": mean("lv_curve_nmae_breath") if any("lv_curve_nmae_breath" in s for s in v)
             else float("nan"),
             "dice_lv_ed": mean("dice_breath_LV_ED"), "dice_lv_es": mean("dice_breath_LV_ES"),
             "dice_myo_ed": mean("dice_breath_MYO_ED"), "dice_myo_es": mean("dice_breath_MYO_ES")}
        r.update(img.get(m, {}))
        r["motion_epe_mm"] = resp.get(m, {}).get("epe")
        out["methods"][m] = r
        epe = f"{r['motion_epe_mm']:14.2f}" if r["motion_epe_mm"] is not None else f"{'n/a':>14}"
        print(f"{short(m):10}{r['n']:5d}{r.get('psnr', float('nan')):7.2f}{r.get('ssim', float('nan')):7.3f}"
              f"{r.get('ncc', float('nan')):7.3f}{r['ef_mae']:8.2f}{r['ef_bias']:+8.2f}{r['r']:6.2f}"
              f"{r['edv_mae']:9.1f}{r['esv_mae']:9.1f}{r['sv_mae']:8.1f}{r['lv_curve_nmae']:8.2f}"
              f"{r['dice_lv_ed']:9.3f}/{r['dice_lv_es']:.3f}{r['dice_myo_ed']:9.3f}/{r['dice_myo_es']:.3f}{epe}")

    F = D.get(REF, {})
    print(f"\npaired vs {short(REF)} -- |EF err| (pp), subjects both methods scored:")
    for m in methods[1:]:
        k = [x for x in D[m] if x in F and F[x].get("ef_breath") is not None and D[m][x].get("ef_breath") is not None]
        if not k:
            continue
        ef = np.array([abs(F[x]["ef_breath"] - F[x]["ef_gt"]) for x in k])
        ev = np.array([abs(D[m][x]["ef_breath"] - D[m][x]["ef_gt"]) for x in k])
        d = ev - ef
        res = {"n": len(k), "fetal": float(ef.mean()), "vggt": float(ev.mean()), "diff": float(d.mean()),
               "p_wilcoxon": float(wilcoxon(d).pvalue), "vggt_better": int((d < 0).sum()), "per_source": {}}
        print(f"  {short(m):9} n={len(k):3}  fetal {ef.mean():6.2f} | vggt {ev.mean():6.2f} | "
              f"vggt-fetal {d.mean():+6.2f}  (p={res['p_wilcoxon']:.2e}; VGGT better in {res['vggt_better']}/{len(k)})")
        for src in sorted({x[0] for x in k}):
            i = [j for j, x in enumerate(k) if x[0] == src]
            res["per_source"][src] = {"n": len(i), "fetal": float(ef[i].mean()), "vggt": float(ev[i].mean())}
            print(f"      {src:16} n={len(i):3}  fetal {ef[i].mean():6.2f} | vggt {ev[i].mean():6.2f}")
        out["paired_vs_fetal"][m] = res
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
