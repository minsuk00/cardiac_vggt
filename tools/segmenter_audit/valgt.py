"""docs/147 §14: CineMA-acdc on the 90 VAL GT cines (12 native phases) — scoring + visual-QC figures.

    python tools/segmenter_audit/valgt.py score
        -> results/valgt_volumes.csv            per subject x phase: LV/MYO/RV mL under CineMA and Task114
           results/valgt_cardiac_phase_cinema.csv   cardiac_phase.csv schema (+ RV columns), CineMA-derived;
                                                    seg_flag = "ok" until the QC list is applied
        Also asserts that Task114 ED/ES/EDV/ESV recomputed from the on-disk `heart_seg.nii.gz` reproduce
        scratch/data/whs/cardiac_phase.csv (same inputs, same rule) — nothing there is modified.
    python tools/segmenter_audit/valgt.py render {cinema|task114} [--procs N] [ids...]
        -> figs/valgt_qc_{seg}/<id>.png   (same layout as render_gt_qc_subj.py)

CineMA masks: seg_cinema_acdc_s0_valgt/<task>/<id>__tXX.nii.gz (run_cinema.py --set valgt).
Task114 masks: the sibling 4D `heart_seg.nii.gz` (read only). Labels: LV=1, MYO=2, RV=3 for both.
ED = argmax LV, ES = argmin LV (the rule compute_cardiac_phase.py uses for every non-raw-ACDC source).
"""
import argparse
import os
import sys
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd

REPO = "/home/minsukc/vggt"
ROOT = f"{REPO}/scratch/eval/_segmenter_audit"
RES = f"{ROOT}/results"
CINEMA = f"{ROOT}/seg_cinema_acdc_s0_valgt"
REF = f"{REPO}/scratch/data/whs/cardiac_phase.csv"
sys.path.insert(0, f"{REPO}/tools/nnunet_mnms_eval")
from compute_cardiac_phase import unimodality, MONO_OK  # noqa: E402

LAB = {"lv": 1, "myo": 2, "rv": 3}
COL = {1: "r", 2: "y", 3: "c"}
NAME = {"cinema": "CineMA-acdc", "task114": "Task114"}


def man():
    m = pd.read_csv(f"{ROOT}/inputs_valgt_manifest.csv")
    assert len(m) == 1080 and m.id.nunique() == 90
    return m


def seg_of(seg, r, cache):
    """(X,Y,Z) label map of one phase."""
    if seg == "cinema":
        return np.asarray(nib.load(f"{CINEMA}/{r.task}/{r.case}.nii.gz").dataobj)
    p = os.path.join(os.path.dirname(r.roi), "heart_seg.nii.gz")
    if p not in cache:
        cache.clear()
        cache[p] = np.asarray(nib.load(p).dataobj)
    return cache[p][..., r.t]


def score():
    m = man()
    rows, cache = [], {}
    for _, r in m.iterrows():
        vox = float(np.prod(nib.load(r.inp).header.get_zooms()[:3])) / 1000.0
        d = {"id": r.id, "task": r.task, "t": r.t}
        for seg in NAME:
            s = seg_of(seg, r, cache)
            for k, l in LAB.items():
                d[f"{NAME[seg]}|{k}_ml"] = float((s == l).sum()) * vox
        rows.append(d)
    v = pd.DataFrame(rows).sort_values(["id", "t"])
    v.to_csv(f"{RES}/valgt_volumes.csv", index=False)

    ref = pd.read_csv(REF).set_index("subject")
    out = []
    for sid, g in v.groupby("id"):
        rr = ref.loc[sid]
        # Task114 check: the on-disk heart_seg must reproduce the reference CSV
        lt = g["Task114|lv_ml"].to_numpy()
        _, ed_t, es_t = unimodality(lt)
        assert (ed_t, es_t) == (rr.ED, rr.ES) and abs(lt[ed_t] - rr.EDV_mL) < 0.02 and abs(lt[es_t] - rr.ESV_mL) < 0.02, sid
        lv, rv = g["CineMA-acdc|lv_ml"].to_numpy(), g["CineMA-acdc|rv_ml"].to_numpy()
        mono, ed, es = unimodality(lv)
        edv, esv = float(lv[ed]), float(lv[es])
        out.append(dict(unit=rr.unit, dataset=rr.dataset, regime=rr.regime, subject=sid, T=12, ED=ed, ES=es,
                        EDV_mL=round(edv, 2), ESV_mL=round(esv, 2),
                        EF_pct=round(100 * (edv - esv) / edv, 2) if edv > 0 else "",
                        curve_mono_frac=round(mono, 3), unimodal_ok=int(mono >= MONO_OK and edv > 0),
                        seg_flag="ok", source="cinema_acdc_3d", group=rr.group, vendor=rr.vendor, centre=rr.centre,
                        RV_EDV_mL=round(rv.max(), 2), RV_ESV_mL=round(rv.min(), 2),
                        RV_EF_pct=round(100 * (rv.max() - rv.min()) / rv.max(), 2) if rv.max() > 0 else "",
                        T114_ED=rr.ED, T114_ES=rr.ES, T114_EF_pct=rr.EF_pct))
    c = pd.DataFrame(out)
    c.to_csv(f"{RES}/valgt_cardiac_phase_cinema.csv", index=False)
    print(f"Task114 heart_seg reproduces {REF} for all {len(c)} val subjects")
    d = c.EF_pct.astype(float) - c.T114_EF_pct
    print(f"CineMA vs Task114 LV EF on val GT: mean diff {d.mean():+.2f} pp, mean |diff| {d.abs().mean():.2f}, "
          f"ED agree {np.mean(c.ED == c.T114_ED):.2f}, ES agree {np.mean(c.ES == c.T114_ES):.2f}")
    print(c[["EF_pct", "RV_EF_pct"]].astype(float).describe().round(1).to_string())


def render(job):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seg, sid, g, m = job
    col = NAME[seg]
    out = f"{ROOT}/figs/valgt_qc_{seg}/{sid}.png"
    lv, rv, ts = g[f"{col}|lv_ml"].to_numpy(), g[f"{col}|rv_ml"].to_numpy(), g.t.to_numpy()
    r0 = m.iloc[0]
    roi = np.asarray(nib.load(r0.roi).dataobj) > 0
    nz = np.nonzero(roi)
    x0, x1, y0, y1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
    zs = sorted(set(nz[2]))
    fig, ax = plt.subplots(3, len(zs), figsize=(2.0 * len(zs), 6.6), squeeze=False)
    cache = {}
    for ri, (lab, i) in enumerate((("ED", lv.argmax()), ("LV-ES", lv.argmin()), ("RV-ES", rv.argmin()))):
        t = int(ts[i])
        r = m[m.t == t].iloc[0]
        im = np.asarray(nib.load(r.inp).dataobj, float) * roi
        sg = seg_of(seg, r, cache)
        lo, hi = np.percentile(im[roi], [1, 99.5])
        for k, z in enumerate(zs):
            a = ax[ri, k]
            a.imshow(im[x0:x1, y0:y1, z].T, cmap="gray", vmin=lo, vmax=hi)
            for l, c in COL.items():
                mk = sg[x0:x1, y0:y1, z] == l
                if mk.any():
                    a.contour(mk.T, [0.5], colors=c, linewidths=0.9)
            a.set_xticks([]); a.set_yticks([])
            if ri == 0:
                a.set_title(f"z{z}", fontsize=8)
        ax[ri, 0].set_ylabel(f"{lab} t{t}\nLV {lv[i]:.0f} RV {rv[i]:.0f} mL", fontsize=8)
    efl = (lv.max() - lv.min()) / lv.max() * 100
    efr = (rv.max() - rv.min()) / rv.max() * 100 if rv.max() > 0 else float("nan")
    fig.suptitle(f"{sid} — {col} on VAL GT cine — EF LV {efl:.0f} / RV {efr:.0f} — LV red, MYO yellow, RV cyan",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["score", "render", "flag"])
    ap.add_argument("seg", nargs="?", choices=list(NAME))
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    if a.mode == "score":
        return score()
    if a.mode == "flag":   # apply the visual-QC list: seg_flag = "qc_fail" (ef_eval.py keeps only "ok")
        c = pd.read_csv(f"{RES}/valgt_cardiac_phase_cinema.csv")
        ex = set(pd.read_csv(f"{RES}/valgt_qc_exclude_cinema_acdc.csv").id)
        assert ex <= set(c.subject), ex - set(c.subject)
        c.loc[c.subject.isin(ex), "seg_flag"] = "qc_fail"
        c.to_csv(f"{RES}/valgt_cardiac_phase_cinema_qc.csv", index=False)
        return print(c.seg_flag.value_counts().to_dict())
    os.makedirs(f"{ROOT}/figs/valgt_qc_{a.seg}", exist_ok=True)
    m, v = man(), pd.read_csv(f"{RES}/valgt_volumes.csv")
    ids = a.ids or sorted(m.id.unique())
    jobs = [(a.seg, s, v[v.id == s].sort_values("t"), m[m.id == s]) for s in ids]
    with Pool(a.procs) as p:
        for s in p.imap_unordered(render, jobs):
            print(s, flush=True)
    print("rendered", len(jobs))


if __name__ == "__main__":
    main()
