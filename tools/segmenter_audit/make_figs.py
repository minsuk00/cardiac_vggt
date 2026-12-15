"""Figures for the segmenter audit (docs/147) -> scratch/eval/_segmenter_audit/figs/*.png.
Every figure is also embedded (base64) into the self-contained HTML by make_report.py.

Usage (svr env): python tools/segmenter_audit/make_figs.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
VOL = "/home/minsukc/vggt/evaluation/volumes"
FIG = f"{ROOT}/figs"
SEGS = {"Task114": "seg_task114_3d_fullres", "CineMA-mnms": "seg_cinema_mnms_s0",
        "CineMA-acdc": "seg_cinema_acdc_s0"}
SEG_COL = {"Task114": "#4C72B0", "CineMA-mnms": "#DD8452", "CineMA-acdc": "#55A868"}
COND_ORDER = ["gtfull", "gtroi", "blurip1", "blurip2", "blurip3", "blurtp1", "blurtp2",
              "rec_gt", "rec_vggt_final518_diff1000_ep300", "rec_fetal_cmr_4d", "rec_svrtk3d_scatter"]
COND_LABEL = {"gtfull": "GT full FOV", "gtroi": "GT x ROI (eval)", "blurip1": "blur xy σ1.4mm",
              "blurip2": "blur xy σ2.8mm", "blurip3": "blur xy σ4.2mm", "blurtp1": "blur z σ0.5sl",
              "blurtp2": "blur z σ1sl", "rec_gt": "GT cine 12ph (eval)", "rec_vggt_final518_diff1000_ep300": "VGGT recon",
              "rec_fetal_cmr_4d": "Fetal CMR 4D recon", "rec_svrtk3d_scatter": "SVRTK recon"}
LV, MYO, RV = 1, 2, 3
COL = {LV: (0.2, 0.9, 0.2), MYO: (1.0, 0.8, 0.1), RV: (0.3, 0.5, 1.0)}


def arr(p):
    return np.asarray(nib.load(p).dataobj)


def ov(ax, img, lab, title=""):
    ax.imshow(img.T, cmap="gray", vmin=0, vmax=1, origin="lower")
    if lab is not None:
        rgba = np.zeros(lab.T.shape + (4,))
        for L, c in COL.items():
            e = lab.T == L
            rgba[e, :3], rgba[e, 3] = c, 0.45
        ax.imshow(rgba, origin="lower")
    ax.set_title(title, fontsize=6)
    ax.axis("off")


def crop_of(lab_or_roi, pad=12):
    ys, xs = np.nonzero((lab_or_roi > 0).any(axis=2))
    return slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad)


def fig_mae_bars(s):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    conds = [c for c in COND_ORDER if c in s.cond.unique()]
    segs = [g for g in SEGS if g in s.segmenter.unique()]
    w = 0.8 / len(segs)
    for ax, k in zip(axes, ("lv", "rv")):
        for i, seg in enumerate(segs):
            g = s[s.segmenter == seg].set_index("cond").reindex(conds)
            x = np.arange(len(conds)) + i * w
            m = g[f"{k}_ef_mae_pen"]
            err = np.vstack([m - g[f"{k}_ef_mae_pen_lo"], g[f"{k}_ef_mae_pen_hi"] - m])
            ax.bar(x, m, w, yerr=err, color=SEG_COL[seg], label=seg, capsize=2)
            ax.scatter(x, g[f"{k}_ef_medae"], marker="_", s=60, c="k", zorder=3)
        ax.set_xticks(np.arange(len(conds)) + w * (len(segs) - 1) / 2)
        ax.set_xticklabels([COND_LABEL[c] for c in conds], rotation=40, ha="right", fontsize=7)
        ax.set_ylabel(f"{k.upper()} EF |error| vs expert (pp)")
        ax.set_title(f"{k.upper()} EF error vs expert (bar: failure-penalised mean, 95% CI; black tick: median)", fontsize=9)
        ax.axvline(6.6, color="0.6", ls=":")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/ef_mae_bars.png", dpi=130)
    plt.close(fig)


def fig_scatter(df):
    conds = ["gtroi", "rec_gt", "rec_vggt_final518_diff1000_ep300", "rec_svrtk3d_scatter"]
    segs = [g for g in SEGS if g in df.segmenter.unique()]
    fig, axes = plt.subplots(len(segs), len(conds), figsize=(3.1 * len(conds), 3.0 * len(segs)), squeeze=False)
    for i, seg in enumerate(segs):
        for j, c in enumerate(conds):
            ax = axes[i, j]
            g = df[(df.segmenter == seg) & (df.cond == c)]
            ax.scatter(g.lv_ef_exp, g.lv_ef, s=10, c=np.where(g.source == "ACDC", "#C44E52", "#4C72B0"))
            ax.plot([0, 90], [0, 90], "--", c="0.6", lw=1)
            e = (g.lv_ef - g.lv_ef_exp)
            ax.set_title(f"{seg} | {COND_LABEL[c]}\nMAE {e.abs().mean():.1f}  bias {e.mean():+.1f} pp", fontsize=7)
            ax.set_xlim(0, 90); ax.set_ylim(0, 90)
            ax.set_xlabel("expert LV EF", fontsize=7); ax.set_ylabel("segmenter LV EF", fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(f"{FIG}/ef_scatter.png", dpi=120)
    plt.close(fig)


def fig_blur_curve(s):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ip = ["gtroi", "blurip1", "blurip2", "blurip3"]
    tp = ["gtroi", "blurtp1", "blurtp2"]
    for seg in [g for g in SEGS if g in s.segmenter.unique()]:
        g = s[s.segmenter == seg].set_index("cond")
        axes[0].plot([0, 1.4, 2.8, 4.2], g.loc[ip, "lv_ef_mae"], "o-", c=SEG_COL[seg], label=seg)
        axes[1].plot([0, 0.5, 1.0], g.loc[tp, "lv_ef_mae"], "o-", c=SEG_COL[seg], label=seg)
        axes[2].plot([0, 1.4, 2.8, 4.2], g.loc[ip, "lv_esv_bias_pct"], "o-", c=SEG_COL[seg], label=seg)
    axes[0].set_xlabel("in-plane blur σ (mm)"); axes[0].set_ylabel("LV EF |err| (pp)")
    axes[1].set_xlabel("through-plane blur σ (slices)"); axes[1].set_ylabel("LV EF |err| (pp)")
    axes[2].set_xlabel("in-plane blur σ (mm)"); axes[2].set_ylabel("LV ESV bias (%)"); axes[2].axhline(0, c="0.6")
    for a in axes:
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/blur_curves.png", dpi=130)
    plt.close(fig)


def fig_subject(df, sid, tag):
    """Rows: expert, each segmenter on GT x ROI; ED + ES; ALL z planes. Plus full-vs-ROI inputs."""
    segs = [g for g in SEGS if os.path.isdir(f"{ROOT}/{SEGS[g]}")]
    lab = {fr: arr(f"{ROOT}/aligned/{sid}/lab_{fr}.nii.gz") for fr in ("ED", "ES")}
    D = lab["ED"].shape[2]
    roi = arr(f"{ROOT}/inputs/gtroi__{sid}__ED_0000.nii.gz")
    sl = crop_of(arr(f"{VOL}/{'acdc' if sid.startswith('ACDC') else 'mnms'}/out/{sid}/mask_heart_pad10.nii.gz"), 4)
    rows = [("input full FOV", "gtfull", None), ("input x ROI", "gtroi", None), ("expert", "gtroi", "expert")] + \
           [(s, "gtroi", s) for s in segs]
    fig, axes = plt.subplots(2 * len(rows), D, figsize=(1.15 * D, 1.2 * 2 * len(rows)), squeeze=False)
    for fi, fr in enumerate(("ED", "ES")):
        for ri, (name, cond, seg) in enumerate(rows):
            img = arr(f"{ROOT}/inputs/{cond}__{sid}__{fr}_0000.nii.gz")
            if seg is None:
                L = None
            elif seg == "expert":
                L = lab[fr]
            else:
                L = arr(f"{ROOT}/{SEGS[seg]}/{cond}__{sid}__{fr}.nii.gz")
            for z in range(D):
                ov(axes[fi * len(rows) + ri, z], img[sl[0], sl[1], z], None if L is None else L[sl[0], sl[1], z],
                   f"{fr} {name} z{z}" if z == 0 else f"z{z}")
    e = df[(df.id == sid) & (df.cond == "gtroi")].set_index("segmenter")
    txt = "  |  ".join(f"{s}: LV EF {e.loc[s, 'lv_ef']:.1f} (expert {e.loc[s, 'lv_ef_exp']:.1f})" for s in e.index)
    fig.suptitle(f"{tag}: {sid}   {txt}", fontsize=7)
    fig.tight_layout()
    p = f"{FIG}/subject_{tag}_{sid}.png"
    fig.savefig(p, dpi=95)
    plt.close(fig)
    return p


def fig_blur_levels(sid):
    conds = ["gtroi", "blurip1", "blurip2", "blurip3", "blurtp1", "blurtp2"]
    segs = [g for g in SEGS if os.path.isdir(f"{ROOT}/{SEGS[g]}")]
    lab = arr(f"{ROOT}/aligned/{sid}/lab_ED.nii.gz")
    z = int(np.argmax((lab == LV).sum((0, 1))))
    sl = crop_of(lab, 15)
    fig, axes = plt.subplots(1 + len(segs), len(conds), figsize=(1.9 * len(conds), 2.0 * (1 + len(segs))), squeeze=False)
    for j, c in enumerate(conds):
        img = arr(f"{ROOT}/inputs/{c}__{sid}__ED_0000.nii.gz")
        ov(axes[0, j], img[sl[0], sl[1], z], lab[sl[0], sl[1], z], f"{COND_LABEL[c]}\nexpert")
        for i, s in enumerate(segs):
            L = arr(f"{ROOT}/{SEGS[s]}/{c}__{sid}__ED.nii.gz")
            ov(axes[1 + i, j], img[sl[0], sl[1], z], L[sl[0], sl[1], z], s)
    fig.suptitle(f"Blur levels, {sid} ED, largest-LV plane z{z}", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/blur_levels_{sid}.png", dpi=110)
    plt.close(fig)


def fig_recon(sid, es_j):
    arms = ["gt", "vggt_final518_diff1000_ep300", "fetal_cmr_4d", "svrtk3d_scatter"]
    segs = [g for g in SEGS if os.path.isdir(f"{ROOT}/{SEGS[g]}")]
    lab = arr(f"{ROOT}/aligned/{sid}/lab_ED.nii.gz")
    D = lab.shape[2]
    zs = sorted(set(np.linspace(0, D - 1, min(D, 6)).round().astype(int)))
    sl = crop_of(lab, 15)
    frames = [("ED", 0)] + ([("ES", es_j)] if es_j is not None else [])
    nrow = len(frames) * len(arms)
    fig, axes = plt.subplots(nrow, len(zs) * len(segs), figsize=(0.95 * len(zs) * len(segs), 1.05 * nrow), squeeze=False)
    for fi, (fr, t) in enumerate(frames):
        for ai, a in enumerate(arms):
            img = arr(f"{ROOT}/inputs/rec_{a}__{sid}__t{t:02d}_0000.nii.gz")
            for si, s in enumerate(segs):
                L = arr(f"{ROOT}/{SEGS[s]}/rec_{a}__{sid}__t{t:02d}.nii.gz")
                for zi, z in enumerate(zs):
                    ov(axes[fi * len(arms) + ai, si * len(zs) + zi], img[sl[0], sl[1], z], L[sl[0], sl[1], z],
                       f"{fr} {COND_LABEL['rec_' + a]} | {s} z{z}" if zi == 0 else f"z{z}")
    fig.suptitle(f"Recon overlays {sid} (columns: segmenter x z-plane spanning apex..base)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/recon_{sid}.png", dpi=90)
    plt.close(fig)


def fig_failure(r):
    """One near-empty failure case: the input + the segmentation on every z plane."""
    cond, sid, fr = r.cond, r.id, r.frame
    seg = SEGS[r.segmenter]
    img = arr(f"{ROOT}/inputs/{cond}__{sid}__{fr}_0000.nii.gz")
    L = arr(f"{ROOT}/{seg}/{cond}__{sid}__{fr}.nii.gz")
    D = img.shape[2]
    sl = crop_of(arr(f"{ROOT}/aligned/{sid}/lab_ED.nii.gz"), 20)
    fig, axes = plt.subplots(1, D, figsize=(1.1 * D, 1.4), squeeze=False)
    for z in range(D):
        ov(axes[0, z], img[sl[0], sl[1], z], L[sl[0], sl[1], z], f"z{z}")
    fig.suptitle(f"{r.segmenter} | {cond} | {sid} {fr}", fontsize=7)
    fig.tight_layout()
    p = f"{FIG}/fail_{r.segmenter}_{cond}_{sid}_{fr}.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    return p


def main():
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(f"{ROOT}/results/per_case.csv")
    df = df[df.id != "MNMs_C2J0K3"]   # training-set overlap; excluded from every statistic (score.EXCLUDE)
    s = pd.read_csv(f"{ROOT}/results/summary.csv")
    subs = pd.read_csv(f"{ROOT}/aligned_subjects.csv").set_index("id")
    fig_mae_bars(s)
    fig_scatter(df)
    fig_blur_curve(s)
    # best / median / worst by Task114 |LV EF err| on the eval-protocol GT input
    g = df[(df.segmenter == "Task114") & (df.cond == "gtroi")].assign(e=lambda x: (x.lv_ef - x.lv_ef_exp).abs())
    g = g.sort_values("e")
    picks = {"best": g.id.iloc[0], "median": g.id.iloc[len(g) // 2], "worst": g.id.iloc[-1]}
    for tag, sid in picks.items():
        fig_subject(df, sid, tag)
        fig_recon(sid, None if not subs.loc[sid, "es_on_grid"] else int(subs.loc[sid, "es_j"]))
    fig_blur_levels(picks["median"])
    pd.Series(picks).to_csv(f"{FIG}/picks.csv")
    # every near-empty failure on the GT conditions (per frame)
    fails = []
    for _, r in df.iterrows():
        if r.cond.startswith("rec_"):
            for n, k in (("LV", "lv"), ("RV", "rv")):
                if bool(r.get(f"near_empty_{n}_any", False)):
                    t = int(np.argmin(np.array(eval(r[f"{k}_curve"]))))
                    fails.append({"segmenter": r.segmenter, "cond": r.cond, "id": r.id, "frame": f"t{t:02d}", "struct": n})
        else:
            for fr in ("ED", "ES"):
                for n in ("LV", "RV"):
                    if bool(r.get(f"near_empty_{n}_{fr}", False)):
                        fails.append({"segmenter": r.segmenter, "cond": r.cond, "id": r.id, "frame": fr, "struct": n})
    fl = pd.DataFrame(fails).drop_duplicates(["segmenter", "cond", "id", "frame"]) if fails else pd.DataFrame()
    fl.to_csv(f"{FIG}/failures.csv", index=False)
    for _, r in fl.iterrows():
        fig_failure(r)
    print(f"picks {picks}; {len(fl)} near-empty GT-condition failures rendered")


if __name__ == "__main__":
    main()
