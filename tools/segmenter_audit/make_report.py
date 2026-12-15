"""Self-contained HTML report for the segmenter audit (docs/147) -> _html/147_segmenter_audit.html.
All figures are base64-embedded; tables come from scratch/eval/_segmenter_audit/results/*.csv.
Prose sections (TL;DR/conclusions, verification log) are read from
scratch/eval/_segmenter_audit/report_{conclusions,verification}.html (written by hand after review).

Usage (svr env): python tools/segmenter_audit/make_report.py
"""
import base64
import glob
import html
import os

import pandas as pd

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
OUT = "/home/minsukc/vggt/_html/147_segmenter_audit.html"
FIG = f"{ROOT}/figs"
COND_LABEL = {"gtfull": "GT full FOV", "gtroi": "GT × ROI (eval crop)", "blurip1": "blur xy σ1.4 mm",
              "blurip2": "blur xy σ2.8 mm", "blurip3": "blur xy σ4.2 mm", "blurtp1": "blur z σ0.5 slice",
              "blurtp2": "blur z σ1 slice", "rec_gt": "GT cine, 12 phases (eval protocol)",
              "rec_vggt_final518_diff1000_ep300": "VGGT recon", "rec_fetal_cmr_4d": "Fetal CMR 4D recon",
              "rec_svrtk3d_scatter": "SVRTK recon"}
ORDER = list(COND_LABEL)


def img(path, width="100%"):
    b = base64.b64encode(open(path, "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width};max-width:100%" loading="lazy">'


def table(df, fmt=2):
    return df.to_html(index=False, float_format=lambda x: f"{x:.{fmt}f}", border=0, classes="t", na_rep="–")


def main():
    s = pd.read_csv(f"{ROOT}/results/summary.csv")
    s = s[s.cond.isin(ORDER)]
    s["order"] = s.cond.map(ORDER.index)
    s = s.sort_values(["order", "segmenter"])
    main_t = s.assign(condition=s.cond.map(COND_LABEL), **{
        "LV EF MAE [95% CI]": s.apply(lambda r: f"{r.lv_ef_mae:.1f} [{r.lv_ef_mae_lo:.1f}, {r.lv_ef_mae_hi:.1f}]", axis=1),
        "RV EF MAE [95% CI]": s.apply(lambda r: f"{r.rv_ef_mae:.1f} [{r.rv_ef_mae_lo:.1f}, {r.rv_ef_mae_hi:.1f}]", axis=1)})
    main_t = main_t[["condition", "segmenter", "lv_ef_n", "LV EF MAE [95% CI]", "lv_ef_medae", "lv_ef_bias",
                     "lv_ef_gt15", "lv_edv_bias_pct", "lv_esv_bias_pct", "RV EF MAE [95% CI]", "rv_ef_medae",
                     "dice_LV_ED", "dice_MYO_ED", "dice_RV_ED", "dice_LV_ES", "hd95_LV_ED", "n_near_empty_any"]]
    main_t.columns = ["condition", "segmenter", "n (LV EF defined)", "LV EF MAE [95% CI] (pp)", "LV EF median AE",
                      "LV EF bias", "# |LV err|>15pp", "LV EDV bias %", "LV ESV bias %", "RV EF MAE [95% CI]",
                      "RV EF median AE", "Dice LV ED", "Dice MYO ED", "Dice RV ED", "Dice LV ES", "HD95 LV ED (mm)",
                      "# near-empty"]
    pt = pd.read_csv(f"{ROOT}/results/paired_tests.csv")
    pt = pt[["family", "comparison", "struct", "n", "n_fail_a", "n_fail_b", "mean_delta", "median_delta", "ci_lo",
             "ci_hi", "a_better_frac", "p", "p_holm", "mean_delta_failures_dropped"]]
    ps = pd.read_csv(f"{ROOT}/results/pseudo_truth.csv")
    ag = pd.read_csv(f"{ROOT}/results/inter_segmenter.csv")
    picks = pd.read_csv(f"{FIG}/picks.csv", index_col=0).iloc[:, 0].to_dict()
    fails = pd.read_csv(f"{FIG}/failures.csv") if os.path.getsize(f"{FIG}/failures.csv") > 1 else pd.DataFrame()
    concl = open(f"{ROOT}/report_conclusions.html").read()
    verif = open(f"{ROOT}/report_verification.html").read()
    setup = open(f"{ROOT}/report_setup.html").read()

    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>docs/147 — Segmenter audit: Task114 vs CineMA</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1300px;margin:2em auto;padding:0 1em;line-height:1.5;color:#1d1d1f}}
h1{{font-size:1.6em}} h2{{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:2em}}
.tldr{{background:#f3f6fb;border-left:4px solid #4C72B0;padding:.8em 1.2em}}
table.t{{border-collapse:collapse;font-size:12px;margin:.5em 0}} table.t td,table.t th{{border-bottom:1px solid #e5e5e5;padding:3px 7px;text-align:right}}
table.t th{{background:#fafafa}} table.t td:first-child,table.t td:nth-child(2){{text-align:left}}
details{{margin:.4em 0}} summary{{cursor:pointer;font-weight:600}} .note{{color:#555;font-size:.92em}}
</style></head><body>
<h1>Segmenter audit: is nnU-Net Task114 good enough for our EF/Dice eval, and is CineMA better?</h1>
<p class="note">docs/147 · 2026-12-10 · 70 test subjects with expert ED/ES labels (21 ACDC, 49 M&amp;Ms) · everything measured, nothing trained.</p>
{concl}
<h2>1. Setup</h2>{setup}
<h2>2. Results</h2>
<h3>2.1 EF error vs expert labels, every segmenter × condition</h3>{img(f"{FIG}/ef_mae_bars.png")}
{table(main_t)}
<h3>2.2 Predicted vs expert LV EF</h3>{img(f"{FIG}/ef_scatter.png")}
<h3>2.3 Blur robustness</h3>{img(f"{FIG}/blur_curves.png")}
<h3>2.4 Paired tests (failure-penalised |EF error|, a − b; negative = a better; Holm over all {len(pt)} tests)</h3>
<details><summary>Holm-surviving tests ({int((pt.p_holm < 0.05).sum())})</summary>{table(pt[pt.p_holm < 0.05], 3)}</details>
<details><summary>All tests</summary>{table(pt, 3)}</details>
<h3>2.5 Paper-style pseudo-truth error vs expert-referenced error (recons)</h3>
<p class="note">pseudo-truth = EF(recon) − EF(GT cine), same segmenter — what the paper reports. expert = EF(recon) − expert EF.</p>{table(ps)}
<h3>2.6 Inter-segmenter agreement on the same volumes (mean |ΔEF|, pp)</h3>{table(ag)}
<h3>2.7 Method gaps under each segmenter and reference (gated cohort; |err| VGGT − |err| other; positive = other better)</h3>{table(pd.read_csv(f"{ROOT}/results/method_gaps.csv"))}
<h3>2.8 Paper cohort (af12, 180 test subjects): does swapping the segmenter change VGGT vs Fetal?</h3>
<p class="note">Pseudo-truth only (no expert labels for CMRx). Task114 = the stored paper values; failure-penalised. Negative gap = VGGT better.</p>
{table(pd.read_csv(f"{ROOT}/results/af12_gap.csv"), 3)}
<p class="note">Segmenter disagreement on the af12 GT cine LV EF, per source (mean |ΔEF|, pp):</p>
{table(pd.read_csv(f"{ROOT}/results/af12_gt_agreement.csv"))}
<h3>2.9 Per-source summary (ACDC vs M&amp;Ms)</h3>
{table(pd.read_csv(f"{ROOT}/results/summary_by_source.csv")[["segmenter", "cond", "source", "n", "lv_ef_mae_pen", "lv_ef_medae", "rv_ef_mae_pen", "rv_ef_medae", "dice_LV_ED", "dice_RV_ED"]])}
<h3>2.10 Latent-fusion vote arm R, all frames (N = 60): segmenter swap (179 test subjects × af60 / hrv60, 60 phases)</h3>
<p class="note">Pseudo-truth: EF(R) vs EF(GT cine), same segmenter (no expert labels for rhythm-warped phases).
Task114 = the stored eval masks (recompute matches the eval's rows.json 720/720). 43,200 volumes per segmenter, 0 failures.</p>
{img(f"{FIG}/vote_R_scatter.png")}
{table(pd.read_csv(f"{ROOT}/results/vote_R_summary.csv"))}
<p class="note">Paired (failure-penalised |ΔEF|, a − b; negative = a lower; Holm over 12 tests):</p>
{table(pd.read_csv(f"{ROOT}/results/vote_R_paired.csv"), 3)}
<p class="note">Do the segmenters disagree more on R than on the GT cine? Mean |ΔEF| between segmenters, and per-volume Dice between segmenters:</p>
{table(pd.read_csv(f"{ROOT}/results/vote_R_agreement.csv"))}
{table(pd.read_csv(f"{ROOT}/results/vote_R_dice.csv"), 3)}
<details open><summary>Example (median Task114 |LV ΔEF|): GT cine vs R at ED/ES, each segmenter, every z-plane</summary>{img(glob.glob(f"{FIG}/vote_R_example_*.png")[0])}</details>
<h2>3. Examples</h2>
<p class="note">Colours: green LV, yellow MYO, blue RV. Subject picks by Task114 |LV EF error| on the eval-protocol GT input (GT × ROI).
Rows per frame: full-FOV input, ROI-masked input, expert, then each segmenter on the ROI input; every z-plane (apex z0 → base).</p>"""]
    for tag in ("best", "median", "worst"):
        sid = picks[tag]
        parts.append(f"<h3>3.{['best','median','worst'].index(tag)+1} {tag}: {sid}</h3>")
        parts.append(f"<details open><summary>GT: full FOV vs ROI input, expert vs Task114 vs CineMA, ED/ES, all z</summary>{img(glob.glob(f'{FIG}/subject_{tag}_{sid}.png')[0])}</details>")
        parts.append(f"<details><summary>Recon overlays ({sid}): GT cine, VGGT, Fetal CMR 4D, SVRTK × each segmenter, ED (t00) and ES</summary>{img(f'{FIG}/recon_{sid}.png')}</details>")
    bl = glob.glob(f"{FIG}/blur_levels_*.png")
    parts.append(f"<h3>3.4 Blur levels ({os.path.basename(bl[0])[12:-4]})</h3>{img(bl[0])}")
    parts.append(f"<h3>3.5 Every near-empty failure ({len(fails)} cases)</h3>"
                 "<p class='note'>Near-empty = LV or RV segmentation &lt; 10 % of the expert volume at that frame "
                 "(recons: curve minimum &lt; 10 % of expert ESV). Rendered on every z-plane.</p>")
    if len(fails):
        parts.append(table(fails.groupby(["segmenter", "cond"]).size().reset_index(name="n")))
        for _, r in fails.iterrows():
            p = f"{FIG}/fail_{r.segmenter}_{r.cond}_{r.id}_{r.frame}.png"
            if os.path.exists(p):
                parts.append(f"<details><summary>{html.escape(r.segmenter)} · {r.cond} · {r.id} {r.frame} ({r.struct})</summary>{img(p)}</details>")
    parts.append(f"<h2>4. Verification log</h2>{verif}")
    parts.append("<h2>5. Reproduce</h2><pre class='note'>tools/segmenter_audit/: align_labels.py → check_alignment.py, check_frames.py → "
                 "build_inputs.py → run_task114.sh (3 shards) + run_cinema.py (--ckpt mnms|acdc [--center expert_lv]) → "
                 "score.py → make_figs.py → make_report.py\noutputs: scratch/eval/_segmenter_audit/</pre></body></html>")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(parts))
    print(f"-> {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
