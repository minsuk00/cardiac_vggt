#!/usr/bin/env python
"""Self-contained HTML report of the latent-fusion / every-frame-votes project (docs/134-142).
Plots come from the full-test summaries (temp/owned1/vote_full/<arm>/summary.json, docs/138 §8 + docs/139) and the
MIITT rows (temp/owned1/miitt_rt/rows.json, docs/142); small tables are copied from the docs (cited inline).
Every image is embedded as base64, so the one .html file is all you need.

    python -m latent.scripts.report_html   ->  _html/latent_fusion_vote_report.html
"""
import base64
import glob
import io
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VF = os.path.join(ROOT, "temp", "owned1", "vote_full")
NS = (1, 6, 12, 24, 60)
COL = {"R": "tab:blue", "L": "tab:purple", "R336": "tab:orange", "R518": "tab:green", "C2": "0.35",
       "Rref": "tab:red", "R224s518": "tab:brown"}
LAB = {"R": "R (224)", "L": "L (224, long windows)", "R336": "R336", "R518": "R518", "C2": "C2 decode (reference)",
       "Rref": "Rref (random ref plane)", "R224s518": "R224s518 (dense splat)"}


def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def img_file(path):
    return base64.b64encode(open(os.path.join(ROOT, path), "rb").read()).decode()


def summary(m):
    S = json.load(open(os.path.join(VF, m, "summary.json")))
    out = {}
    for rh in ("af60", "hrv60"):
        p, e = S["psnr"][rh]["all"], S["ef"][rh]["all"]
        out[rh] = {k: [f(n) for n in NS] for k, f in {
            "psnr": lambda n: p[f"m{n}"]["psnr"],
            "hole": lambda n: 100 * p[f"m{n}"].get("hole", float("nan")),
            "adef": lambda n: (e.get(f"m{n}") or {}).get("abs_def", float("nan")),
            "nmae": lambda n: (e.get(f"m{n}") or {}).get("vtc_nmae", float("nan")),
            "slope": lambda n: (e.get(f"m{n}") or {}).get("slope", float("nan"))}.items()}
    return out


def per_subject(m):
    """Per-bundle values pooled over af60 + hrv60 (180 subjects each): {key: [array over bundles per N]}
    from the eval's per-subject files (tasks/<cohort>_p*/test/*.json and ef/rows.json)."""
    td = os.path.join(VF, m, "tasks")
    recs = [json.load(open(p)) for p in glob.glob(f"{td}/*_p*/test/*.json")]
    rows = [r for p in glob.glob(f"{td}/*_p*/ef/rows.json") for r in json.load(open(p))]
    out = {"psnr": [np.array([r["mean"][f"m{n}"]["psnr"] for r in recs]) for n in NS],
           "hole": [100 * np.array([r["mean"][f"m{n}"].get("hole", np.nan) for r in recs]) for n in NS]}
    ok = lambda r, n: r["arms"].get(f"m{n}", {}).get("ef") is not None                   # noqa: E731
    out["adef"] = [np.array([abs(r["arms"][f"m{n}"]["ef"] - r["arms"]["gt"]["ef"]) for r in rows if ok(r, n)]) for n in NS]
    out["nmae"] = [np.array([r["arms"][f"m{n}"]["nmae"] for r in rows if ok(r, n)]) for n in NS]
    return out, len(recs), len(rows)


def nsweep_fig(models, title):
    S = {m: summary(m) for m in models}
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
    for m in models:
        Pm, nr, ne = per_subject(m)
        print(f"{m}: {nr} test bundles, {ne} EF rows")
        for k, (key, yl) in enumerate([("psnr", "heart PSNR (dB) ↑"), ("adef", "|ΔEF| (pp) ↓"),
                                       ("nmae", "VTC NMAE (%) ↓"), ("hole", "heart holes (%) ↓")]):
            q = ax[k]
            mu = np.array([np.nanmean(v) for v in Pm[key]]); sd = np.array([np.nanstd(v) for v in Pm[key]])
            q.plot(NS, mu, "o-", color=COL[m], label=LAB[m], lw=2, ms=5)
            q.fill_between(NS, np.maximum(mu - sd, 0), mu + sd, color=COL[m], alpha=0.15, lw=0)
            q.set_xscale("log"); q.set_xticks(NS); q.set_xticklabels(NS); q.set_xlabel("frames per plane N")
            q.set_title(yl, fontsize=11); q.grid(alpha=0.3)
    ax[0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return png(fig), S


def cost_fig():
    # docs/135 §13.2: idle L40S, 224, D=15, s/volume
    N = [1, 2, 4, 8, 16, 30, 60]
    lf = [0.22, 0.34, 0.61, 1.16, 2.27, 4.32, 8.83]
    cs = [0.11, 0.24, 0.59, 1.50, 4.00, 10.75, 34.31]
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.plot(N, cs, "s-", color="0.4", label="CardioStitch (global attention)")
    ax.plot(N, lf, "o-", color="tab:blue", label="latent fusion")
    ax.set_xlabel("frames per plane N"); ax.set_ylabel("seconds / volume"); ax.grid(alpha=0.3)
    ax.set_title("Cost: linear (latent fusion) vs quadratic (global attention)", fontsize=10)
    ax.legend(fontsize=9)
    return png(fig)


def ablation_fig():
    # docs/138 §6, test n = 20 subjects x (af60 + hrv60), N = 60. Paired table (|dEF|, NMAE, PSNR) for C2..V4;
    # C1 from the per-rhythm table (mean of af60 | hrv60). V1 diverged (|dEF| 60) and is left out.
    rows = [("R\nrandom\nsubsets", 31.09, 2.59, 5.00),
            ("V2\nrigid Δ", 30.21, 2.97, 5.64), ("L (12k)\nlong\nwindows", 29.99, 3.17, 6.80),
            ("V0\nconsec.", 29.69, 4.08, 6.69), ("S\nΔ = 0", 30.58, 4.14, 5.89),
            ("V4\nfetch", 30.22, 4.79, 6.06), ("C1\nequal\nweights", 27.15, 6.00, 8.10)]
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.9))
    names = [r[0] for r in rows]
    cols = ["tab:blue"] + ["#9fb7d6"] * 5 + ["tab:red"]
    ax[0].bar(names, [r[1] for r in rows], color=cols); ax[0].set_ylim(26, 31.5)
    ax[0].set_title("heart PSNR (dB) ↑, N = 60", fontsize=11)
    ax[1].bar(names, [r[2] for r in rows], color=cols); ax[1].set_title("|ΔEF| (pp) ↓, N = 60", fontsize=11)
    for q in ax:
        q.tick_params(axis="x", labelsize=8.5); q.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return png(fig)


def res_cost_fig(S):
    # s/volume N = 60 from docs/139 (R 5.4, R336 12.4, R518 34.2) vs af60+hrv60-mean |dEF| / NMAE at N = 60
    sec = {"R": 5.4, "R336": 12.4, "R518": 34.2}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for k, key in enumerate(("adef", "nmae")):
        for m, s in sec.items():
            y = (S[m]["af60"][key][-1] + S[m]["hrv60"][key][-1]) / 2
            ax[k].plot(s, y, "o", color=COL[m], ms=10)
            ax[k].annotate(m, (s, y), textcoords="offset points", xytext=(8, 4), fontsize=10)
        ax[k].set_xscale("log"); ax[k].set_xlabel("seconds / volume (N = 60, L40S)"); ax[k].grid(alpha=0.3)
        ax[k].set_title(["|ΔEF| (pp) at N = 60 ↓", "VTC NMAE (%) at N = 60 ↓"][k], fontsize=11)
    fig.tight_layout()
    return png(fig)


def miitt_fig():
    rows = json.load(open(os.path.join(ROOT, "temp", "owned1", "miitt_rt", "rows.json")))
    arms = ["R", "R336", "R518"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.2
    for i, r in enumerate(rows):
        ax.bar(i - 1.5 * w, r["gated"]["ef"], w, color="k", label="gated cine (reference)" if i == 0 else None)
        for j, a in enumerate(arms):
            ax.bar(i + (j - 0.5) * w, r["arms"][a]["ef"], w, color=COL[a], label=a if i == 0 else None)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(["Volunteer 1", "Volunteer 2", "AF patient"])
    ax.set_ylabel("EF (%)"); ax.legend(fontsize=8.5, ncol=4, loc="upper left"); ax.set_ylim(0, 90)
    ax.grid(axis="y", alpha=0.3); ax.set_title("Real RT data: EF from the reconstructed series vs gated EF", fontsize=11)
    return png(fig), rows


CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1f;--mut:#5f6368;--card:#fff;--line:#e3e3e0;--acc:#1f5fa8;--good:#1e7d32;--bad:#b3261e}
@media (prefers-color-scheme: dark){:root{--bg:#161618;--fg:#ececec;--mut:#a0a0a8;--card:#1f1f22;--line:#333;--acc:#7fb0ff;--good:#7bd88f;--bad:#ff8a80}
 img{background:#fff;border-radius:4px}}
body{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0}
main{max-width:1180px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:28px;margin:8px 0 4px}h2{font-size:21px;margin:40px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}
h3{font-size:16px;margin:22px 0 6px}.mut{color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:12px 0}
.tldr{border-left:4px solid var(--acc)}
img{max-width:100%;height:auto;display:block;margin:8px auto}
table{border-collapse:collapse;margin:8px 0;font-size:13.5px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:4px 9px;text-align:right}th{background:rgba(127,127,127,.08)}
td:first-child,th:first-child{text-align:left}
ol.steps>li{margin:0 0 12px}.tag{font-size:12px;padding:1px 7px;border-radius:9px;border:1px solid var(--line);margin-left:6px}
.good{color:var(--good)}.bad{color:var(--bad)}figure{margin:10px 0}figcaption{font-size:13px;color:var(--mut);text-align:center}
code{font-size:13px}
"""


def fig(b64, cap):
    return f'<figure><img src="data:image/png;base64,{b64}"><figcaption>{cap}</figcaption></figure>'


def main():
    pipe = img_file("figs/latent_vote_pipeline.png")
    ns1, S1 = nsweep_fig(["R"], "Every frame votes vs N (R, 224 input; full test: 180 subjects × af60/hrv60, every frame a target; mean of the two rhythms)")
    ns3, S3 = nsweep_fig(["R", "R336", "R518"], "Input resolution vs N (same full test)")
    cost, abl, rc = cost_fig(), ablation_fig(), res_cost_fig(S3)
    mi, mrows = miitt_fig()
    ex_allz = img_file("figs/139/R336/allz_mnms_hrv60_MNMs_A1K2P5_t30.png")
    ex_w = img_file("figs/139/R336/weights_acdc_af60_ACDC_patient102_t30.png")
    vtc = img_file("figs/142/vtc.png")
    af = img_file("figs/142/allz_Patient_2024Jan04_Cardiomyopathy_AFib.png")
    rs = img_file("figs/142/reslice_Volunteer2.png")

    def row(m, rh, i):
        s = S3[m][rh]
        return f"<td>{s['psnr'][i]:.2f}</td><td>{s['adef'][i]:.2f}</td><td>{s['nmae'][i]:.2f}</td><td>{s['hole'][i]:.2f}</td>"
    t3 = "".join(f"<tr><td>{LAB[m]}</td>" + "".join(row(m, "af60", i) for i in (2, 4)) + "</tr>"
                 for m in ["R", "R336", "R518"])
    mt = ""
    for r in mrows:
        g = r["gated"]
        mt += f"<tr><td>{r['subject'].replace('Patient_2024Jan04_Cardiomyopathy_AFib', 'AF patient')}</td><td>{g['ef']:.1f}</td>"
        for a in ("R", "R336", "R518"):
            x = r["arms"][a]
            mt += f"<td>{x['ef']:.1f} ({x['ef'] - g['ef']:+.1f})</td>"
        mt += f"<td>{r['arms']['frame']['ef']:.1f}</td></tr>"

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Latent Fusion Vote Report</title><style>{CSS}</style></head><body><main>
<h1>Latent fusion + "every frame votes"</h1>
<p class="mut">Gating-free multi-frame CardioStitch for real-time cine. docs/134–142, branch <code>exp/latent-fusion</code>, 2026-10-04 → 10-28.</p>

<div class="card tldr"><b>TL;DR</b>
<ul>
<li><b>Goal:</b> CardioStitch reconstructs a 3D heart at a target phase from <i>one</i> frame per slice. Real-time scans give <i>many</i> frames per slice. We wanted to use all of them, without knowing any frame's cardiac or breathing phase (the model only knows z, plus one marked target frame on the reference plane).</li>
<li><b>What we built:</b> <b>latent fusion</b> replaces CardioStitch's global attention with a shared per-plane latent (write → 3D self-attention → read). The cost becomes linear in N instead of quadratic. On top of it, <b>every frame votes</b>: the DPT head gives each input frame a per-pixel displacement Δ and a confidence c, and the raw pixels are splatted with weight e<sup>c</sup>. The output contains only real pixels.</li>
<li><b>Result:</b> more frames help steadily. At N = 60 the EF error is 2.2–3.3 pp across arms, with VTC NMAE ≈ 5 % and 0 holes. Higher input resolution helps (R336/R518 beat R224 at every N). <b>R336 is the recommended config.</b> The method transfers to real real-time MIITT data and shows an AF patient's beat-to-beat EF.</li>
<li><b>Limits:</b> it degrades at N ≤ 6, where holes appear and EF is biased low. The decoder variant (C2) is better at few frames but can hallucinate. The iterative corrector was a no-go.</li>
</ul></div>

<h2>The pipeline</h2>
{fig(pipe, "Input: D planes × N frames. 24 blocks of frame attention → write (frames → per-plane latent) → 3D latent self-attention → gated read (frames ← latent). The DPT head runs on every frame and gives Δ + confidence c per pixel. Raw pixels are splatted to z + Δ with weight e<sup>c</sup>.")}

<h2>What we did, step by step</h2>
<ol class="steps">
<li><b>Multi-frame writer (docs/134, the predecessor).</b> On frozen CardioStitch, a frame selector plus a learned writer that blends extra frames. Result: +3.3 dB over the selector, holes 0.21 → 0.003, but −2.1 dB vs an oracle one-frame pick. Lesson: breathing is a <i>content</i> loss (a breathed frame images the wrong cross-section), so choosing rest frames matters more than warping.</li>
<li><b>Simulated real-time data (docs/135 §2).</b> 60-frame episodes are built from gated cine: per-plane heart-rate variability (af60 / hrv60 rhythms) and per-frame breathing deformation. The target is the unbreathed volume at the reference frame's phase. The model sees pixels, z and the anchor flag only.</li>
<li><b>E1 (docs/135 §3–5).</b> Frozen CardioStitch run once per frame plus a trained fusion head (Latent64). v1 output flat grey because the latent cross-attention had no positional addressing. The fix was RoPE + |Δp|² + |Δz| bias. Lesson: gate on held-out autoencode, not a one-episode overfit.</li>
<li><b>E2 = latent fusion (docs/135 §6–13).</b> The 24 global blocks are replaced by write / 3D self / gated read, reusing the global weights, with zero-init gates and a log-N write scale. Findings:
  <ul>
  <li>Random frame subsets are unphysiological; the <b>seq regime</b> (consecutive windows) is the real test.</li>
  <li>With a CNN decoder: N = 1 → 60 gives +4.0 dB on 20/20 subjects (p = 2e-6). At N = 60, EF MAE 2.8–3.5 pp.</li>
  <li>Cost is linear: 8.8 s vs CardioStitch 34.3 s at N = 60.</li>
  </ul></li>
<li><b>Design debate 1 (docs/136), void.</b> The brief omitted the gating-free premise, so the agents reinvented self-gating (= the writer). Kept: provenance maps and "learn the weights end-to-end".</li>
<li><b>Design debate 2 (docs/137) → "every frame votes".</b> Premises enforced: gating-free, any N, one uniform path. Debater probes showed the decode ≈ GT blurred by 2 px, while a sharp oracle vote of all 60 real frames reaches 36.9 dB. Hand-set weights lose, so they must be learned.</li>
<li><b>Every frame votes (docs/138).</b>
  <ul>
  <li>Step-0 gate on the frozen trunk: AUC 0.765, but the dB check failed. The arms were trained anyway (user decision).</li>
  <li>8 arms at 224 px, 30k steps: V0 consecutive, V1 confidence loss, V2 rigid Δ, R random subsets, C1 equal weights, V4 backward fetch, S Δ = 0, L long windows.</li>
  <li>Eval at n = 20, then the <b>full test</b>: 180 subjects × 2 rhythms × N = 1/6/12/24/60, every frame a target.</li>
  <li>Winner: <b>R</b>. Learned confidence is essential (equal weights −4 dB).</li>
  </ul></li>
<li><b>Round 3: resolution (docs/139).</b> R336 and R518 (518-ckpt init), a random reference plane (Rref), and a denser splat at 224 (R224s518), on the same full test. Resolution wins on EF and VTC at every N (p ≤ 7e-4). R518 costs 2.8× R336 for a small VTC gain → <b>R336 recommended</b>. Caveat: resolution is confounded with the init.</li>
<li><b>Iterative corrector (docs/140 debate → docs/141).</b> Feed back the current volume and correct c/Δ over 3 iterations. Real feedback = zeroed feedback (+0.13 vs +0.16 dB); oracle feedback +9.8 dB. The headroom is in finding target-phase frames off the reference plane. <span class="bad">No-go.</span></li>
<li><b>Real real-time data (docs/142).</b> MIITT: 2 volunteers + 1 AF patient, unseen by every model, R / R336 / R518 vs gated cine. The method transfers, the resolution ordering is not reproduced at n = 3, and AF beat-to-beat EF is visible.</li>
</ol>

<h2>1. Latent fusion makes many frames affordable</h2>
<div class="card">{fig(cost, "docs/135 §13.2, 224 px, D = 15, idle L40S. CardioStitch's global attention over all N·D frames grows quadratically; latent fusion stays linear.")}</div>
<table><tr><th>latent fusion + decoder (docs/135 §13.1, seq regime)</th><th>N = 1</th><th>N = 8</th><th>N = 60</th></tr>
<tr><td>heart PSNR af60 / hrv60 (dB)</td><td>25.00 / 25.14</td><td>26.28 / 26.59</td><td>29.07 / 29.17</td></tr>
<tr><td>EF MAE (pp)</td><td>8.6 / 9.7</td><td>7.4 / 6.2</td><td>2.8 / 3.5</td></tr>
<tr><td>VTC NMAE (%)</td><td>9.5 / 8.6</td><td>7.8 / 7.1</td><td>5.8 / 5.9</td></tr></table>

<h2>2. Every frame votes: performance vs number of frames</h2>
<div class="card">{fig(ns1, "docs/138 §8. Line = mean, band = ± 1 SD over the 360 subject × rhythm bundles (a subject's value = its mean over every target; lower edge clipped at 0). More frames help monotonically on every metric. Holes = % of heart-mask voxels whose plain splat coverage (unit weight per in-FOV pixel, trilinear) is &lt; 0.5: 18.6 % at N = 1, 0.007 % at N = 24, 0 at N = 60.")}</div>
<p>Why the vote struggles at few frames: with N ≤ 6 consecutive frames, a plane often holds no frame near the target phase. A real-pixel method cannot invent one, so it leaves a flagged hole or EF is biased low.</p>

<h2>3. What makes the vote work (ablations)</h2>
<div class="card">{fig(abl, "docs/138 §6, test n = 20 subjects × af60/hrv60, N = 60. Learned confidence is essential (C1, equal weights: −4 dB, +3.4 pp). Δ matters for EF (S, Δ = 0: −4 pp bias). Random-subset training (R) beats consecutive windows (V0). V1 (confidence loss) diverged and is not shown.")}</div>
<div class="card">{fig(ex_w, "Where the per-pixel confidence goes, summarised per frame (R336, ACDC patient102, target t = 30, 4 planes, N = 60). Bars: each frame's softmax(c) weight summed over all its in-FOV pixels, normalised to the plane's max; red: oracle score of that frame (true phase + breathing distance to the target, docs/134). With no phase input, the model's weight mostly lands on or next to the oracle's peaks; on z1 it picks only one of the oracle's two peaks.")}</div>

<h2>4. Input resolution</h2>
<div class="card">{fig(ns3, "docs/139. Same model and training, input 224 / 336 / 518 (R336 and R518 start from the 518 CardioStitch checkpoint, R from the 224 one, so resolution is confounded with the init). Bands = ± 1 SD over the 360 bundles; they overlap because subjects vary far more than arms do — the arm differences are paired (same subjects), docs/139 tests them with Wilcoxon. Holes use a fixed coverage threshold (0.5) while R336/R518 splat 1.7×/4.1× more points per voxel, so their lower hole rate at small N is partly by construction. R336 and R518 beat R on |ΔEF| and VTC at every N.")}</div>
<table><tr><th rowspan=2>arm (af60)</th><th colspan=4>N = 12</th><th colspan=4>N = 60</th></tr>
<tr><th>PSNR</th><th>|ΔEF|</th><th>NMAE</th><th>holes %</th><th>PSNR</th><th>|ΔEF|</th><th>NMAE</th><th>holes %</th></tr>{t3}</table>
<div class="card">{fig(rc, "Accuracy vs cost at N = 60. R336 gets most of R518's gain at 36 % of its cost → recommended.")}</div>
<div class="card">{fig(ex_allz, "R336, N = 60, every z plane (M&Ms A1K2P5, hrv60). Rows: GT, one frame, model, |error|, coverage, which frame won each pixel, top-frame share.")}</div>

<h2>5. Real real-time data (MIITT)</h2>
<div class="card">{fig(mi, "docs/142. EF from 120 reconstructed RT targets (max/min LV volume) vs the same subject's gated breath-hold cine.")}</div>
<table><tr><th>subject</th><th>gated EF</th><th>R (Δ)</th><th>R336 (Δ)</th><th>R518 (Δ)</th><th>no model</th></tr>{mt}</table>
<ul>
<li class="good"><b>Transfers:</b> 9/9 runs give clean anatomy, 0 holes, periodic VTCs, and EF within 6.6 pp of gated. With no model (raw frames) EF is 11–17 %.</li>
<li><b>The resolution ordering is not reproduced:</b> mean |ΔEF| R 2.8, R336 3.4, R518 4.6 pp. The deviations are mostly shared across arms (RT vs gated), and n = 3 cannot settle it.</li>
<li class="good"><b>AF beat-to-beat EF is visible:</b> 48 / 40 / 46 % in all arms. The raw reference plane shows the same dip (fractional area change 44 / 35 / 43 %).</li>
</ul>
<div class="card">{fig(vtc, "LV volume over 3 s (25 ms per target) per arm; markers = detected ED/ES; dashed = gated EDV/ESV.")}</div>
<div class="card">{fig(af, "AF patient: every z plane at ~ED / ~ES for gated, raw frame, R, R336, R518; red = nnU-Net LV.")}</div>
<div class="card">{fig(rs, "Volunteer 2, long-axis reslice: the models are coherent through-plane; raw frames (different phases per plane) are jagged.")}</div>

<h2>Caveats</h2>
<ul>
<li>One training seed per arm. Resolution is confounded with the 518-checkpoint init (no 224 arm from that ckpt).</li>
<li>Simulated test data replays the gated cycle (no beat-to-beat anatomy change). Real data is n = 3, and gated EF is a reference, not truth.</li>
<li>The vote needs N ≳ 24 consecutive frames per plane. Below that it leaves holes or under-reads EF.</li>
</ul>
</main></body></html>"""
    os.makedirs(os.path.join(ROOT, "_html"), exist_ok=True)
    out = os.path.join(ROOT, "_html", "latent_fusion_vote_report.html")
    open(out, "w").write(html)
    print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
