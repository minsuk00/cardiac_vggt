# E: Round 2 (converged)

## 1. Contract rule: "pool, don't route"
**Admissible:** a residual that is
- computed the same way for every frame, then
- pooled over frames per pixel with a symmetric operator (mean, min, or soft-min at a fixed temperature), and
- fed to the network only as a continuous field.

**Inadmissible:** any step that produces a frame or phase identity (per plane, per slice or per subject) that is then used, for example "frame f* is the target state at plane z".

Applying the rule:
- **Per-voxel min |V − I_f| (A, C):** admissible. It is min-pooling, a DeepSets operator. No frame is declared the target, and neighbouring voxels can draw on different frames.
- **Plane-argmin (c):** inadmissible. It is a plane-level selection, i.e. template self-gating (docs/35/136).
- **Preferred form:** soft-min with fixed τ, because that is the same functional form as the vote's own softmax(c).

My (c) numbers (AUC 0.83 at N=60) are therefore **diagnostic only**. The admissible per-voxel min scores lower: Spearman 0.48–0.50, AUC 0.76–0.77, temporal ρ 0.25 at N=60 (MEASURED, n=25, `E/agg_n25.txt`). C's partial ρ given motion, 0.28–0.31, agrees.

## 2. Which experiment first
Ordered by cost (cheapest first):

| # | experiment | cost | what it decides |
|---|---|---|---|
| a | D: blend gate | CPU, free | Only bounds the decode route; says nothing about ENS on the vote. |
| b | A: untrained loop on 40+ subjects | CPU, hours | Uses Δ=0 and no learned c, so it cannot answer "beyond c". |
| c | **B/C: one GPU eval pass dumping c/Δ/w** | ~40 subj × N∈{24,60} × ~10 targets × ~19 s/vol (CITED, C) | **Most decisive per unit cost.** It answers the crux nobody tested: does r add information beyond the learned confidence? |
| d | E: trained corrector vs zero-residual control | GPU-days | Definitive, but only worth running if (c) passes. |

**Run (c) first, at N ∈ {24, 60} only.** All five of us agree N≤12 is information-limited; my own measurement there shows no gain (+2–3 % MAE at N=12).

Thresholds, with λ and τ fixed on val subjects:
- **Gate (i):** add soft-min −r_f to c in a cross-validated logistic model of the oracle label "right phase & at rest". GO needs ΔAUC ≥ 0.05; NO-GO if ΔAUC < 0.02.
- **Gate (ii):** apply one step, c' = c − λ·r_f², and re-splat.
  - GO: heart PSNR ≥ +0.3 dB paired in ≥ 70 % of subjects, |dEF| not worse, holes not up.
  - NO-GO: < +0.1 dB.
- **Both pass:** run (d). The trained corrector must beat an identical zero-residual control by ≥ +0.3 dB at N=60.

## 3. Verdict
**Not viable as ENS. One narrow gate stays open: residual-conditioned confidence reweighting of the vote at N ≥ 24, which must pass (c) before any training.**

Round 1 changed my view only slightly:
- **A's untrained loop:** −4 % MAE, but n=3 and tuned on the same subjects. My own measurements are smaller:
  - a learned pointwise ridge corrector gains −1.9 % at N=60 (21/25 subjects), +2.3 % at N=12;
  - a naive step at β=0.25 gains −1.6 % (22/25).
- **Cited oracle-weight headroom at N=60:** 38.45 dB vs ~30 dB (docs/138 §3). This means the long-N gap is a selection problem, so a reweighting signal has room in principle. That moved me from "not viable" to "one gate open".
- **What did not change:** every measured correction is small (≈0.1–0.35 dB if MAE gains convert uniformly, UNVERIFIED). Nobody has yet shown information beyond c, and C's own counter-argument (the vote's c is already a learned function of the same frames) is my prior.
