# 148 — Target-phase query (arm P) vs reference frame (arm R): training and full-test result

> **TL;DR & takeaway** — Full test, 180 subjects × 2 rhythms, N = 60, Task114 seg. P is compared with R_rerun;
> R_seed1 gives the noise floor.
>
> - **Decision (user, 2026-12-13): adopt Pvol over R, accepting the loss of real-time VTC / per-beat output.**
>   That loss is docs/145 §6 item 6.
> - **The pre-registered rule as written fails all three P arms** on item 2, EF bias and EF slope.
> - **The bias failure is R seed noise, not P.** R_seed1 fails the same test against R_rerun (|bias| +1.1–1.2 pp),
>   and against R_seed1 every P arm has |bias| within ±0.25 pp.
> - **R_rerun's near-zero EF bias is two errors cancelling.**
>   - R_rerun over-reads EDV by +4.1 ml. Pvol over-reads it by +0.5 ml, R_seed1 by −0.1 ml.
>   - All models over-read ESV by about +2.3–2.5 ml.
>   - R_rerun's EDV overshoot offsets the ESV error, the same effect as docs/143.
> - **The slope failure is real only for Ptime2.** Ptime2's slope is 0.05–0.085 below both R seeds. Ptime3 and
>   Pvol are 0.05–0.06 below R_rerun but only 0.02–0.03 below R_seed1 (CI includes 0). The two R seeds differ
>   by 0.035, so one P seed cannot settle it.
> - **The pattern behind the slope gap:** P under-reads high EF (|ΔEF| +0.6 pp in the top EF tertile) and is
>   better in the bottom tertile.
> - **Everything else favours P.**
>   - Heart PSNR: Ptime3 +0.44 dB, Pvol +0.58 dB (R's seed floor is +0.22).
>   - VTC NMAE (matched only; it needs GT timing, see below): Ptime3 −1.1 pp, Pvol −1.6 pp.
>   - |EDV| error: about −1.9 ml.
>   - |ΔEF|: +0.1–0.2 pp, not significant.
>   - The deployable 24-φ sweep EF matches the GT-timing EF to within 0.01 pp.
>   - Holes: unchanged.
> - **Counterfactual (Pvol, all 10 tasks, 124 records):** EF follows the inputs. With a partner's inputs, EF
>   tracks the partner's GT (r 0.97), not its own (r −0.45). Static inputs collapse EF to 38 %.
> - **Why Pvol.**
>   - It is the best P arm: PSNR +0.58 dB, |EDV| −1.9 ml, and sweep-EF slope closest to R (−0.02 vs R_seed1,
>     n.s.).
>   - Deployed P only sweeps φ ∈ [0, 1), so no P arm has a real time axis.
>     - The matched VTC/NMAE uses GT timing, which is unavailable in deployment.
>     - Pvol's sweep curve shape is fixed by definition, so EF is all it gives.
>     - Ptime3's sweep gives only a landmark-warped curve.
>   - With VTC given up, Pvol wins over Ptime3.
> - **Second Pvol seed (2026-12-15, §8b): the EF-slope deficit is real but small.** Both Pvol seeds sit
>   below both R seeds (Pvol 0.944/0.934 and 0.920/0.907 vs R 0.997/0.985 and 0.962/0.954, af60/hrv60).
>   Seed-mean gap ≈ −0.05. Pvol seed1 is still better than R_rerun on everything else: PSNR +0.45 dB,
>   NMAE −1.5 pp, |EDV| −2.0 ml, |ΔEF| −0.19 (n.s.).

> - **MIITT real RT (§8c, n = 3):** 0 holes; Volunteer2 and the AF patient within 7 pp of gated; Volunteer1
>   fails in one of three windows (−12 pp); AF patient EF 49–52 %, just above R's per-beat range (39–48 %).
>   Item 5 fails narrowly.
> - **Pvol_int (§8f, 2026-12-18): no gain over Pvol; keep Pvol.** vs R_rerun: |ΔEF| n.s., |EDV| −1.8 ml,
>   PSNR +0.44 dB, EF slope 0.90 (lowest of the P arms, within ~seed spread).
> - **CineMA φ and split v4 adopted (§8g, user decision 2026-12-23). `Pvol_cin_v4` is the current model.**
>   No loss detected with CineMA φ instead of Task114 φ, but no gain either: the |ΔEF| sign flips with the control
>   seed (−0.21 vs Pvol, +0.17 n.s. vs Pvol_seed1). Training on v4: no |ΔEF| change detected, PSNR −0.15 dB,
>   NMAE +0.33 pp on the v4 test. One seed each, Task114 scoring.

Status: final (main eval, counterfactual 10/10, second Pvol seed, MIITT). Files: `temp/p146/phase_cmp/final_cf10.json`,
`final_s2.json`, `slope_boot_s2.json`.

## 1. Question and design
Design: docs/145 §8b–8d. P = R (`latent/vote_train.sh ARM=R`, `--sample rand`, 30k steps) with one change:
- No frame is marked: `is_ref` is all 0, so every frame gets camera/register token 1.
- A scalar φ ∈ [0, 1) goes through Fourier features (k = 1..8), then a zero-init Linear, and is added to every
  frame's camera token.
- Inputs are byte-identical to R.

φ is computed per subject from the nnU-Net LV curve (`latent/phase_lv_curves.json`, `heart_seg` label 1), with
ED = argmax → 0 and ES = argmin → 0.5. The three arms differ only in how φ is labelled:

| arm | φ label |
|---|---|
| Ptime2 | linear in time ED→ES→ED |
| Ptime3 | Ptime2 + first post-ES 50 % LV refill → 0.75 (docs/145 §8d, user decision 2026-12-10) |
| Pvol | volume fraction: systole 0.5(1−f), diastole 0.5 + 0.5f, f = (v − min)/(max − min) |

Code (branch `exp/phase-query`, base 2bb7d1a):
- Training: b243a1a.
- Eval: fad98b6.
- Analysis and counterfactual: 2ac274f, then a3cc6f8 (N = 60 counterfactual).

## 2. Verification before training (MEASURED)
- `latent/test_phase.py`: 9 tests pass.
  - φ is monotone and in [0, 1); ED → 0 and ES → 0.5.
  - `--phase off` equals R.
  - A zero-init P equals the unconditioned model at step 0.
  - φ changes the output once the weight is nonzero.
- The training and test code went through /prove-it.
- Off-mode reproduces R_rerun's step-25 loss 0.028987540, on a compute node.

## 3. Training (MEASURED)
All three arms ran 30k steps on spgpu2. `best.pt` is chosen by val heart PSNR, the same rule as R.

| arm | job | best step | best val PSNR | val hole_heart (final) | val PSNR N=60 (final) |
|---|---|---|---|---|---|
| R_rerun | — | — | 26.58 | — | — |
| Ptime2 | 806554 (resumed from 803250 after a GPFS quota crash at step 2000) | 26000 | 26.69 | 0.0108 | 29.64 |
| Ptime3 | 803251 | 30000 | 26.68 | 0.0032 | 30.30 |
| Pvol | 803252 | 30000 | 26.80 | 0.0016 | 30.28 |

Val PSNR uses GT-timing φ, so it shows the trend only and is not the verdict.

## 4. Evaluation protocol
- Full test: 180 subjects × {af60, hrv60}, bundles `temp/owned1/eval60_full`.
- N = 60 only: all frames per slice (user decision 2026-12-11; N = 1 retired, N = 12 dropped). The P evals were
  re-run with `NS=60`. Subjects finished before the switch also carry m1/m12, which are unused.
- Segmenter: Task114 nnU-Net (`evaluation/src/engine/run_seg.sh`) for every arm. The user decided
  (2026-12-11) to keep Task114 for this study. CineMA re-scoring is possible later from the kept `ef_in` and
  `cf60_in` NIfTIs.
- **Matched (m60) = GT-timing query.** Target t is queried at φ(ref_pos[t]), computed from the subject's own GT
  LV curve; R gets the target's reference frame. Both arms therefore know the target phase.
  - For Pvol this query is the GT LV volume fraction itself, so Pvol's matched VTC/NMAE is partly a label leak
    (docs/145 §8d: "V makes the VTC degenerate").
  - The headline EF comes from the sweep below.
- **Deployable sweep (q60).** P runs the N = 60 input at φ = q/24, q < 24, and EF = (max − min)/max of the
  24-point LV curve. No GT timing is used. R's EF comes from its 60 matched targets.
  - Known offset: a perfect 24-point sweep sits about +0.4 pp EF above the 60-target GT (mean 0.37 pp on the LV
    table). That uses most of the 0.5 pp margin.
- Counterfactual (`latent/eval_phase_static.py`, N = 60), a sanity check and not a decision metric. To save GPU time
  (user decision 2026-12-12), it runs on Pvol only, part 0 of each of the 10 cohorts (about 1/3 of subjects, all
  sources, both rhythms). The other arms' jobs were cancelled after their first task.
  - q60s: each plane's centre frame repeated 60 times (no motion; out of the training distribution).
  - x60: the partner subject's 60-frame inputs, queried at this subject's 60 matched φ, in the partner's
    geometry. The partner is in the same cohort at the mirrored LV-table EF rank. The odd cohort's middle
    subject has none.
  - If EF follows the inputs, x60's EF tracks the partner's EF and q60s's LV curve is flat.
- Motion PSNR: voxels where the GT swing over the 60 targets is > 0.05, inside the heart ROI (about 60 % of it).
  Absolute values are not comparable with training's motion PSNR; paired differences are.
- Analysis: `latent/scripts/phase_compare.py` (motion and compare stages).
  - Paired per subject, with af60 and hrv60 averaged.
  - 10k bootstrap CI.
  - Strata: source, GT-EF tertile, cycle part (time2 φ of each target), and unflagged only (3 subjects with
    ED→ES outside 3..9 frames are flagged).
  - Noise floor: R_seed1 − R_rerun.

## 5. Decision rule (docs/145 §6, items 1–4)
P replaces R iff, paired vs R_rerun:
- |EDV| and |ESV| error each ≤ +2 ml.
- |EF bias| ≤ +0.5 pp, and EF slope within 0.05 (per rhythm).
- |ΔEF| ≤ +0.5 pp for both estimators (matched m60 and sweep q60).
- VTC NMAE ≤ +0.5 pp.
- Heart PSNR ≥ −0.2 dB.
- Holes ≤ +0.0005.
- Every key must be scored for all subjects.

Items 5 (MIITT) and 6 (user accepts losing per-beat output) are not tested here.

Seed-noise floor (MEASURED). Earlier, against the original R checkpoint (R_seed1 − R, m60, 180 subjects):
- Signed EDV error +1.89 ml [1.18, 2.61].
- |ΔEF| −0.14 [−0.37, 0.09].
- NMAE +0.27 [0.13, 0.41].
- Heart PSNR −0.058 dB.
- Motion PSNR −0.054 dB.
- That pair passes the rule.

Against the control actually used here (R_seed1 − R_rerun) the pair **fails** item 2 (§7b). The rule's
0.5 pp |bias| margin is narrower than R's own seed-to-seed spread.

## 6. Interim look (2026-12-11, NOT the result)
Finished tasks only: Ptime3 30 subjects, Pvol 21, mostly ACDC. Motion PSNR not computed.
- At N = 60, P − R:
  - Heart PSNR: Ptime3 +0.88 dB, Pvol +1.29 dB.
  - |EDV| error: Ptime3 −1.8 ml, Pvol −3.2 ml.
  - |ΔEF|: Ptime3 −0.55, Pvol −0.03.
  - Sweep EF matched the matched-target EF.
- Counterfactual at N = 12 (since replaced by N = 60):
  - EF from swapped inputs tracked the partner's GT EF (r 0.93–0.97) and anti-tracked the subject's own
    (r −0.39 to −0.81).
  - Static input dropped EF to ~38 % (r with GT 0.44–0.71, vs 0.92–0.97 for the dynamic input).

## 7. Results (MEASURED)
Sources:
- `temp/p146/phase_cmp/final.json`, from `phase_compare.py compare`, control R_rerun.
- `temp/p146/phase_cmp/slope_boot.json`, from `latent/scripts/phase_slope_boot.py`: a 2000-resample subject
  bootstrap of the item-2 bias and slope, which `final.json` gives only as point estimates.

Coverage: every arm has 180/180 subjects for every key (`complete_matched` / `complete_sweep` true).

Figures in `temp/p146/figs/`:
- `paired_effects.png`
- `ef_scatter.png`
- `cycle_parts.png`
- `counterfactual.png`

### 7a. Absolute (m60, pooled over 360 subject-rhythm records)
| arm | heart PSNR | motion PSNR | \|ΔEF\| | EF bias af60 / hrv60 | slope af60 / hrv60 | VTC NMAE | \|EDV err\| | \|ESV err\| |
|---|---|---|---|---|---|---|---|---|
| R_rerun | 30.06 | 28.10 | 2.87 | +0.06 / −0.41 | 0.997 / 0.985 | 5.78 | 8.24 | 3.36 |
| R_seed1 | 30.28 | 28.29 | 3.03 | −1.20 / −1.63 | 0.962 / 0.954 | 5.52 | 7.22 | 3.21 |
| Ptime2 | 30.22 | 28.23 | 2.97 | −1.13 / −1.65 | 0.916 / 0.900 | 5.66 | 6.17 | 3.30 |
| Ptime3 | 30.50 | 28.52 | 3.02 | −1.19 / −1.77 | 0.936 / 0.925 | 4.65 | 6.35 | 3.00 |
| Pvol | 30.64 | 28.66 | 3.06 | −1.26 / −1.86 | 0.944 / 0.934 | 4.19 | 6.33 | 3.04 |

Deployable sweep q60 (P only):
| arm | \|ΔEF\| | slope af60 / hrv60 |
|---|---|---|
| Ptime2 | 2.97 | 0.915 / 0.900 |
| Ptime3 | 3.03 | 0.935 / 0.929 |
| Pvol | 3.05 | 0.946 / 0.932 |

The q60 numbers are within 0.01 pp |ΔEF| of each arm's m60, so the GT-timing query buys nothing for EF.

### 7b. Rule (items 1–4), paired vs R_rerun, 180 subjects, mean [95 % CI]
| check (margin) | R_seed1 | Ptime2 | Ptime3 | Pvol |
|---|---|---|---|---|
| \|EDV err\| (≤ +2 ml) | −1.02 [−1.80, −0.27] ✓ | −2.06 [−2.82, −1.31] ✓ | −1.89 [−2.63, −1.17] ✓ | −1.91 [−2.64, −1.23] ✓ |
| \|ESV err\| (≤ +2 ml) | −0.16 ✓ | −0.06 ✓ | −0.36 ✓ | −0.32 ✓ |
| \|EF bias\| increase, af60 / hrv60 (≤ +0.5) | +1.14 / +1.22 ✗ | +1.07 / +1.24 ✗ | +1.12 / +1.36 ✗ | +1.20 / +1.45 ✗ |
| slope change, af60 / hrv60 (within 0.05) | −0.035 / −0.032 ✓ | −0.081 / −0.085 ✗ | −0.061 / −0.060 ✗ | −0.053 / −0.051 ✗ |
| \|ΔEF\| m60 (≤ +0.5) | +0.17 [−0.11, 0.44] ✓ | +0.10 [−0.27, 0.47] ✓ | +0.15 [−0.20, 0.50] ✓ | +0.19 [−0.14, 0.51] ✓ |
| \|ΔEF\| sweep q60 vs R m60 (≤ +0.5) | — | +0.10 ✓ | +0.16 ✓ | +0.19 ✓ |
| VTC NMAE (≤ +0.5) | −0.27 [−0.41, −0.12] ✓ | −0.12 [−0.47, 0.22] ✓ | −1.14 [−1.45, −0.84] ✓ | −1.59 [−1.87, −1.32] ✓ |
| heart PSNR (≥ −0.2 dB) | +0.22 [0.17, 0.28] ✓ | +0.16 [0.07, 0.25] ✓ | +0.44 [0.35, 0.53] ✓ | +0.58 [0.49, 0.66] ✓ |
| motion PSNR (no margin) | +0.19 [0.14, 0.25] | +0.14 [0.04, 0.23] | +0.42 [0.33, 0.51] | +0.56 [0.48, 0.65] |
| holes (≤ +0.0005) | 0.0000 ✓ | 0.0000 ✓ | 0.0000 ✓ | 0.0000 ✓ |
| **PASS 1–4** | **✗** | **✗** | **✗** | **✗** |

Bias and slope bootstrap CIs, from `slope_boot.json`, m60:
| arm − ref | \|bias\| af60 | \|bias\| hrv60 | slope af60 | slope hrv60 |
|---|---|---|---|---|
| R_seed1 − R_rerun | +1.14 [0.03, 1.45] | +1.22 [0.80, 1.53] | −0.035 [−0.062, −0.011] | −0.032 [−0.064, −0.000] |
| Ptime2 − R_rerun | +1.07 [0.05, 1.45] | +1.24 [0.73, 1.70] | −0.081 [−0.123, −0.033] | −0.085 [−0.128, −0.036] |
| Ptime3 − R_rerun | +1.12 [0.07, 1.51] | +1.36 [0.86, 1.80] | −0.061 [−0.104, −0.010] | −0.060 [−0.103, −0.009] |
| Pvol − R_rerun | +1.20 [0.18, 1.55] | +1.45 [0.95, 1.86] | −0.053 [−0.095, −0.007] | −0.051 [−0.098, +0.001] |
| Ptime2 − R_seed1 | −0.07 [−0.48, 0.31] | +0.01 [−0.41, 0.44] | −0.046 [−0.078, −0.009] | −0.053 [−0.077, −0.023] |
| Ptime3 − R_seed1 | −0.01 [−0.38, 0.35] | +0.13 [−0.27, 0.54] | −0.026 [−0.055, +0.010] | −0.028 [−0.055, +0.007] |
| Pvol − R_seed1 | +0.06 [−0.29, 0.40] | +0.23 [−0.18, 0.64] | −0.018 [−0.049, +0.016] | −0.020 [−0.052, +0.020] |

The q60 rows (sweep) are within 0.005 of these.

### 7c. Strata (paired vs R_rerun, m60; `final.json` → `paired.<arm>.<group>`)
- **EF tertile** (cuts at 59.0 / 65.9 % GT EF, 60 subjects each).
  - P's |ΔEF| is better in the low tertile: Ptime3 −0.61, Pvol −0.40, Ptime2 −0.71 [−1.42, −0.07].
  - It is worse in the high tertile: Ptime3 +0.62 [0.11, 1.18], Pvol +0.58 [0.09, 1.09], Ptime2 +0.56.
  - In the high tertile the signed EF error is −1.8 pp. P under-reads high EF, which is the slope deficit.
  - R_seed1's high-tertile |ΔEF| is +0.32 [−0.04, 0.70].
  - The PSNR and NMAE gains hold in every tertile, except Ptime2's mid tertile (PSNR −0.05, n.s.).
- **Source.**
  - The heart-PSNR gain is largest on ACDC (Ptime3 +1.10, Pvol +1.29; R_seed1 +0.73) and positive in every
    source for Ptime3 and Pvol.
  - Ptime2 is n.s. on cmrx2023/2024/2025 and mnms.
  - |ΔEF| is worst on mnms (Ptime2 +0.97 [0.16, 1.82]; Ptime3 +0.43 and Pvol +0.63, both n.s.).
- **Unflagged only** (177 subjects): identical to all within 0.03.
- **Cycle part** (`cycle_parts.png`, per-target, by time2 φ).
  - Ptime3 and Pvol gain PSNR in every part, most at ED (+0.7 / +0.9 dB) and ES (+0.6 / +0.8 dB), and cut the
    LV error by 2–4 % of the GT range in every part.
  - Ptime2 loses in early diastole (PSNR −0.21, LV error +1.0) and late diastole (LV error +2.0). Linear-time
    φ mislabels the refill; Ptime3's 0.75 anchor fixes it.

### 7d. Counterfactual (Pvol, part 0 of all 10 cohorts: 5 sources × both rhythms; 124 records)
- **x60** (partner's inputs, own φ), 120 pairs:
  - r with the partner's GT EF: 0.97. r with own GT EF: −0.45.
  - MAE vs partner: 2.9 pp. MAE vs own: 13.8 pp.
  - 82 % of records are closer to the partner; 93 % for pairs more than 10 pp apart (n = 54, r_partner 0.97).
  - Regression on (partner, own) GT EF: 0.95 / 0.02.
- **q60s** (static inputs) vs q60 (real inputs), same 124 records:
  - Mean EF 37.7 vs 60.8 (GT 62.0).
  - r with GT EF: 0.47 vs 0.96.
- The 6/10 partial run (2026-12-13, 58 records) gave the same picture: r_partner 0.95, own weight 0.23,
  q60s EF 41.6.
- Ptime2 and Ptime3 have one task each (acdc_af60, 7 records) with the same picture: x60 r_partner 0.96 and
  r_own −0.84 / −0.82; q60s EF 42 / 44 vs q60 60.
- n_unscorable = 0.
- **INFERENCE:** EF is read from the input motion, not synthesised from φ. φ only picks where in the input's
  cycle to read out. The own-EF weight is 0.02. The static-input EF of 38 % shows a φ-driven prior that
  only appears when the inputs carry no motion.

## 8. Verdict
**By the docs/145 §6 rule as written, P does not replace R** (MEASURED). All three P arms fail item 2 (EF bias
and slope) against R_rerun. Every other item passes with margin, and P is better on PSNR, motion PSNR, NMAE and
EDV.

The rule failure needs two qualifications:
1. **The bias item is not informative here (MEASURED).**
   - R_seed1, a second seed of R itself, fails it by the same amount.
   - Against R_seed1, all P arms have |bias| change within ±0.25 pp.
   - R_rerun's near-zero bias is a favourable draw. The 0.5 pp margin is below R's seed spread.
2. **The slope item.**
   - Ptime2 is significantly lower than both R seeds (−0.05 to −0.085). Ptime2 is inferior.
   - Ptime3 and Pvol are −0.05 to −0.06 vs R_rerun (CI excludes 0) but −0.02 to −0.03 vs R_seed1 (CI includes
     0), while R's two seeds differ by 0.035.
   - INFERENCE: Ptime3 and Pvol sit at or just below the low end of R's seed range. One P seed cannot say
     whether the gap is real.

EDV / ESV (MEASURED, m60, pooled; Pvol − R_rerun paired):

| arm | EDV bias | \|EDV\| | ESV bias | \|ESV\| | EF bias |
|---|---|---|---|---|---|
| R_rerun | +4.14 | 8.24 | +2.33 | 3.36 | −0.17 |
| R_seed1 | −0.11 | 7.21 | +2.30 | 3.21 | −1.41 |
| Pvol (m60) | +0.51 | 6.33 | +2.48 | 3.04 | −1.56 |
| Pvol (sweep) | +0.58 | 6.28 | +2.52 | 3.06 | −1.57 |

Paired Pvol − R_rerun:
- EDV bias −3.64 [−4.62, −2.65].
- ESV bias +0.15 [−0.72, +0.85].

R_rerun's near-zero EF bias comes from its EDV overshoot offsetting the ESV over-read that every model shares.
Pvol's −1.6 pp EF bias is that shared ESV error left uncancelled. It is not a P deficit.

**Decision (user, 2026-12-13): Pvol replaces R.**
- Item 6 is accepted. Deployed P sweeps φ ∈ [0, 1) and has no real time axis, so real-time VTC and per-beat
  output are given up.
- The matched VTC/NMAE numbers above need GT timing (the 60 GT targets mapped to φ through the subject's own LV
  curve). They are not a deployable metric for any P arm.
- Pvol's sweep curve shape is fixed by its φ definition, so EF is all it gives. Ptime3's sweep gives only a
  landmark-warped curve.
- With VTC given up, the arm with the best images, EDV and EF slope wins, and that is Pvol.

### 8b. Second Pvol seed (Pvol_seed1, 2026-12-15)
Same recipe, `--seed 1`, 30k steps on gl1712; same N=60 full eval (Task114, 180 subjects, 30/30 tasks).
Last val PSNR (N=60) 30.32 vs 30.28 for Pvol. All numbers MEASURED, m60, paired subject bootstrap.

| arm | slope af60 / hrv60 | bias af60 / hrv60 | \|ΔEF\| | heart PSNR | NMAE | EDV / ESV bias |
|---|---|---|---|---|---|---|
| R_rerun | 0.997 / 0.985 | +0.06 / −0.41 | 2.87 | 30.06 | 5.78 | +4.14 / +2.33 |
| R_seed1 | 0.962 / 0.954 | −1.20 / −1.63 | 3.03 | 30.28 | 5.52 | −0.11 / +2.30 |
| Pvol | 0.944 / 0.934 | −1.26 / −1.86 | 3.06 | 30.64 | 4.19 | +0.51 / +2.48 |
| Pvol_seed1 | 0.920 / 0.907 | −0.43 / −1.12 | 2.68 | 30.51 | 4.23 | +0.21 / +1.20 |

- Pvol_seed1 − R_rerun: PSNR +0.45 [0.36, 0.55], NMAE −1.55 [−1.84, −1.27], |EDV| −1.97 [−2.79, −1.20],
  |ΔEF| −0.19 [−0.51, +0.11], slope −0.077 / −0.078 (CI excludes 0), |bias| +0.37 (n.s.) / +0.72.
- Pvol_seed1 − R_seed1: slope −0.042 / −0.046 (CI excludes 0); |bias| −0.76 / −0.51 (better).
- Rule (§6 items 1–4) for Pvol_seed1: fails 2_bias and 2_slope, passes the rest. Same pattern as Pvol.
- **Verdict on the slope:** seed spread is 0.035 (R) and 0.024 (Pvol); seed-mean slopes are 0.980/0.970 (R)
  vs 0.932/0.921 (Pvol). Both Pvol seeds are below both R seeds, so the ≈ −0.05 slope gap is real
  (INFERENCE from two seeds per arm). In EF terms: Pvol under-reads high EF a little (§7c). EF bias and
  |ΔEF| vary by seed and are not worse than R.
- Analysis note: on 2026-12-15 split v3 (docs/147 §15, another branch) moved 17 test subjects' bundles to
  `eval60_full/*/_excluded_v3`. `phase_compare.py` now falls back to that path, so this doc stays on v2
  (n = 180). Re-running the old 5-arm compare reproduces `final_cf10.json` exactly.

### 8c. Item 5: MIITT real RT (2026-12-16)
`latent/eval_miitt_rt.py` (brought from 57dc635, plus a P mode): the 180 RT frames are cut into 3 non-overlapping
60-frame windows (all planes the same range, no frame marked); each window is one 24-φ sweep → one EF. Task114
seg, as R's run (`temp/owned1/miitt_rt`, R = `R_v2`); gated EF re-segmented here is identical (60.2 / 71.4 / 45.4).
Output `temp/p146/miitt_P/rows.json`. MEASURED:

| subject | gated | R (120 targets) / R per-beat | Pvol w0 / w1 / w2 | Pvol_seed1 w0 / w1 / w2 |
|---|---|---|---|---|
| Volunteer1 | 60.2 | 54.6 / 54, 50 | 54.3 / 53.7 / **48.1** | 55.9 / 55.2 / **50.5** |
| Volunteer2 | 71.4 | 71.4 / 67–71 | 71.7 / 72.4 / 71.9 | 71.8 / 72.2 / 72.3 |
| AF patient | 45.4 | 48.1 / 48, 39, 47 | 51.8 / 49.6 / 48.6 | 51.7 / 51.4 / 49.8 |

- Heart holes: 0 for every P sweep volume. ✓
- EF within 7 pp of gated: Volunteer2 and the AF patient pass in every window. Volunteer1 fails in window 2
  (−12.1 / −9.7; EDV 118–124 vs 132–140 in w0/w1); w0/w1 pass (−4.2 to −6.5). R is −5.6 on the same subject.
- AF patient inside R's per-beat range (39–48 %): no. P gives 48.6–51.8, at or just above the top; R's
  own 120-target EF is 48.1, gated 45.4. P is 3–6 pp above gated, R 2.7.
- Seeds agree (≤ 2.4 pp per window).
- Item 5 as written: **fails** (Volunteer1 window 2; AF patient above R's range). The misses are small and
  concern one window and one patient; n = 3. **INFERENCE:** a 60-frame window is ~1.5 s of one slice's
  acquisition, so window-to-window EF varies with what that window caught (Volunteer1 w2 loses EDV); R hides this
  by averaging over 120 targets. Averaging P over windows gives 52.0 / 53.9 (V1), 72.0 / 72.1 (V2),
  50.0 / 51.0 (AF), vs R 54.6 / 71.4 / 48.1.

Open:
- None for this study. P has no per-beat output (item 6, accepted).

### 8d. Is there a better φ normalisation? (3-agent debate, 2026-12-16)
Questions (user): at equal φ_vol, do RV / atria / diastolic sub-phases line up across subjects; does the
diastasis plateau (LV flat → many times share one φ) matter, and should φ be stretched there?
Debaters: A physiology / label design, B ML identifiability, C skeptic; 2 rounds; read-only probes on gl1712.
- **Diastasis is ~1 of 12 gated phases** (A, MEASURED on 898 curves: diastolic steps with LV change < 5 % SV,
  mean 1.04 / subject; none in 333). Flat-diastole targets are **1.8 %** of the 21,600 test targets (C, MEASURED;
  re-run by me, identical). There Pvol loses to Ptime3: −0.15 [−0.31, +0.01] / −0.25 [−0.40, −0.10] dB
  (seed 0 / 1), still +0.69 dB over R_rerun; elsewhere Pvol leads Ptime3 by +0.1–0.2 (late diastole +0.19 /
  +0.10, steep diastole +0.21 / +0.15). Whole-cycle cost ≈ 0.006 dB (INFERENCE: 1.8 % × ~0.3 dB), ~30× below
  the 0.2 dB seed floor. EF cannot move: the sweep reads only ED (f = 1) and ES (f = 0).
- **Within-subject vs cross-subject:** vol is the least injective label (B, MEASURED on 15 subjects:
  dTarget/dφ CV 1.23 vs 0.28 for time2; whole-heart image keeps changing in diastasis at 0.5–0.9× the mean
  rate) yet ranks best on PSNR, so cross-subject consistency of φ, not within-subject resolution, is what the
  label ranking tracks (INFERENCE, 3 labels).
- **RV:** at fixed φ_vol the cross-subject SD of the RV fill fraction is 0.135; an LV+RV volume label (bivol)
  would cut it to 0.082 at an LV cost of 0.001 → 0.062 (A, MEASURED, 75 CMRx subjects). But no RV deficit
  shows in existing outputs: RV Dice Pvol − R_rerun ≥ 0 in every cycle part, +0.014 [+0.005, +0.027] at ES in
  the 33 subjects whose RV and LV end-systole differ; Pvol − Ptime3 ≈ 0 everywhere (C, MEASURED, Task114
  label 3, 10,800 af60 targets).
- **Fold:** vol runs backward (diastolic LV drop > 0.05 SV) in ~4 % of subjects (A / B, MEASURED).
- **Consensus (all three, round 2): keep Pvol.** Optional cheap fix: make f monotone within each half
  (cumulative max) for the ~4 % fold cases. No vol+arc arm (B withdrew it: 1.8 % share). No bivol retrain
  unless an RV-mask PSNR check shows a deficit. Residual risk (INFERENCE, untested): real-time scans at low
  heart rate have longer diastasis than 12-phase gated cine; that would show as late-diastole blur, not EF error.

### 8e. Does the model put the same LV state at the same φ? (2026-12-16)

Measured on the deployable sweep (q60, af60, 180 test subjects), Task114 LV of every output, normalised per
subject (`latent/scripts/phase_align_fig.py` → `temp/p146/figs/phi_alignment_model.png`):

| | Pvol | Pvol_seed1 | GT targets at their label φ (control) |
|---|---|---|---|
| ES at φ = 0.5 ± 1/24 | 97 % | 98 % | n/a |
| ED at φ = 0 ± 1/24 | 100 % | 99 % | n/a |
| SD across subjects (fill fraction) | 0.066 | 0.065 | 0.075 |
| mean curve vs definition | up to +0.11–0.15 | same | 0.017 |

- ED and ES land at the right φ, and the subject spread matches the GT's own spread.
- The model's mean curve bends toward the two slow states. Near ED (φ 0.1–0.2 and 0.75–0.85) it is
  0.11–0.15 above the definition, so the LV is under-contracted. Just before ES it is 0.05–0.07 below.
  Both seeds show the same pattern; the GT control does not, so the bias comes from the model.
- Training targets are drawn uniformly in time, so φ piles at ED (×1.2–1.5) and ES (×2.2–2.9). The middle of
  each stroke gets only ×0.6 (train 628, measured). The pile-up fits the bias (INFERENCE, not tested).
- Training and eval GT at fractional positions is a linear blend of two acquired phases, for R and P alike
  (`latent/train.py` `render_frac` / `oracle_episode`).

### 8f. Arm Pvol_int (2026-12-16; result 2026-12-18)

**Result (MEASURED, 2026-12-18): Pvol_int is not better than Pvol. Keep Pvol (simpler).**
- Same full eval as §7 (N = 60, 180 subjects × 2 rhythms, Task114 seg, 30/30 tasks, 360/360 EF rows).
  Paired vs R_rerun: `temp/p146/phase_cmp/final_int.json` (arms R_rerun, Pvol, Pvol_seed1, Pvol_int; Pvol rows
  reproduce `final_s2.json` exactly).
- m60 absolute (Pvol / Pvol_seed1 / Pvol_int): |ΔEF| 3.06 / 2.68 / 3.05; slope af60 0.944 / 0.920 / 0.904,
  hrv60 0.934 / 0.907 / 0.895; heart PSNR 30.64 / 30.51 / 30.49; |EDV| 6.33 / 6.27 / 6.47 ml;
  |ESV| 3.04 / 2.56 / 3.32 ml. R_rerun: |ΔEF| 2.87, slope 0.997 / 0.985, PSNR 30.06, |EDV| 8.24, |ESV| 3.36.
- Pvol_int − R_rerun, paired mean [95 % CI]: |ΔEF| (sweep q60) +0.14 [−0.18, +0.48] n.s.; |EDV| −1.77
  [−2.51, −1.07]; |ESV| −0.04 [−0.85, +0.62] n.s.; heart PSNR +0.44 [+0.35, +0.53]; motion PSNR +0.42
  [+0.32, +0.51]; holes 0. Rule §5: fails item 2 (bias, slope) like Pvol and Pvol_seed1; passes the rest.
- vs the two Pvol seeds: inside their range on |ΔEF| and PSNR; EF slope 0.012–0.04 lower than both, |ESV|
  gain over R gone (Pvol seeds −0.3 / −0.8 ml). Seed spread is ~0.025 on slope, so "worse" is not
  established, but nothing is better. Ignore the matched VTC NMAE here (§4: GT timing + label leak).
- Not done: integer-phase-target-only PSNR, §8e φ-alignment figure, slope bootstrap, direct Pvol_int − Pvol pairing.
- The sampling weight (u ~ U[0,1) vs uniform over the 12 phases) and the no-blend GT changed together; no arm
  isolates either (a "12 phases uniform" arm would).
- Figures (`temp/p146/figs/`): `pvol_int_vs_R/R_vs_Pvol_int_bars_min.png` (R vs Pvol_int bars, from
  `temp/p146/bars_r_vs_int_min.py`), `pvol_int_vs_R/{paired_effects,ef_scatter,cycle_parts,counterfactual}.png`
  (`phase_figs.py --final final_int.json`); φ-sweep GIFs `sweep_int_{0.1,0.01}/pvol_int_sweep_{ACDC_patient102,MNMs_A1K2P5}.gif`
  (`phase_sweep_gif.py --name Pvol_int`): smooth in φ (0.01-step max |ΔV| ≈ 2× mean), φ 0 vs 1 ≤ 0.0004.

Design (2026-12-16):

Pvol with one change, `--target int` (`latent/train_splat.py` `int_target`, `latent/phase_label.py`
`int_phase`):
- The target is an acquired phase, so the GT is not blended.
- To pick it, draw u ~ U[0, 1) and take the phase whose vol-label φ is circularly nearest u. The condition
  is that phase's own φ.
- Inputs, label definition, model, seed 0 and 30k steps are the same as Pvol. Val is unchanged
  (blended-target episodes), so best.pt selection stays comparable.
- Measured on all 898 curves: the share of trained labels in the mid-stroke φ ranges is 0.53. Picking
  among the 12 phases uniformly gives 0.40, and a perfectly uniform φ would give 0.60. Twelve points
  per subject cannot reach 0.60.
- Tests: `latent/test_phase.py` `test_int_phase` and `test_int_target` (the GT equals the acquired phase,
  φ equals its label, inputs are untouched), 11/11 pass.
- Run: `temp/p146/vote/Pvol_int_s30000` (gl1712).
- Judged by the §8e figure, the §7b rule vs Pvol / Pvol_seed1, and the score on integer-phase targets only.

**Future TODO (user decision 2026-12-16, after Pvol_int):**
- Rebuild the LV-curve table with CineMA-acdc.
- QC the train split visually: v3 QC'd val/test only. Write the result as a new v4 and leave v3 alone.
- Then add the monotone fix (§8d) and re-check backward φ runs.

**Update 2026-12-18 — split v4 built (main-repo docs/149, branch `data/split-v4`):**
- Found while checking the train cines: many 12-frame cines (mostly CMRxRecon2025) do not close into one cycle (t11 stops before the LV refills, or the cine starts at ES), so the hrv/af t11 → t0 join and φ near the wrap are not a real heart. An original-data property (sha256-verified re-download).
- `pooled_curated_v4.txt` = v3 minus 106 subjects with \|f(t11) − f(t0)\| ≥ 0.6 on the CineMA-acdc LV curve → 550 / 75 / 144. Threshold chosen by eye with the user.
- The CineMA LV curves of all 875 v3 subjects are in `training/splits/cycle_check_v3_cinema.csv` (data/split-v4) — usable for the CineMA φ table (item 1).
- Still open: the segmentation-quality visual QC of train (item 2's v3-style QC) was NOT done; v4 only removes non-closing cines. All results above are v2 / Task114.

### 8g. CineMA φ (Pvol_cin) and split v4 (Pvol_cin_v4) (2026-12-22)

**Decision (user, 2026-12-23): CineMA for φ and for scoring, and split v4, from here on.** `Pvol_cin_v4` is the
current model.

- `Pvol_cin` = Pvol with the φ table from CineMA-acdc LV curves (`latent/phase_lv_curves_cinema.json`).
- `Pvol_cin_v4` = Pvol_cin trained on split v4 (550 subjects instead of 628).
- Same seed 0, 30k steps and full eval as §7 (180 v2-test subjects × 2 rhythms, N = 60), **scored with Task114**
  so that they pair with the earlier arms. Do not mix these numbers with CineMA-scored tables.

m60 absolute, 180 subjects:

| arm | \|ΔEF\| | slope af60 / hrv60 | heart PSNR |
|---|---|---|---|
| Pvol | 3.06 | 0.944 / 0.934 | 30.64 |
| Pvol_seed1 | 2.68 | 0.920 / 0.907 | 30.51 |
| Pvol_cin | 2.84 | 0.93 / 0.93 | 30.74 |
| Pvol_cin_v4 | 2.87 | 0.923 / 0.912 | 30.57 |

Paired mean [95 % CI]:

| metric | Pvol_cin − Pvol (180) | Pvol_cin_v4 − Pvol_cin (v4 test, 144) |
|---|---|---|
| \|ΔEF\| pp | −0.21 [−0.36, −0.06] | +0.05 [−0.12, +0.24] |
| \|EDV\| ml | −0.58 [−0.95, −0.22] | +0.12 [−0.24, +0.50] |
| \|ESV\| ml | −0.25 [−0.43, −0.08] | +0.25 [+0.05, +0.47] |
| VTC NMAE pp | – | +0.33 [+0.21, +0.45] |
| heart PSNR dB | +0.10 [+0.05, +0.16] | −0.15 [−0.18, −0.11] |
| motion PSNR dB | +0.10 | −0.14 [−0.17, −0.11] |
| holes | 0 | 0 |

- **φ source:** no loss detected; do not claim a gain. Against Pvol_seed1 instead of Pvol, |ΔEF| is +0.17
  [−0.03, +0.36] and PSNR +0.23 dB. Only |EDV| (−0.58 ml) is larger than the Pvol seed gap (0.06 ml).
- **NMAE favours every P arm over R / C2:** the matched query φ is the subject's GT LV fraction (§9). Scoring with
  CineMA what was trained with CineMA φ makes this coupling stronger. Compare across model families on sweep EF.
- **`Pvol_cin_v4` is not purely v4-trained:** it starts from the 224 checkpoint trained on a v2-based split, and its
  best.pt was picked on v2 val (90), 15 of which are not in v4. From `Pvol_cin_v5` on, val is v5 too.
- **v4:** the PSNR and |ESV| losses are about seed size (Pvol_seed1 vs Pvol on the same 144: 0.11 dB, 0.47 ml).
  The NMAE loss is larger than that seed gap (0.04). HYPOTHESIS: fewer training subjects; no arm isolates it and
  v4 has one seed. v4 is adopted because its GT cines close into a cycle, not for a score gain.
- Files: `temp/p146/phase_cmp/final_cin.json`, `final_cin_v4.json`; v4-test subset `temp/p146/cmp_v4_subset.py`.
- **Split v5 for future training** = v4 minus 32 train subjects whose CineMA GT segmentation, hence φ label, is
  wrong (visual QC): 518/75/144, val/test identical to v4. `Pvol_cin_v4` was trained WITH these 32; no arm is
  trained on v5 yet, so the effect is not measured.
- **Code defaults from 2026-12-23:** `train_splat --phase` uses the CineMA table, `--train-split` and `--val-split`
  split v5 (arm `Pvol_cin_v5`). `vote_train.sh` pins the older arms to what they were trained on. Checkpoints without
  `phase_table` in `args.json` still evaluate with the Task114 table.
- **Scoring from 2026-12-23:** `vote_eval_full.sh` / `phase_static.sh` segment with CineMA-acdc into
  `ef_seg_cinema_acdc/`, `ef_cinema_acdc/`, `cf60_seg_cinema_acdc/`; `merge` and `phase_compare.py` read those by
  default and report the v5 test (144). Except `Pvol_cin_v4` (next item), every arm in this doc has only Task114 scores: read them with `merge --ef ef` / `EF_DIR=ef`.
- **`Pvol_cin_v4` re-scored with CineMA (2026-12-23, v5 test, 144 subjects × 2 rhythms, N = 60; same bundles and scorer
  for every row):**

  | arm | \|ΔEF\| | EF slope | EF bias | VTC NMAE | heart PSNR |
  |---|---|---|---|---|---|
  | Pvol_cin_v4, matched φ | 3.21 | 0.892 | −1.79 | 4.20 | 30.15 |
  | Pvol_cin_v4, 24-φ sweep (no GT timing) | 3.23 | 0.893 | −1.89 | – | – |
  | C2 (latent fusion) | 3.24 | 0.975 | −2.01 | 5.04 | 29.73 |
  | R | 3.62 | 0.923 | −2.62 | 5.18 | 29.92 |
  | L | 3.18 | 0.966 | −1.79 | 5.37 | 30.08 |

  Paired \|ΔEF\| of matched φ: vs C2 −0.04 [−0.48, +0.41], vs L +0.03 [−0.33, +0.40], vs R −0.42 [−0.76, −0.07]; sweep vs
  C2 −0.01 [−0.45, +0.44]. So \|ΔEF\| ties C2 and L, with the lowest EF slope of the four (no CI computed). NMAE favours
  it partly by construction (§9). Files: `temp/p146/vote_full/Pvol_cin_v4/summary_v5_cinema_acdc.json`.

### 8h. Splat gradient fix, used from Pvol_cin_v5 on (2026-12-24)
- **Problem:** `vote()` divides by the summed weight + 1e-20, so a pixel bordering an empty voxel can get a huge
  gradient (norms up to about 1e17). Clipping to norm 1 then removes the real signal of that step (3–5 % of steps,
  early and late).
- **Fix:** voxels with summed weight below `W_GRAD = 1e-3` pass no gradient (`latent/splat_v0.py`). Output values are
  unchanged. **Every arm before `Pvol_cin_v5` was trained without it.**
- **A/B (MEASURED):** Pvol_cin_v5 settings, 2,000 steps, seed 0, all 75 v5 val subjects, heart PSNR, paired:

  | | off | on | on − off [95 % CI] |
  |---|---|---|---|
  | N = 60 | 25.07 | 25.10 | +0.03 [−0.05, +0.09] |
  | N = 12 | 21.84 | 22.08 | +0.23 [+0.18, +0.30] |
  | heart holes, N = 12 | 1.55 % | 0.84 % | |
  | steps with gradient norm > 1e3 | 57 | 0 | |
  | max gradient norm | 1.3e16 | 429 | |

- **Limits:** about 7 % of a full training, one seed, EF not measured. It shows no harm, not a proven gain.
- Files: `temp/p146/gradfix_ab/{off,on}/`. Test: `latent/test_splat_grad.py`.

## 9. Caveats
- The matched query uses GT timing (and, for Pvol, the GT volume fraction).
- The sweep has a +0.4 pp offset.
- Motion PSNR absolute values are not comparable.
- q60s is out of distribution.
- Mirrored-EF partners in mid ranks are close in EF, so x60 is also reported for pairs more than 10 pp apart.
- The segmenter is Task114 only, except the CineMA re-score of `Pvol_cin_v4` in §8g.
- One training seed per P arm, and two R seeds that disagree on EF bias and slope by about the rule's margin.
- The counterfactual runs on Pvol only, part 0 of each cohort (Ptime2/Ptime3: one task each).
- Matched NMAE for Pvol is partly given by its φ, which is the GT volume fraction. Every arm's matched query
  uses GT information (R gets the real target frame), so PSNR comparisons are like for like.
