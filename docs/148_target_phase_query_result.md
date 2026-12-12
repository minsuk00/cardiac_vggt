# 148 — Target-phase query (arm P) vs reference frame (arm R): training and full-test result

> **TL;DR & takeaway** — DRAFT, results pending (evals running 2026-12-12). Fill in from
> `temp/p146/phase_cmp/final.json`.

Status: DRAFT. Every number below is a placeholder until the full N = 60 evals finish. The interim look
(2026-12-11, finished tasks only, mostly ACDC) is in §6 and is not the result.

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

Seed-noise floor (MEASURED, R_seed1 − R, m60, 180 subjects):
- Signed EDV error +1.89 ml [1.18, 2.61].
- |ΔEF| −0.14 [−0.37, 0.09].
- NMAE +0.27 [0.13, 0.41].
- Heart PSNR −0.058 dB.
- Motion PSNR −0.054 dB.
- The seed pair passes the rule.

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

## 7. Results
TODO (final.json): rule table per arm; paired table (all, unflagged); strata; counterfactual; figures under
`temp/p146/figs/`.

## 8. Verdict
TODO.

## 9. Caveats
- The matched query uses GT timing (and, for Pvol, the GT volume fraction).
- The sweep has a +0.4 pp offset.
- Motion PSNR absolute values are not comparable.
- q60s is out of distribution.
- Mirrored-EF partners in mid ranks are close in EF, so x60 is also reported for pairs more than 10 pp apart.
- The segmenter is Task114 only.
- One training seed per P arm.
