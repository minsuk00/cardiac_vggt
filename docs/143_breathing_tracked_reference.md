# 143 — Breathing-tracked reference frame (Rclean vs R_rerun), single-variable test

> **TL;DR & takeaway** (2026-11-21→23, worktree `../vggt-iter2`, goal 8; follows docs/138, docs/142 §10b)
> - **Question:** arm R's anchored reference frame (plane `D//2`, frame `f_ref`) is breathing-shifted in train and
>   eval. Does a breathing-tracked (unbreathed) reference, in BOTH training and inference, help? One change vs the
>   control R_rerun (same init, seed 0, 30k steps, code path); only `bundle[f_ref, ref]` differs.
> - **Verdict: NO-GO by the pre-registered gate.** At N=60, Rclean@clean vs R_rerun@normal (n = 20 test subjects):
>   **VTC NMAE −1.12 pp [−1.77, −0.48], 85 % better** and **heart PSNR +0.48 dB [+0.31, +0.63], 85 % better** both
>   pass, but **|dEF| +1.03 pp worse [+0.23, +1.90]** (30 % better) fails the "|dEF| not worse" clause.
> - **Why EF gets worse (MEASURED decomposition, cause HYPOTHESIS):** EF = (max − min)/max of the 60-frame LV curve.
>   R_rerun over-estimates the curve maximum by +4.1 ml, which cancels its +2.4 ml over-estimated minimum
>   (under-contraction) → EF bias only −0.5 pp. A clean reference removes the max overshoot (−0.1 to −0.5 ml) but not
>   the under-contraction, so EF bias becomes −2.0 to −2.5 pp. R's good |dEF| was partly a cancellation; the curve
>   itself (VTC) is better with a clean reference.
> - **Where the gain sits:** (iii) input only (frozen R, clean ref) gives +0.22 dB, concentrated on targets whose
>   reference was shifted > 6 mm (+0.51 dB; ≤ 1 mm: +0.01) — the reference's breathing does cost accuracy.
>   (ii) retraining on top of that gives VTC −0.67 pp [−1.27, −0.10], +0.26 dB, |dEF| tie (+0.07), uniformly over
>   |dz_ref| strata. Both carry gain at N=60; neither fixes EF.
> - **Caveats:** at N=12 the package is not better (|dEF| +1.67 pp, VTC +0.37 pp, PSNR +0.17 test / −0.29 val);
>   Rclean depends on the clean reference (fed a breathed one at N=12: −0.55 dB, −1.12 dB when |dz_ref| > 6 mm).
>   One seed per arm (seed noise ≈ 0.65 pp NMAE, docs/142 §10b). A breathing-tracked reference is an acquisition
>   assumption (e.g. a navigator-triggered slice), not something the current pipeline has.

## 1. Setup

- **Model:** arm R (docs/138: latent-fusion trunk, 224 px, DPT Δ + confidence, real-pixel splat, `--sample rand`),
  init `scratch/logs/210823345_burst1noreg224dmax15_curatedv2/ckpts/checkpoint_last.pt`.
- **Change (`--ref-clean`):** after the episode is drawn (no extra RNG draw), the anchored frame is re-rendered at
  zero displacement: `bundle[f_ref, ref] = render_frac(..., zeros, ...)` (`latent/train.py` `oracle_episode`), in
  training and in val. Eval (`latent/eval_vote.py --ref-clean`): `ph[t, ref] ← gt[t][ref]` for the target only,
  restored after use; asserts that only `[t, ref]` differs and that `ph` is unchanged at the end of each subject.
- **Stage 1 tests (`latent/test_ref_clean.py`, 6 passed):** (a) same seed → episodes identical except
  `bundle[f_ref, ref]`, same next RNG draw; (b) that frame = unbreathed GT plane (worst 1.4e-5); fault injections
  (leak to a neighbour plane, extra RNG draw, no-op, wrong phase) each caught. (c) the current tree reproduces
  R_rerun's step-25 loss (0.028987540 vs 0.028987542), same k/D, 15.7 GB.
- **Runs:**

| | job | out | wall | mem |
|---|---|---|---|---|
| R_rerun (control) | 65473007 | `temp/owned1/vote/R_rerun` | — | — |
| Rclean | 66577010 (spgpu2, gl1707) | `temp/owned1/vote/Rclean_s30000` | 19.4 h | 20.3 GB |

  Both evaluated at `best.pt` (selected by val PSNR at N=12 during training, as R_rerun).
- **Eval (inline on gl1708, `latent/refclean_eval.sh`):** 20 test subjects × af60/hrv60 bundles, every frame a
  target, arms m60/m12 (+ frame); nnU-Net seg (masks kept on GPFS in `<cell>/ef_seg`, 9600 each) → `latent.ef_score_gt`;
  90 val at N=12/60 (+ stratified 30). Every cell: 40/40 test, 90/90 val, 20+20 EF rows, no OOM/Traceback.
  R_rerun@normal reproduces the original `iter_eval3/R_rerun` eval exactly (all paired diffs 0.000).
- **Cells** (`temp/owned1/iter_eval3/`): RN = `R_rerun_normal`, RC = `R_rerun_clean`, CN = `Rclean_normal`,
  CC = `Rclean_clean`. Analysis: `latent/scripts/refclean_gate.py` → `temp/owned1/iter_eval3/refclean_gate.json`.
  Per subject = mean over af60/hrv60; CI = 10k bootstrap over subjects.

## 2. 2×2 summary (test, MEASURED)

**m60**

| cell | \|dEF\| pp | VTC NMAE % | EF bias af/hrv | EF slope af/hrv | Dice ED | Dice ES | heart PSNR | holes |
|---|---|---|---|---|---|---|---|---|
| R_rerun @ normal (RN) | **2.42** | 5.65 | −0.43 / −0.62 | 1.06 / 1.04 | 0.958 | 0.939 | 30.71 | 0 |
| R_rerun @ clean (RC) | 3.38 | 5.20 | −2.14 / −1.89 | 1.08 / 1.03 | 0.959 | **0.950** | 30.93 | 0 |
| Rclean @ normal (CN) | 2.69 | 5.17 | −1.28 / −1.42 | 1.02 / 1.01 | 0.961 | 0.936 | 30.79 | 0 |
| Rclean @ clean (CC) | 3.45 | **4.53** | −2.46 / −2.58 | 1.04 / 1.02 | **0.964** | 0.943 | **31.19** | 0 |

**m12**

| cell | \|dEF\| pp | VTC NMAE % | EF bias af/hrv | EF slope af/hrv | Dice ED | Dice ES | heart PSNR | holes |
|---|---|---|---|---|---|---|---|---|
| RN | **4.12** | **6.40** | −1.38 / −0.02 | 0.86 / 0.85 | 0.913 | 0.882 | 26.28 | 0.003 |
| RC | 5.83 | 6.77 | −3.93 / −2.39 | 0.96 / 0.93 | 0.916 | 0.885 | **26.56** | 0.003 |
| CN | 5.34 | 6.79 | −0.80 / −0.49 | 1.04 / 0.93 | 0.896 | 0.864 | 25.73 | 0.002 |
| CC | 5.79 | 6.77 | −4.11 / −3.54 | 1.03 / 0.95 | 0.906 | 0.888 | 26.45 | 0.002 |

(The higher training-val hole fraction of Rclean, 0.0024 vs 0.0001 at N=12 on 30 val, does not appear on test.)

## 3. Paired comparisons (test, B − A, mean [95 % CI], % subjects better)

| comparison | arm | VTC NMAE pp | \|dEF\| pp | heart PSNR dB | Dice ED | Dice ES |
|---|---|---|---|---|---|---|
| (i) package: CC − RN | m60 | **−1.12 [−1.77, −0.48] 85 %** | **+1.03 [+0.23, +1.90] 30 %** | **+0.48 [+0.31, +0.63] 85 %** | +0.006 [+0.00, +0.01] | +0.004 [−0.00, +0.01] |
| | m12 | +0.37 [−0.55, +1.35] 30 % | +1.67 [+0.06, +3.11] 15 % | +0.17 [+0.00, +0.33] 65 % | −0.007 | +0.006 |
| (ii) retrain: CC − RC | m60 | −0.67 [−1.27, −0.10] 60 % | +0.07 [−0.86, +1.06] 50 % | +0.26 [+0.11, +0.43] 70 % | +0.005 | −0.007 |
| | m12 | +0.00 [−1.06, +1.10] 55 % | −0.05 [−1.57, +1.33] 35 % | −0.11 [−0.26, +0.05] 35 % | −0.009 | +0.003 |
| (iii) input: RC − RN | m60 | −0.45 [−1.01, +0.13] 60 % | +0.96 [+0.33, +1.71] 20 % | +0.22 [+0.12, +0.31] 90 % | +0.001 | +0.011 |
| | m12 | +0.37 [−0.14, +0.91] 45 % | +1.72 [+0.30, +3.38] 35 % | +0.28 [+0.20, +0.35] 90 % | +0.002 | +0.003 |
| (iv) robust: CN − RN | m60 | −0.48 [−0.95, −0.01] 65 % | +0.28 [−0.50, +1.18] 60 % | +0.08 [−0.17, +0.30] 60 % | +0.003 | −0.003 |
| | m12 | +0.38 [−0.57, +1.34] 40 % | +1.22 [+0.10, +2.32] 25 % | −0.55 [−0.71, −0.38] 5 % | −0.017 | −0.018 |

**Gate (i, m60):** VTC pass (−1.12 ≤ −0.7, CI < 0), PSNR pass (+0.48 ≥ 0.3, 85 % ≥ 70 %), |dEF| not worse FAIL
(CI lower bound +0.23 > 0) → **NO-GO**.

**Val (heart PSNR, B − A):**

| comparison | all 90, N=12 | all 90, N=60 | strat 30, N=12 | strat 30, N=60 |
|---|---|---|---|---|
| (i) CC − RN | −0.29 [−0.52, −0.07] | +0.37 [+0.16, +0.58] | −0.17 [−0.44, +0.14] | +0.53 [+0.25, +0.88] |
| (ii) CC − RC | −0.41 [−0.61, −0.23] | +0.04 [−0.14, +0.21] | −0.19 [−0.42, +0.07] | +0.21 [−0.03, +0.45] |
| (iii) RC − RN | +0.13 [+0.03, +0.23] | +0.33 [+0.19, +0.48] | +0.03 [−0.11, +0.15] | +0.32 [+0.07, +0.64] |
| (iv) CN − RN | −0.75 [−1.00, −0.52] | +0.01 [−0.20, +0.21] | −0.58 [−0.89, −0.29] | +0.20 [−0.01, +0.39] |

## 4. Stratified by the original reference |dz_ref| (test, per target, MEASURED)

Targets: ≤ 1 mm 43 %, 1–6 mm 21 %, > 6 mm 36 % (|dz| of the anchored frame re-derived from each bundle manifest's
breathing model). Per-target heart PSNR and |LV − LV_gt| / LV range (pp), B − A, mean over targets per subject,
bootstrap over subjects.

| comparison | arm | stratum | targets | PSNR dB | % better | LV err pp |
|---|---|---|---|---|---|---|
| (i) CC − RN | m60 | ≤ 1 | 1036 | +0.29 [0.14, 0.45] | 70 % | −1.01 [−1.89, −0.17] |
| | | 1–6 | 504 | +0.40 [0.17, 0.62] | 85 % | −1.51 [−2.66, −0.42] |
| | | > 6 | 860 | +0.76 [0.50, 0.99] | 85 % | −2.96 [−4.92, −1.22] |
| | m12 | ≤ 1 / 1–6 / > 6 | | −0.10 / −0.02 / +0.61 | 40 / 45 / 85 % | +0.15 / −0.25 / +1.45 |
| (ii) CC − RC | m60 | ≤ 1 / 1–6 / > 6 | | +0.28 / +0.26 / +0.24 | 70 / 70 / 70 % | −1.11 / −1.24 / −1.06 |
| | m12 | ≤ 1 / 1–6 / > 6 | | −0.10 / −0.14 / −0.11 | 40 / 30 / 40 % | +0.13 / −0.78 / +0.16 |
| (iii) RC − RN | m60 | ≤ 1 / 1–6 / > 6 | | +0.01 / +0.14 / +0.51 | 60 / 70 / 90 % | +0.09 / −0.27 / −1.90 |
| | m12 | ≤ 1 / 1–6 / > 6 | | +0.01 / +0.11 / +0.71 | 50 / 80 / 90 % | +0.01 / +0.53 / +1.29 |
| (iv) CN − RN | m60 | ≤ 1 / 1–6 / > 6 | | +0.28 / +0.03 / −0.13 | 70 / 55 / 50 % | −1.05 / −0.38 / −0.63 |
| | m12 | ≤ 1 / 1–6 / > 6 | | −0.11 / −0.46 / −1.12 | 40 / 20 / 0 % | −0.03 / −0.26 / +1.20 |

Reading: the input effect (iii) scales with the reference shift (≈ 0 at ≤ 1 mm, +0.5–0.7 dB at > 6 mm), so the
breathed reference does cost the frozen model. The retraining effect (ii) is flat across strata (+0.25 dB at N=60,
−0.1 at N=12): it is not about the reference shift but a different trained model (one seed — could be partly
seed noise). Rclean fed a breathed reference (iv) loses exactly where the shift is large.

## 5. Why |dEF| worsens while VTC improves (m60, test, mean over 40 subject-rhythms)

LV volume errors (pred − GT, ml); EF = (max − min)/max of the 60-frame curve (checked against `rows.json`).

| cell | EDV at GT ED | ESV at GT ES | curve max − GT max | curve min − GT min | signed dEF pp |
|---|---|---|---|---|---|
| RN | +0.63 | +4.68 | **+4.13** | +2.37 | −0.52 |
| RC | −0.86 | +3.59 | −0.12 | +2.95 | −2.01 |
| CN | −1.48 | +4.52 | +1.67 | +2.41 | −1.35 |
| CC | −1.08 | +4.08 | −0.49 | +3.32 | −2.52 |

MEASURED: with the breathed reference, R's curve maximum overshoots the GT maximum by +4.1 ml (while its EDV at the
true ED frame is only +0.6 ml), which inflates EF and offsets the under-contraction at ES. With a clean reference
the overshoot disappears and the under-contraction shows as EF bias −2 to −2.5 pp. HYPOTHESIS (not tested): the
overshoot is breathing-driven volume jitter on individual frames, which a max over 60 frames picks up. If so, the
lower |dEF| of R_rerun is partly a favourable cancellation, and a max/min-robust EF definition would rank the cells
differently — not done here (the gate uses the standing EF rule, `evaluation/` untouched).

## 6. Conclusion

- NO-GO under the pre-registered rule: the breathing-tracked reference improves the volume curve (VTC −1.1 pp) and
  heart PSNR (+0.5 dB) at N=60, but |dEF| worsens by 1.0 pp.
- (iii) input carries a real, shift-dependent PSNR gain (+0.22 dB; +0.51 on > 6 mm targets) but worsens EF.
  (ii) retraining carries VTC −0.67 pp / +0.26 dB at N=60 with EF unchanged; nothing at N=12.
- At N=12 nothing helps, and Rclean is fragile to a breathed reference. The remaining EF error is ES
  under-contraction (+3–5 ml ESV in every cell), which the reference frame does not fix (consistent with docs/142:
  the bottleneck is transferring phase from the reference to the other planes).

## 7. Files

- Code (uncommitted): `latent/train.py` (`oracle_episode(ref_clean=)`), `latent/train_trunk_seq.py`,
  `latent/train_splat.py` (`--ref-clean`, in `ARM_KEYS`), `latent/vote_train.sh` (arm `Rclean`),
  `latent/eval_vote.py` (`--ref-clean`), `latent/test_ref_clean.py`, `latent/refclean_eval.sh`,
  `latent/scripts/refclean_gate.py`.
- Outputs: `temp/owned1/vote/Rclean_s30000/{args.json,log.jsonl,best.pt,last.pt}`,
  `temp/owned1/logs/slurm_vote_66577010.log`, `temp/owned1/iter_eval3/{R_rerun,Rclean}_{normal,clean}/`
  (+ `.driver.log`, `.{test,val}.shard{0,1}.log`), `temp/owned1/iter_eval3/refclean_gate.json`.
