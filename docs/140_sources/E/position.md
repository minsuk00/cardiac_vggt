# E (Empiricist): ENS residual probe on saved vote outputs

**Verdict: NOT VIABLE as ENS-proper. At most "viable-with-changes" as a cheap gated test that is likely to fail.**
A GT-free residual against the acquired frames does **localize** the vote's error. In every test I ran, though, it is
**not correctable**: it gives a ~1–2 % MAE gain at N=60, where we are already good, and nothing or harm at N≤12, where we are bad. It
does not predict subject |dEF|.

## What is saved (MEASURED by listing)
- `vote_full/{L,C2}/tasks/<cohort>_p*/ef_in/`: for each test subject × each of 60 targets, the heart-ROI-masked
  volumes for `gt`, `frame` (N=1 frames), `m1/m6/m12/m24/m60`.
- `eval60_full/<cohort>/out/<subj>/breath/stack_tXX`: all 60 breathed frames per plane, which are the test-time inputs. Also the masks and the manifest
  (seed → nested window centres, ref plane).
- **Not saved:** per-frame confidence, Δ, provenance, coverage. Candidate (d) "voter variance" is therefore not
  directly measurable. I used two proxies: |m_N − m_prevN| (subset/bootstrap disagreement) and |C2 − L| (candidate e).
- Grid/scale check: the saved `frame` arm at the ref plane equals the breath stack exactly (max |Δ| = 0.0, all 25 subjects).

## Probe 1: does the residual co-locate with the true error |P−G|? (MEASURED)
n = 25 test subjects (3 af60 + 2 hrv60 per source × 5 sources). All 60 targets per subject. Vote arm L. Voxels =
heart-ROI ∩ content. Script: `E/probe.py`; aggregate: `E/agg.py` → `E/agg_n25.txt`. Columns:
- rho: voxel Spearman.
- AUC10: AUROC for top-10 % error voxels.
- prho|grad: rank partial correlation controlling for |∇P|.
- temporal: Spearman across the 60 targets of mean residual vs volume MAE, within each subject.
- |dEF|: Spearman across subjects.

| residual (GT-free) | N=12 rho / AUC10 / prho / temporal / dEF | N=60 rho / AUC10 / prho / temporal / dEF |
|---|---|---|
| (b) mean \|P−frame\| over plane's window | .53 / .80 / .47 / .37 / .18 | .43 / .79 / .35 / **−.51** / −.10 |
| (b') per-voxel min over frames | .50 / .76 / .44 / .59 / .33 | .48 / .77 / .42 / .25 / −.08 |
| (c-ish) \|P−best-matching frame\| per plane | .54 / .78 / .49 / .62 / .24 | **.59 / .83 / .55 / .67** / −.03 |
| (a) ref plane only (vs ref-plane error) | .50 / .78 / – / .55* / .19 | .43 / .75 / – / .19* / .06 |
| (d) \|m_N − m_prevN\| | .49 / .75 / .43 / .04 / .21 | .44 / .75 / .37 / .25 / −.15 |
| (e) \|C2 − vote\| | .53 / **.85** / .46 / **.73** / .25 | .37 / .76 / .27 / .43 / −.11 |
| control \|∇P\| | .32 / .69 / 0 / −.50 / −.02 | .32 / .71 / 0 / −.48 / −.19 |
| control intensity P | .39 / .71 / .31 / .21 / .10 | .42 / .74 / .35 / .02 / −.12 |

\* (a) temporal is ref-plane residual vs whole-volume MAE.

Subject-level rho(residual, MAE) is 0.8–0.99 for **every** feature, including raw intensity. That is a scale confound and
carries no information.

Readout:
1. Real localization signal exists. The best case is (c) at N=60: AUC 0.83, partial 0.55 after removing edges.
2. The un-gated residual (b) is dominated by legitimate motion, as the brief feared: its temporal rho is −0.51 at N=60.
3. **No residual predicts EF error.** Across subjects, |rho| ≤ 0.33 against |dEF| (n=25).
4. At N=12 the strongest signal is decode-vs-vote (e). That only says "C2 differs where the vote is wrong". It does not tell us how to
   fix the vote without importing generated content.

## Probe 2: is the residual *correctable*? (MEASURED)
**Naive residual-minimising step** (TTOP analogue), u ← u + β(B_match − u):
- N=12: MAE +1.0 / +5.4 / +22 % at β = .25 / .5 / 1. At β = .5, 4/25 subjects improve (p=1e-4, worse).
- N=60, β=.25: −1.6 % (22/25 improve, p=8e-6).
- Per-voxel-min target: ≤ 0.2 %.
- This matches ENS's own ablation: residual minimisation does not equal error reduction.

**Pointwise learned corrector** (`E/probe2.py`): quadratic ridge regression on signed G−P, leave-one-subject-out over 25
subjects, 10 targets each.

| features | N=12 MAE vs base | N=60 MAE vs base |
|---|---|---|
| predictor-only (P, \|∇P\|, plane distance) | +2.3 % (2/25 better) | −0.1 % |
| + all residual features | +2.6 % (4/25) | −1.3 % (18/25) |
| + best-match residual only | +2.3 % | **−1.9 % (21/25)** |

Caveat: a pointwise model is a weak lower bound. A spatial CNN could exploit context, for example by shifting an edge.
Still, the residual adds about 1.8 % at N=60 and **nothing at N=12**.

## Why (hypothesis, consistent with the data)
- At N≤12 the error is an **information limit** (docs/138: no frame near the target state, so holes and low EF bias). The
  frame-residual's fixed point is "the nearest acquired frame", not GT. ENS gains most in ill-conditioned problems with an
  **exact** forward operator. Ours has no exact F: phase and breathing of each frame are unknown by contract.
- The vote **already is** the frame-consistency operator. Its learned confidence is a soft match of each frame to the
  target. Re-computing |P − frames| hands the network back information it already used.

## Contract check
- (c) best-matching frame selects a frame by matching the current estimate. That is argmin self-gating inside the loop
  (premise 1, cf. docs/136). It is also the only residual with a useful temporal signal.
- (b) and (b') are uniform and permutation-invariant, but (b) is motion-dominated.
- (e) requires C2, and any intensity correction makes the volume generative, which loses the real-pixel provenance in premise 4.
- A provenance-preserving corrector would have to update per-frame Δ/confidence and re-splat. That means re-running the head on
  N·D frames for each of K steps, which is ~K× the vote's cost at N=60.

## Decisive experiment (cheap; one small training job, no trunk gradients)
1. Freeze L.
2. Dump m12/m24 plus the uniform residual features (b, b') for ~200 train subjects. Optionally include per-frame confidence, which needs a re-run.
3. Train a small 3-D corrector with ENS recipe: K=5 unroll, detached input at each step, β=0.1, MSE on every iterate.
4. Train **an identical control fed a zero residual** (ENS's zero-field ablation). This is the only control that isolates the residual.
5. Evaluate on val at N=12.

**GO** iff, vs. the zero-residual control, the corrector gives:
- heart PSNR ≥ +0.5 dB,
- |dEF| ≥ 0.5 pp lower,
- holes not higher.

**NO-GO** otherwise. Given that the residual adds ≤ 2 % MAE even at N=60 (probe 2), my prior is NO-GO.

## Strongest argument against my position
Both of my correctability probes are pointwise or naive. ENS's gain comes from a deep corrector reading the *spatial
pattern* of r, and a 0.55 partial correlation with AUC 0.83 is plenty of localization for a CNN to act on, for example to
move a misplaced wall. I also never tested residuals against per-frame confidences, because they are not saved. The
zero-residual-control experiment above is the fair test of that claim.
