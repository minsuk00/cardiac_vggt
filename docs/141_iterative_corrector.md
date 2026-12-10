# 141 — Iterative (SVoRT / ENS-style) corrector on the every-frame vote (arm R, N=60)

> **TL;DR & takeaway** (2026-10-21 → 10-26, branch `exp/iter-corrector`, worktree `../vggt-iter`)
> - **Follow-up (docs/142):** why the feedback fails (R's confidence is a phase blend) and an anchor probe showing
>   GT-free feedback adds nothing even on a perfect-phase anchor.
> - **Final verdict (§4, the 4 full 4000-step arms, all 90 val subjects + 20 + 20 test bundles): NO-GO.**
>   ITER (real feedback) **ties** ZERO (feedback zeroed): +0.13 vs +0.16 dB heart PSNR over R, ITER − ZERO −0.03 dB.
>   The plain N=60 head fine-tune FT60 beats both (+0.41 dB) but worsens EF (|dEF| 3.42 vs R 2.59 pp, EF biased low).
>   ITER − max(ZERO, FT60) = −0.46 dB (≥ +0.3 dB in 4 % of subjects; gate 70 %). Iterates flat (30.13 at passes 1–5),
>   5 passes not ≥ 3. ORACLE (GT feedback) +9.8 dB at 1 pass. EF of ITER ≈ R (2.54 vs 2.59 pp, slope 1.00).
>   The 360-bundle test confirmation was not run (it was conditional on GO).
> - **Held-out verdict (§3.4, 30 val, short runs):** fed the TRUE volume the corrector gains +6.4 dB, so it can use
>   feedback; fed the real reference-anchored feedback it gains +0.13 to +0.28 dB over R, ITER − ZERO +0.07 to +0.24 dB.
>   Cause (MEASURED, §3.7): the oracle headroom is knowing each frame's phase distance to the target (+6.5 dB by
>   reweighting alone). R's tokens rank it only weakly (ρ 0.42), which is worth +0.08 dB. Untested: trunk-level
>   (SVoRT-style) feedback.
> - **Debate 4 (§3.6, 3 agents):** NO-GO holds for the tested head-level design only. ORACLE leaks target-phase
>   membership, so it is not an achievable ceiling, and the information limit is unproven. Cheapest decisive test:
>   a linear probe of R's tokens for per-frame phase and breathing.
> - **Token probe (§3.7, MEASURED, 60 train / 30 val):** R's tokens rank frames by distance to the target phase at
>   Spearman ρ 0.42 (pixels 0.04), while R's own confidence uses only 0.15 of it. Breathing: tokens 0.94, R's c 0.86.
>   Reweighting the vote by the token-predicted phase distance gains at most **+0.08 dB** (6/30 subjects ≥ +0.3);
>   by the TRUE phase distance, **+6.5 dB** (30/30). So ORACLE's headroom is target-phase identification off the
>   reference plane. For a linear read of frozen, mean-pooled tokens the information is too weak to use.
> - **Scope (debate 5, §5):** the NO-GO covers the head-level corrector on a frozen trunk with GT-free pixel feedback.
>   The probe ρ 0.42 is a LOWER bound on what R's tokens hold (linear, mean-pooled, frozen), not a ceiling.
>   In-trunk feedback (re-running the attention blocks on the error signal) was not built.
> - **§5 cheap test of in-trunk feedback (MEASURED): KILL.** An equal-capacity set-attention probe on frozen R
>   gains Δρ +0.017 and +0.002 dB from GT-free residuals (leave-one-out, cross-plane, reference-anchored, plus one
>   reweight iterate) over tokens alone (ρ 0.44, +0.05 dB). The GT-residual positive control reaches ρ 0.70 and +6.0 dB.
>   The LV contraction-state oracle is worth +2.0 of the phase oracle's +6.6 dB.
> - **§6 in-trunk feedback, TRAINED (9 arms, 90 val + 40 test, MEASURED): NO-GO for all three families** (loop
>   re-run of blocks 12–23, interleaved inject before blocks 12/16/20, confidence bias on the latent write).
>   Feedback minus its own ZERO, paired: val −0.03 / −0.04 / +0.01 dB (95 % CIs exclude +0.3), test (20 subjects)
>   −0.07 / −0.14 / −0.02 dB. Every trunk arm,
>   ZERO and plain fine-tune included, gains ≈ +0.5 dB over R — that is the fine-tune of blocks 12–23, not feedback.
>   ORACLE (GT error) reaches +15 dB, so the path can carry a strong signal. Debate 6: CONCLUSIVE-WITH-SCOPE (N=60,
>   one seed, this vote-residual E); untested: small N, other error signals, a graded (noisy) oracle. Best arm:
>   t_ft (plain blocks 12–23 + head fine-tune), test 31.70 vs R 31.09 dB, |dEF| 2.93 vs 2.59 pp.
>
> History, in order:
> - **v1 (the docs/140 §8 design) is a dead end, and the reason is a design error:** its 0.1M-param per-frame
>   CNN never saw the reference frame. Its "error" compared each frame with the leave-one-out consensus of the
>   OTHER frames, which come from every cardiac phase and breathing position, so it could only pull toward
>   the majority, not toward the target phase. MEASURED: one-episode overfit, feedback vs feedback-zeroed
>   ITER − ZERO = +0.01 to +0.11 dB, and both degrade past pass 2 (full steps, no β).
> - **No-training probe (30 val subjects, N=60):** reweighting c by disagreement with the TRUE volume gains
>   up to **+7.5 dB** (the confidence channel can express most of the 8 dB oracle-weight headroom); by
>   disagreement with the other frames it **loses** 0.004–0.5 dB (helps 7/30, hurts 23/30).
> - **ENS code read (debate 3, 3 agents):** ENS's corrector is predictor-sized (same backbone, separate
>   weights, trained jointly), steps β = 0.03–0.1, trains 5 detached passes, runs a fixed 10–200; ours deviated
>   on all three (tiny, β = 1, token-blind).
> - **v2 (§3): a reference-anchored corrector** — a warm-started copy of R's DPT head reading R's
>   trunk tokens (which attend to the slot-0 reference), plus pixel feedback including the reference
>   residual I_ref − V(reference landing points) (zero when the volume reproduces the target slice), 1–5
>   detached passes (first β 0.1 / lr 1e-4, final β 1 / lr 1e-3).
> - **v2 one-episode overfit (§3.3, MEASURED):** ITER, ZERO and ORACLE all gain +4.1 dB (30.76 → 34.7–34.9 at
>   pass 4) and are equal to ≤ 0.2 dB. On one episode the answer is memorised, so even perfect feedback adds
>   nothing; **the overfit cannot test feedback.** The real test is held-out: train on the training split,
>   compare ORACLE / ITER / ZERO / FT60 on val. Fits one L40S (41 GB, 40 s/step at D=21, §3.5).
> - **Held-out test (§3.4, MEASURED, 30 val subjects, 1000 steps): ORACLE − ZERO = +0.01 dB** (0–1 of 30 subjects
>   ≥ +0.3). Even true-volume feedback is not used, so the corrector cannot use feedback; both gain only +0.13 dB
>   at pass 1 and degrade after. **Not a valid NO-GO:** the feedback injection weights never left their init
>   (§3.4 correction), so this tested an untrained path.
> - **Rerun at lr 1e-3, β = 1 (§3.4, MEASURED): held-out ORACLE gains +6.4 dB** (30.00 → 36.37 at pass 2), so
>   the corrector can use feedback.
> - **But real (non-GT) feedback does not: ITER − ZERO = +0.07 to +0.24 dB, ≥ +0.3 dB in only 1–6 of 30 subjects;
>   ITER beats R by at most +0.14 dB at 500 steps. NO-GO** (§3.4). The reference-anchored residual carries ≈ 2 % of the oracle
>   gain. Most likely an information limit: off the reference plane, nothing in the frames says which is the target
>   phase. A 2000-step ITER run tops out at +0.28 dB over R (≥ +0.3 dB in 11–12 of 30 at the end), so
>   training length is not the cause. Untested: trunk-level feedback.

## 1. v1: token-blind pixel corrector (docs/140 §8)

Code: `latent/iter_corrector.py`, `latent/train_iter.py` (`--corrector cnn`), tests `latent/test_iter_corrector.py`
+ `latent/test_iter_faults.py` (14 checks; each fault-injected: 8 broken copies, all fire). Re-run 2026-10-26 together
with `latent/test_head_corrector.py`: 23 passed (MEASURED), after one fix. check_permutation failed in a combined
run because cuDNN's default TF32 pushed the fp32 permutation diff over 1e-4. It now disables TF32 as
`test_splat_v0` does; it passed alone before the fix.

- Frozen R (`temp/owned1/vote/R_v2/best.pt`). Per pass: leave-one-out simulated frame
  ŷ_f = (A − A_f)/(W − W_f) at each pixel's landing point (exact by linearity, brute-force-tested); a shared
  32-ch dilated CNN reads [I, ŷ, I − ŷ, c, Δ, fov, LOO weight, plane mean/min |I − ŷ|] → residual δΔ
  (tanh-capped 3 mm) and δc; zero-init (every iterate == R bit-for-bit, tested); full step applied.
- **Memory / time (MEASURED, L40S, D=21 × K=60 = 1260 frames, `temp/owned1/iter/mem_probe.log`):**

  | arm | s/step | peak GB |
  |---|---|---|
  | ITER / ZERO (3 passes) | 23.8 | 39.2 |
  | ORACLE (1 pass) | 14.6 | 38.0 |
  | FT60 (head fine-tune) | 13.0 | 37.3 |

  Trunk pass ≈ 10 s of each. Inference 5 passes: K=60 21 s / 16 GB; D=12 × 190 50 s; D=21 × 120 55 s;
  D=21 × 190 OOM.
- **One-episode overfit (MEASURED, val subject 0, D=8, 150 steps, heart PSNR dB, `temp/owned1/iter/overfit*/`):**

  | pass | 0 | 1 | 2 | 3 | 4 | 5 | 8 |
  |---|---|---|---|---|---|---|---|
  | ITER, 3-pass training | 30.76 | 31.11 | 31.31 | 31.11 | 30.59 | 29.81 | |
  | ZERO, 3-pass training | 30.76 | 31.05 | 31.20 | 31.10 | 30.49 | 29.51 | |
  | ITER, 1–5-pass training | 30.76 | 31.00 | 31.13 | 31.04 | 30.72 | 30.12 | 27.21 |
  | ZERO, 1–5-pass training | 30.76 | 30.98 | 31.12 | 31.06 | 30.76 | 30.07 | 26.80 |

  The feedback adds ≈ 0 (the +0.4 dB is per-frame re-tuning a blind net also gets), and every pass past 2
  degrades (|Δ| 7 → 10 mm). Gate (ITER beats ZERO) failed; nothing was submitted.

**Why it failed (the design error):** the target is the heart at the REFERENCE frame's phase. R is anchored to
it (the trunk attends to slot 0), but the corrector's inputs held no reference information
(`iter_corrector.py:86-108`) and its error signal was "frame vs the other frames' consensus" — the majority
state, not the target. The debate-2 design (docs/140 §8) specified this and it was implemented without
checking it against the premise.

## 2. Debate 3 (ENS code) + the no-training reweight probe

Three agents read the ENS code (github.com/neuralsolver/error-conditioned-neural-solvers, cloned read-only;
positions in the session scratchpad `iter_debate3/{A,B,C}/position.md`). Agreed (MEASURED by the agents from the
code, cross-consistent across three independent clones):
- Corrector = same backbone class as the predictor (FNO_CNN, or a wider one for NS), separate weights, trained
  jointly from scratch with one optimiser; input [problem input, u_k, residual].
- `u += β·δ`, β 0.03 (Poisson) / 0.05 (Darcy, Helmholtz) / 0.1 (NS); 5 training passes, detached (except NS);
  fixed 10–200 test passes, no plateau stop, no noise on u_k; residual = raw PDE residual, zero at the truth.

Probe `latent/scripts/probe_reweight.py` (frozen R, stratified 30 val subjects, N=60, Δ unchanged;
c' = c − e/τ, e = |I − ŷ| raw or 9-px box-blurred; output `temp/owned1/iter/probe_reweight/`). MEASURED, base
30.00 dB:

| ŷ from | best mean gain | subjects ≥ +0.3 dB |
|---|---|---|
| GT volume (oracle) | **+7.49 dB** (τ 0.02), +2.87 (τ 0.1) | 100 % |
| leave-one-out, 1 pass | −0.004 to −0.24 dB | 3–20 % |
| leave-one-out, 3 passes | −0.003 to −0.53 dB | 3–20 % |

The plumbing can use target-anchored feedback; consensus feedback carries the wrong sign as often as not.

## 3. v2: reference-anchored head corrector

### 3.1 Design (`latent/head_corrector.py`, `latent/train_iter.py --corrector head`)
- Base = frozen R; the trunk runs once per step (no grad) and its block 4/11/17/23 tokens are kept.
- Corrector = a deep copy of R's DPT vote head (32.7M params, warm-start), reading those tokens — every frame's
  tokens have attended to the slot-0 reference, so the corrector sees each frame in relation to the target.
- Feedback (12 ch at 256², resized to the head's 224² output grid) enters as `out += inj(φ(fb))` between
  `output_conv1` and `output_conv2`: I, ŷ_LOO, I − ŷ, log1p(LOO weight), c, Δ, fov, **I_ref** and
  **r_ref = I_ref − ŷ_ref** (the reference vs the volume built from every other frame, at the reference's
  landing points: zero when the volume reproduces the target slice — the one residual that is anchored to the
  target), plane mean |I − ŷ|. The copy's last conv is zero-initialised (every iterate == R); `inj` ~ N(0, 1e-2)
  (zero-initialising both starved the path, §3.3 run 1).
- ENS update Δ += β·δΔ (δΔ tanh-capped 3 mm), c += β·δc; training unrolls U{1..5} detached passes, loss L1 +
  0.5 heart L1 on every iterate; lr 1e-5 (copied DPT) / `--lr` (φ, inj, `output_conv2`). First runs used β 0.1,
  lr 1e-4; the feedback path did not train (§3.4). Final runs: β 1, lr 1e-3.
- Arms: **ITER** (as above), **ZERO** (every current-volume channel zeroed: ŷ, I − ŷ, LOO weight, r_ref, pool —
  same capacity and passes), **ORACLE** (ŷ and ŷ_ref from the GT volume; same passes), **FT60** (R's head
  fine-tuned at N=60, no corrector).

### 3.2 Tests (`latent/test_head_corrector.py`, MEASURED: all pass)
r_ref equals a brute-force leave-the-reference-out splat sampled at the reference's landing points, for every
frame; ZERO zeroes exactly the feedback channels; zero-init iterates == `run_vote` bit-for-bit; gradients reach
only the corrector (not d0 / c0 / R's head); the last conv's step-0 gradient differs between ITER and ZERO. 3
checks + 4 fault injections = 7 tests; each check fires on a broken copy (wrong reference index, ZERO ignored,
non-zero init, zero `inj`).

### 3.3 One-episode overfit
Same episode as §1 (D=8, U{1..5} passes, eval passes 0–8). D=8: ~10 s/step, 18.8 GB.

**Run 1 (`temp/owned1/iter/overfit_head/`, 150 steps) — invalid, plumbing bug.** MEASURED heart PSNR, passes 0–8:
ITER 30.76 / 31.21 / 31.35 / 31.32 / 31.17 / 30.84 / 30.37 / 29.83 / 29.35; ZERO and ORACLE identical to
≤ 0.01 dB at every pass. Cause (MEASURED from the checkpoints): `inj` AND the copy's last conv were both
zero-initialised in series, and the last conv sat in the 1e-5 group: after 150 steps |last| = 0.0076,
|inj| = 0.045 in every arm — the feedback path got almost no gradient, so all three arms learned the same
feedback-free re-tuning. Fix: only the last conv zero (identity still exact), `inj` ~ N(0, 1e-2), the copy's
`output_conv2` in the 1e-4 group; new test: the last conv's step-0 gradient differs between 'iter' and 'zero'
(fault-injected with a zero `inj`: fires).

**Run 2 (`temp/owned1/iter/overfit_head2/`, fixed init, 300 steps).** MEASURED heart PSNR, passes 0–8:

| arm | step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| ORACLE | 100 | 30.76 | 32.01 | 32.94 | 33.34 | 33.49 | 33.14 | 32.64 | 32.32 | 32.13 |
| ITER | 100 | 30.76 | 32.06 | 32.90 | 33.09 | 32.92 | 32.63 | 32.31 | 32.08 | 31.94 |
| ZERO | 100 | 30.76 | 32.01 | 32.99 | 33.40 | 33.49 | 33.13 | 32.63 | 32.30 | 32.12 |
| ORACLE | 300 | 30.76 | 32.63 | 34.07 | 34.64 | 34.87 | 34.82 | 34.69 | 34.60 | 34.55 |
| ITER | 300 | 30.76 | 32.64 | 34.02 | 34.51 | 34.70 | 34.51 | 34.25 | 33.93 | 33.59 |
| ZERO | 300 | 30.76 | 32.63 | 34.06 | 34.64 | **34.88** | 34.86 | 34.69 | 34.66 | 34.63 |

Holes 0 in every arm; |Δ| ≈ 7.8 mm in every arm.

**Reading: the overfit cannot test feedback.** All three arms reach +4.1 dB and are equal to ≤ 0.2 dB at every
step, including ORACLE, which is fed the true volume. On one fixed episode, the corrector memorises the answer
from its non-feedback inputs (tokens, I, Δ, c, I_ref; these change pass to pass, so ZERO is still a stateful
iterative refiner). Feedback, even perfect feedback, then carries no extra information. My interim claim at
step 100 that "ORACLE now uses feedback" was wrong: ZERO matched it (33.49 vs 33.49 dB at pass 4). What run 2
does show: the warm-started head copy with a live output path is a working iterative refiner (+4 dB in 4 passes,
stable to pass 8 for ORACLE/ZERO). Whether feedback helps can only be measured where the answer cannot be
memorised: **train on the training split, validate on held-out subjects.** There, ORACLE − ZERO ≥ 1 dB means the
corrector can use feedback, and ITER − ZERO measures how much of it the reference-anchored residual delivers.

### 3.4 Held-out feedback test: ORACLE vs ZERO (MEASURED, `temp/owned1/iter/heldout_diag/`)
Run locally on the interactive node (not sbatch): training split, 1000 steps, U{1..5} passes, val = stratified 30
at N=60 every 250 steps. Heart PSNR, mean over 30:

| arm | step | 0 | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|---|---|
| ORACLE | 250 | 30.00 | 30.12 | 30.12 | 30.09 | 30.05 | 30.01 | 29.85 |
| ZERO | 250 | 30.00 | 30.13 | 30.14 | 30.10 | 30.06 | 30.01 | 29.84 |
| ORACLE | 1000 | 30.00 | 30.13 | 30.11 | 30.05 | 29.98 | 29.91 | 29.68 |
| ZERO | 1000 | 30.00 | 30.13 | 30.11 | 30.04 | 29.97 | 29.90 | 29.68 |

Per subject at step 1000, ORACLE − ZERO: mean +0.001 / +0.009 / +0.010 dB at passes 1 / 3 / 5; ≥ +0.3 dB in
0–1 of 30 subjects. Holes 0 in both. Every pass past 1 degrades in both.

**Verdict (RETRACTED, see the correction below) (goal rule "ORACLE − ZERO < 1 dB"): the corrector cannot use feedback**. Even the true volume adds
+0.01 dB, while hand-weighting c by the same GT error gains +7.5 dB with no training (§2). The bottleneck is the
learned path (feedback injected before the head's last convs, trained 1000 steps at these lrs), not the information
in the feedback. ITER's feedback is strictly less informative than ORACLE's, so ITER is bounded by ≈ +0.01 dB
over ZERO; the 4 full arms are not worth submitting. Trunk-level feedback (re-running the trunk with simulated
frames, as SVoRT does) remains untested.

**Correction (2026-10-23): the verdict above is not supported.** The feedback path never trained. In `best.pt`,
mean |inj.weight| = 0.00803 (ORACLE) vs 0.00796 (ZERO), and its N(0, 1e-2) init has mean |w| = 0.00798. φ is
equally unchanged (0.0479 vs 0.0479). ORACLE = ZERO therefore says "the injection weights stayed at init", not
"feedback cannot be used". The likely cause is scale (HYPOTHESIS): lr 1e-4 for 1000 steps, and β = 0.1, so the
c update needs |r| ≈ 5–25 per pass to match the hand rule (τ 0.02–0.1). Rerun: held-out ORACLE, lr 1e-3,
β = 1, 500 steps (`temp/owned1/iter/heldout_diag2/`).

**Rerun, held-out ORACLE at lr 1e-3, β = 1 (MEASURED, 30 val subjects):**

| step | 0 | 1 | 2 | 3 | 4 | 5 | 8 | |Δ| mm | std c |
|---|---|---|---|---|---|---|---|---|---|
| 125 | 30.00 | 30.00 | 29.98 | 29.94 | 29.89 | 29.85 | 29.66 | 6.9 | 9.4 |
| 250 | 30.00 | 30.12 | 30.01 | 29.90 | 29.79 | 29.70 | 29.56 | 12.2 | 21.3 |
| 375 | 30.00 | 34.37 | 35.26 | 35.05 | 34.61 | 34.13 | 32.78 | 9.7 | 37.5 |
| 500 | 30.00 | **36.01** | **36.37** | 35.88 | 35.14 | 34.51 | 32.93 | 8.0 | 39.3 |

The injection path now trains (mean |inj| 0.0226 vs 0.0080 at init). With true-volume feedback the corrector gains
**+6.4 dB on held-out subjects at pass 2**, near the +7.5 dB hand-reweight probe, so the corrector CAN use
feedback: ORACLE − ZERO ≫ 1 dB (old ZERO = +0.13). Passes past 2 still degrade (36.37 → 32.93 at pass 8).
**ITER and ZERO at the same settings (MEASURED, `heldout_diag2/{iter,zero}_lr1e-3_b1`, step 500):**

| arm | 0 | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|---|
| ORACLE | 30.00 | 36.01 | 36.37 | 35.88 | 35.14 | 34.51 | 32.93 |
| ITER | 30.00 | 30.15 | 30.14 | 30.11 | 30.09 | 30.07 | 29.96 |
| ZERO | 30.00 | 30.08 | 30.03 | 29.96 | 29.88 | 29.83 | 29.67 |

Per subject, ITER − ZERO: mean +0.07 / +0.11 / +0.15 / +0.24 dB at passes 1 / 2 / 3 / 5, and ≥ +0.3 dB in
1 / 2 / 3 / 6 of 30 subjects (gate: ≥ 70 %). The pass-5 margin comes from ZERO degrading (−0.17 dB vs R), not from
ITER improving (+0.07 vs R). ITER's best is +0.14 dB over R. Holes 0 everywhere.

**Verdict: NO-GO** (goal rule: margin < 0.2 dB at passes 1–3, and 1–3/30 subjects pass vs the 70 % gate). The corrector
can use feedback (ORACLE +6.4 dB), but the non-GT feedback carries ≈ 2 % of that gain. This is consistent with §2:
the consensus residual has the wrong sign as often as not, and the reference residual covers only the reference's own
plane. In a gating-free acquisition the only target-phase information off the reference plane is what R's trunk
already extracts (HYPOTHESIS: an information limit, not a capacity one). Caveats: ITER trained 500 steps. ORACLE
switched on between steps 250 and 375, while ITER was flat from 125 to 500 (+0.08 → +0.15 at pass 1); a longer ITER
run follows (closed below). FT60 was not run (not needed: ITER fails against ZERO alone). The 4 full sbatch arms were not
submitted.

**Training-length caveat closed (MEASURED, `heldout_diag2/iter_lr1e-3_b1_2k`, ITER 2000 steps, same settings):**

| step | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|
| 500 | 30.14 | 30.13 | 30.09 | 30.02 | 29.93 |
| 1000 | 30.10 | 30.07 | 30.06 | 30.05 | 30.03 |
| 1250 | 30.18 | 30.23 | 30.25 | 30.27 | 30.28 |
| 1500 | 30.22 | 30.24 | 30.25 | 30.22 | 30.14 |
| 2000 | 30.18 | 30.17 | 30.15 | 30.13 | 30.07 |

The best checkpoint is +0.28 dB over R (step 1250, which also does not degrade over passes). At step 2000, the gain over R
(not even over ZERO) is +0.18 / +0.17 / +0.15 / +0.13 dB at passes 1 / 2 / 3 / 5, ≥ +0.3 dB in 11–12 of 30
subjects. ORACLE gained +4.4 dB by step 375. Four times the training does not change the verdict: **NO-GO stands.**

### 3.6 Debate 4: is the NO-GO certain? (3 agents, read-only, 2026-10-25)
A = prosecution, B = defence, C = audit; each recomputed the numbers from `val_rows_*.json` (they agree with
§3.4). Notes: session scratchpad `debate4/`.
- **Unanimous: NO-GO holds for the TESTED design** (head-level corrector, cached trunk tokens, pixel feedback). It is
  **not established for feedback correction in general.** B puts 12 % on another in-premise feedback design passing.
- **Controls are fair (C, MEASURED):** same 30 subjects, same episode seeds, pass 0 identical to 4e-6; ZERO zeroes only
  channels 1, 2, 3, 10, 11. Caveat: at β = 1 ZERO degrades with passes, so part of the late-pass ITER − ZERO margin is
  ZERO's instability (old ZERO at β 0.1 got +0.13, ≈ ITER). ITER > ZERO in 25–27/30 subjects: small but real.
- **Framing corrections:**
  - ORACLE's ŷ comes from the GT target volume, so I − ŷ tells each pixel whether its frame is at the target phase,
    i.e. oracle frame weighting, which the premises forbid. It proves the path trains; it is NOT an achievable ceiling.
    "ITER carries ≈ 2 % of the oracle gain" is not an efficiency figure.
  - The step-1250 "+0.28 dB" was picked on the same 30 val subjects (optimistic); 2000-step ITER vs R is
    +0.18 ± 0.11 SE (C).
  - The "information limit" is a hypothesis, not demonstrated. B: ITER − ZERO does not track D (ρ −0.11), so the
    "reference residual covers 1/D" story is unsupported.
- **A's CPU toy (MEASURED on the same episode simulator, Δ = 0):** the frame-oracle headroom needs phase AND
  breathing jointly (phase-only +2.4, dz-only +2.9, both +18.5 dB). Breathing is GT-free observable in the simulator
  (in-plane shift ∝ dz). Simple GT-free cues for off-plane phase carry nothing (corr ≈ 0.0–0.16).
- **Not tested (all three):** trunk-level feedback (C: SVoRT feeds ŷ through the transformer with separate per-iteration
  weights; ours never let a frame's residual be attended against the reference's), a per-frame breathing feature,
  FT60, EF/VTC.
- **Cheapest decisive next step (A):** linear probe on R's frozen block-23 tokens for each frame's true phase distance
  and |dz|. Not decodable → the information limit is demonstrated and the NO-GO generalises. Decodable → a
  trunk-level or breathing-feature corrector (C's ITER-trunk vs ZERO-trunk) is worth one run.

### 3.7 Token probe: is the information there? (MEASURED, `latent/scripts/probe_tokens.py`, `temp/owned1/iter/probe_tokens/`)
Frozen R; per frame, mean-pooled block-11 + block-23 tokens (4096-d); ridge fitted on 60 train subjects (λ picked on
a train hold-out), scored on the stratified 30 val subjects (same episodes as `train_iter` val, N=60). Score = per
plane Spearman ρ between predicted and true value over the plane's 60 frames, averaged over planes.

| features → target | phase distance to target \|dφ\| | breathing \|dz\| |
|---|---|---|
| R's trunk tokens (ridge) | **+0.42** (median 0.47; > 0.5 in 14/30) | +0.94 (30/30 > 0.5) |
| pixels: 16² frame + 16² reference (ridge) | +0.04 | +0.51 |
| R's own per-frame mean c (used by the vote) | +0.15 (0/30 > 0.5) | +0.86 |

(A 3-train-subject smoke run gave +0.11 for tokens → |dφ|; 60 subjects is needed.)

**Reading:**
- Breathing is in the tokens and R already uses it (c ranks |dz| at 0.86).
- Off-plane target phase IS partly in the tokens (ρ 0.42; pixels alone 0.04, so it comes from the trunk attending to the
  reference). R's vote uses little of it (c: 0.15).
- **So the "information limit" hypothesis is refuted as stated:** usable target-phase information exists in R's tokens
  and is under-used by R. The head-level ITER and ZERO both read these tokens and still gained ≤ 0.3 dB, so the gap is
  not feedback but how to turn a ρ ≈ 0.4 phase estimate into weights. Its worth in dB is measured next.
**What it is worth in dB (MEASURED, `latent/scripts/probe_phase_reweight.py`, `temp/owned1/iter/probe_phase_reweight/`):**
the vote is re-run with c' = c0 − α·|dφ| per frame (Δ unchanged, no training). The probe is the same ridge (60 train
subjects, λ 1), scored on the same 30 val episodes. Heart PSNR gain over R:

| α | 0.25 | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|
| predicted \|dφ\| (tokens) | +0.04 (1/30) | +0.06 (3/30) | **+0.08 (6/30)** | +0.02 (8/30) | −0.34 | −1.03 |
| true \|dφ\| (oracle) | +1.20 (30/30) | +2.33 | +4.05 | +5.83 | **+6.55 (30/30)** | +6.00 |

(n/30 = subjects ≥ +0.3 dB.) Knowing each frame's phase distance is worth +6.5 dB, which is the ORACLE corrector's
gain, so ORACLE's headroom is phase identification. The token estimate (ρ 0.42) converts to at most +0.08 dB. A ρ ≈ 0.4
ranking within a plane is too noisy to reweight with: down-weighting the predicted-far frames also drops near ones.
**So, for this probe, the information is present but too weak to use**, and the bottleneck is identifying
target-phase frames off the reference plane. Any feedback or correction scheme has to supply that. Scope: a linear
ridge on mean-pooled frozen block-11/23 tokens (60 train subjects, λ at the grid edge) is a lower bound on what the
tokens hold, not a ceiling; a nonlinear, spatial or trained readout could do better (debate 5, §5).

### 3.5 Memory / time at the worst case (MEASURED, L40S, `latent/scripts/mem_head.py`, `temp/owned1/iter/memprobe_head/`)

| | D × K | s/step | peak GB |
|---|---|---|---|
| training, 5 passes (ITER / ORACLE) | 21 × 60 | 40.4 | 41.1 |
| training, real data, 5 passes | D 8–11 × 60 | ≈ 20 | 24.3 |
| inference, base + 5 passes | 21 × 60 | 23.6 s | 20.5 |
| inference | 21 × 190 | OOM | — |

Training fits one L40S (48 GB). Training is U{1..5} passes (mean 3), so 4k steps took 16.2–16.3 h per corrector
arm and 6.9 h for FT60 (MEASURED, §4). 190 frames/plane at D=21 does not fit in one pass; it needs chunked token caching
(not built).

## 4. Full arms + gates (MEASURED, 2026-10-25 → 26)

**Runs.** `latent/iter_train.sh`, spgpu2 L40S, 4000 steps each, `--corrector head --n-iter-rand 1,5 --lr 1e-3 --beta 1.0`
(FT60: R's head fine-tuned, default lr): jobs 64767677 ITER (16.2 h), 64767678 ZERO (16.3 h), 64767679 ORACLE
(16.3 h), 64767680 FT60 (6.9 h). Outputs `temp/owned1/iter/full_{iter,zero,oracle,ft60}/`. best.pt (picked on the
stratified 30 val at pass 3) = step 2000 / 3000 / 3500 / 1500. FT60 got **fewer** GPU-h than the corrector arms
(the goal asked for equal); it still wins on PSNR, so this only strengthens the verdict.

**Training-val curves (stratified 30, heart PSNR, R = 30.00; passes 1 / 3 / 5):**

| step | ITER | ZERO | ORACLE | FT60 |
|---|---|---|---|---|
| 1000 | 30.14 / 30.11 / 30.08 | 29.99 / 29.98 / 29.96 | 34.45 / 36.84 / 35.51 | 29.91 |
| 2000 | 30.13 / 30.13 / 30.13 | 30.11 / 30.11 / 30.11 | 39.08 / 40.39 / 40.47 | 30.47 |
| 3000 | 30.12 / 30.08 / 30.00 | 30.15 / 30.15 / 30.13 | 38.74 / 40.09 / 39.87 | 30.42 |
| 4000 | 30.15 / 30.06 / 29.96 | 30.17 / 30.14 / 30.11 | 39.78 / 41.23 / 40.84 | 30.50 |

**Eval** (`latent/eval_iter.py` + `latent/iter_eval.sh` = `latent/eval_vote.py`'s protocol, N=60 only; jobs
64777113 FT60, 64803825–28 ZERO/ITER at 3 and 5 passes; R run locally; outputs `temp/owned1/iter_eval/<arm>/`,
nnU-Net seg masks kept in `<arm>/ef_seg`). Val = all 90 val subjects, one target each (heart PSNR, holes); test =
20 af60 + 20 hrv60 bundles, every frame a target (PSNR + nnU-Net EF / VTC, pooled 40). Check: 0 passes reproduces R
exactly; `latent/eval_iter_full.py` (the 360-bundle variant) reproduces R's existing `temp/owned1/vote_full/R` rows
to 2e-6 dB on 7 bundles.

| arm | val PSNR (90) | test PSNR af60 / hrv60 | \|dEF\| pp | slope | VTC NMAE % | holes |
|---|---|---|---|---|---|---|
| R | 29.01 | 31.07 / 31.10 | 2.59 | 1.00 | 5.00 | 0 |
| FT60 | **29.42** | **31.51 / 31.50** | 3.42 | 1.03 | 4.84 | 0 |
| ZERO 3p | 29.17 | 31.29 / 31.33 | 2.67 | 1.03 | 4.90 | 0 |
| ZERO 5p | 29.14 | 31.27 / 31.32 | 2.86 | 1.04 | 4.92 | 0 |
| ITER 3p | 29.14 | 31.26 / 31.28 | 2.54 | 1.00 | 5.03 | 0 |
| ITER 5p | 29.13 | 31.24 / 31.27 | 2.53 | 1.00 | 5.03 | 0 |

FT60's EF bias is −3.1 / −3.7 pp (af60 / hrv60) vs R's −1.5 / −2.2: its PSNR gain comes with under-contraction.

**Gates** (`latent/scripts/iter_gates.py` → `temp/owned1/iter_eval/gates.json`; ITER at 3 passes unless noted):

| gate | value | pass |
|---|---|---|
| ITER − max(ZERO, FT60) ≥ +0.3 dB in ≥ 70 % of 90 val | mean −0.46 dB; 4 % (5 passes: 6 %) | ✗ |
| iterates improve in order (best.pt, stratified 30) | 30.13 / 30.14 / 30.13 / 30.13 / 30.13 (passes 1–5) | ✗ |
| 5 passes ≥ 3 | 29.13 vs 29.14 | ✗ |
| \|dEF\| ≤ R + 0.3 pp | 2.54 vs 2.59 | ✓ |
| slope 0.95–1.05 | 1.00 | ✓ |
| VTC NMAE not worse | 5.03 vs 5.00 | ✗ (by 0.03) |
| holes not worse | 0 vs 0 | ✓ |

Paired per val subject: ITER − ZERO −0.03 dB (ITER better in 47 %); FT60 − R +0.41 dB (≥ +0.3 in 52 %).
**Verdict: NO-GO** (mean margin < 0.2 dB, and the small gain over R shows equally in ZERO and more in FT60). Since
ORACLE − ZERO = +9.6 dB, this is not "the light corrector can't use feedback": the corrector uses informative
feedback; in this head-level design the real, GT-free feedback adds nothing over ZERO. Whether feedback routed
back through the attention trunk helps is untested (§5). The 360-bundle test
confirmation was conditional on GO and was not run (`latent/iter_eval_full.sh` is ready).

**Figures** (`latent/scripts/fig_iter_planes.py` → `temp/owned1/iter_eval/figs_141/planes_val{000,040,080}.png` (GPFS), every z-plane of 3 val
subjects, recon + |error| per arm): ITER and ZERO are visually R; FT60 mostly reduces the error on the outer
(apical / basal) planes; ORACLE removes almost all error except the plane farthest from the reference.

## 5. Debate 5 + cheap test of IN-TRUNK feedback (2026-10-29 → 30)

**Question (user):** iterate inside the 24 attention blocks — predict Δ mid-trunk, splat, compare the inputs with the
current volume, feed the error back into the remaining blocks (ENS / SVoRT style). §3–4 never tested that.

**Debate 5 (5 agents, read-only).** All agree it was untested, and that the §3.7 probe (linear, mean-pooled, frozen
tokens) is a lower bound, not a ceiling (doc wording scoped accordingly). The error signal is a deterministic
function of the inputs, so it can add computation, not information. Odds: advocate 15–20 %, skeptic ≤ 10 %
(single frames cannot tell systole from filling at the same cavity size). Literature: SVoRT's volume feedback is
worth +0.43 dB (CITED, MICCAI 2022 Table 1); loops help when each pass brings new data or an exact operator (RAFT
lookup, DeepIM render, MoDL k-space; CITED). Agreed plan: settle it with frozen-R probes before building anything.

**Step 1: headroom with a contraction-state label** (MEASURED, `latent/scripts/probe_headroom.py`,
`temp/owned1/iter2/headroom/`; same 60 train / 30 val episodes as §3.7). Per-phase LV volumes from nnU-Net Task114
on every GT phase of the 90 subjects (`latent/scripts/dump_phase_lv.py`, `temp/owned1/iter2/lv/`, seg masks kept;
median (max−min)/max 0.64, end-systole at phases 4–7). Label |dLV| = |LV(φ_f) − LV(φ_t)| / LV range. (A GT-free
blood-pool proxy was rejected first: ρ vs nnU-Net LV 0.85 mean, but 0.0–0.6 on 3/20 CMRx2024 test subjects.)

| reweight c' = c0 − α·label (best α) | within-plane ρ to \|dφ\| | heart PSNR vs R |
|---|---|---|
| true \|dφ\| (phase oracle) | 1 | +6.56 dB (30/30 ≥ +0.3) |
| true \|dLV\| (contraction-state oracle) | 0.56 | +1.96 dB (22/30) |
| R's tokens → \|dφ\| (ridge) | 0.42 | +0.08 dB (6/30) |
| R's tokens → \|dLV\| (ridge; ρ to \|dLV\| 0.58) | — | +0.06 dB (3/30) |

LV contraction state explains ≈ 30 % of the phase oracle's gain. The rest needs phase identity beyond cavity size.
Still, +2 dB is reachable in principle from contraction state, so step 1 alone does not kill the idea.

**Step 2: ρ → dB calibration** (MEASURED, same script): true |dφ| + Gaussian noise.

| ρ | 1.00 | 0.90 | 0.72 | 0.55 | 0.45 | 0.31 | 0.25 |
|---|---|---|---|---|---|---|---|
| dB (best α) | +6.56 | +4.29 | +2.40 | +1.73 | +1.05 | +0.49 | +0.21 |

ρ* (+0.3 dB) ≈ 0.27 for random errors. But R's tokens reach ρ 0.42 for only +0.08 dB: their errors are structured
(e.g. whole-frame systole/filling confusions), not random. So ρ is not a sufficient statistic, and the dB gate decides.

**Step 3: decisive set-probe** (MEASURED, `latent/scripts/probe_setprobe.py`, `temp/owned1/iter2/setprobe/`).
Frozen R; 200 train subjects fit + 20 hold-out (early stopping) + stratified 30 val, N=60. One permutation-invariant
set-probe per arm (token projection + feature MLP → 2 self-attention layers over a plane's 60 frames + the
reference frame's token, no positional encoding → per-frame |dφ|). Same architecture in every arm; inputs an arm does
not get are zeroed. Features are 16 × 16 spatial maps (a token-sized cell) over the FOV:
- pix = I, I_ref;
- res = GT-free residuals: leave-one-out render |I − ŷ_LOO|, cross-plane |I − V(z ∓ 1)|, inward neighbour (on the
  reference plane |I − I_ref|), + centre means;
- it = res recomputed after one probe-driven reweight (α 1);
- gt = |I − GT(landing)| (positive control, not GT-free).
Scored by within-plane ρ and by reweighting the vote (α swept).

| arm | ρ | heart PSNR vs R | vs control (tok): Δρ / ΔdB / frac ≥ +0.3 |
|---|---|---|---|
| tok (control) | 0.440 | +0.05 (6/30) | — |
| tok+pix | 0.429 | +0.04 (7/30) | — |
| **tok+pix+res** | 0.457 | +0.05 (5/30) | **+0.017 / +0.002 / 7 %** |
| **tok+pix+res+it** | 0.456 | +0.06 (5/30) | **+0.016 / +0.006 / 10 %** |
| tok+pix+shuf (negative control) | 0.448 | +0.05 (4/30) | +0.008 / −0.004 / 3 % |
| pix+res (no tokens) | 0.377 | +0.03 (3/30) | −0.063 / −0.018 / 10 % |
| tok+pix+gt (positive control) | **0.696** | **+6.00 (30/30)** | +0.256 / +5.95 / 100 % |

Verifiers: the positive control reaches ρ 0.70 and +6.0 dB, so the pipeline can find phase information when it is
present. The shuffled negative control equals tok. Single untrained features: GT error (centre mean) ρ 0.36; the
GT-free residual scalars 0.08–0.20, unchanged by the iterate (0.09–0.20).

**Verdict: KILL** (gate: Δρ < 0.05 and ΔdB < +0.15). The GT-free residuals, including the cross-plane and
reference-anchored ones and one reweight iterate, add nothing a trained set-attention readout of the tokens does not
already have. A nonlinear, frame-attending readout of the tokens (ρ 0.44, +0.05 dB) does no better than the linear
probe (0.42, +0.08), so the §3.7 "lower bound" did not hide a better token readout either (for mean-pooled tokens;
UNVERIFIED for spatial tokens). Consequence for in-trunk feedback: blocks 12–23 would receive this same residual
signal; the probe shows it carries no extra phase information at this resolution. So the in-trunk build is not
recommended. UNVERIFIED caveat: a trunk that re-attends at full spatial resolution could compute something a 16 × 16
probe cannot. Its only lever would be a better phase readout. Neither the tokens nor the residuals show one, and the
remaining headroom is mostly phase identity beyond contraction state (step 1).

## 6. In-trunk feedback, trained (2026-10-30 → 11-01)

The user chose to train the real in-trunk arms despite the §5 KILL: probes are one-sided, so a learned comparison
inside the trunk is the real test.

**Design** (`latent/trunk_corrector.py`, `latent/train_trunk_iter.py --kind loop|inter|conf`). Premises: gating-free
(image + z; target only via the slot-0 reference), no frame selection, permutation-invariant, pixels never edited,
works at inference. R's blocks 0–11 frozen; a trainable copy of blocks 12–23 + head (lr 1e-5), new parts (lr 1e-3)
zero-init, so an untrained corrector == R. Train D ≤ 15, K = 60. Feedback E = (frame − leave-one-out
confidence-weighted vote at the frame's landing points)·fov, 1 map per frame (closed-form LOO: one splat sum minus
each frame's own share). ZERO = same model and compute, E ≡ 0 (conf: bias input constant). ORACLE = E from the GT
volume (plumbing check only, not an eval arm).

| family | mechanism | steps |
|---|---|---|
| loop: t_iter / t_zero / t_oracle | R's full pass, then E → zero-init conv-MLP inject at the block-11 tokens → re-run blocks 12–23 + head; 1–3 detached passes | 4000 |
| inter: t_inter / t_inter_zero / t_inter_oracle | one pass; before blocks 12, 16, 20 a head-copy readout (taps so far) → vote → E → its own inject added to the tokens | 6400 |
| conf: t_conf / t_conf_zero | one pass; the same readouts give c → patch-pooled log-sigmoid(c) as a learnable zero-init per-(block, head) bias on the frame → plane-latent WRITE logits of later blocks | 6400 |
| t_ft | blocks 12–23 + head fine-tuned, no feedback (equal capacity, no new parts) | 6500 |

**Tests** (MEASURED, `latent/test_trunk_corrector.py`, 31/31 pass): split identity; per kind init == R bit-exact,
ZERO independent of the feedback source, permutation invariance (fp32, readouts' Δ/c for inter/conf because
near-empty voxels amplify float noise), gradients only in trainable parts, readout freshness; every check fault-injected
(10 faults, each fires). `eval_iter.py` smoke with untrained correctors: all 3 kinds == R within 4e-6 (4 test
subjects × 2 rhythms). Memory at D=15, K=60 (L40S): loop 37.6 GB / 47.8 s/step (3 passes), inter 37.2 / 29.6,
conf 35.9 / 29.1. Inter readout losses are back-propagated immediately with detached taps (head-only gradient);
holding all readout graphs OOMed.

**Training** (MEASURED, spgpu2 jobs 65077270–78, all COMPLETED, 23–36 h each). Step-500 plumbing gate passed:
ORACLE − ZERO = +11.9 dB (loop, 30/30 subjects ≥ +1) and +8.6 dB (inter, 28/30); inject weights off init. At the
end (training val, stratified 30): ORACLE 45.13 / 45.14 dB vs ZERO 30.54 / 30.64 (R 30.00), so the injected
error path is learned and used when the error is informative. Caveat: ZERO's inject is not strictly inert — with
E ≡ 0 the conv bias still passes, a learned constant token offset; both arms of a pair have it.

**Eval** (MEASURED, `latent/iter_eval.sh`, `temp/owned1/iter_eval2/<arm>`, gates `latent/scripts/trunk_gates.py` →
`temp/owned1/iter_eval2/gates.json`; R and FT60 from §4 `temp/owned1/iter_eval/`). best.pt = best training-val
(stratified 30 ⊂ the 90 val) step: t_iter 2500, t_zero 3500, t_inter 1000, t_inter_zero 4500, t_conf 3500,
t_conf_zero 4000, t_ft 4000. Loop arms at 3 passes. m60 heart PSNR, dB:

| arm | val 90 | test (20 subjects × af60 + hrv60 = 40 bundles) | \|dEF\| pp | slope | VTC NMAE % | holes |
|---|---|---|---|---|---|---|
| R | 29.01 | 31.09 | 2.59 | 1.00 | 5.00 | 0 |
| FT60 (head only, §4) | 29.42 | 31.50 | 3.42 | 1.03 | 4.84 | 0 |
| **t_ft** | 29.52 | **31.70** | 2.93 | 1.02 | 4.88 | 0 |
| t_iter | 29.48 | 31.55 | 3.10 | 1.03 | 4.78 | 0 |
| t_zero | 29.51 | 31.62 | 2.95 | 1.03 | 4.82 | 0 |
| t_inter | 29.50 | 31.55 | 2.81 | 1.03 | 4.93 | 1e-4 |
| t_inter_zero | 29.54 | 31.69 | 3.23 | 1.02 | 4.84 | 0 |
| t_conf | **29.55** | 31.67 | 3.08 | 1.03 | 4.88 | 0 |
| t_conf_zero | 29.54 | 31.69 | 3.03 | 1.02 | 4.89 | 0 |

Paired per subject, feedback minus its own ZERO. Val: mean, bootstrap 95 % CI, fraction > 0. Test: the 2 rhythms are
averaged per subject first (their paired differences correlate r 0.70–0.95), n = 20; paired t in brackets:

| family | val 90 | test 20 subjects |
|---|---|---|
| loop | −0.03 [−0.08, +0.04], 46 % (t −0.8) | −0.07, 5/20 > 0 (t −2.9) |
| inter | −0.04 [−0.20, +0.13], 44 % (t −0.5) | −0.14, 6/20 (t −1.7) |
| conf | +0.01 [−0.06, +0.07], 60 % (t 0.2) | −0.02, 10/20 (t −0.8) |

Every val CI excludes the +0.3 dB GO bar; minimum detectable effect (80 % power) ≈ 0.09 dB for loop / conf, ≈ 0.24 dB
for inter. On the 60 val subjects NOT in the 30-subject checkpoint-selection set, X − ZERO is −0.01 / +0.02 / +0.02 dB
(all |t| ≤ 0.5), so selection leakage does not drive the result. Checkpoint selection is noisy (training val swings
0.5–1 dB between neighbouring steps; t_inter's best step 1000 ties its step 6400, 30.52 vs 30.51); comparing each pair
at its LAST step instead gives training-val X − ZERO −0.13 (loop) / −0.12 (inter) / −0.00 (conf), the same sign.

Gate X − max(X-ZERO, FT, FT60) ≥ +0.3 dB in ≥ 70 % of val subjects: loop 4 %, inter 11 %, conf 1 % (means −0.30,
−0.31, −0.27 dB). This gate is near-unreachable by construction: a null arm scored the same way (ZERO − max of the
others) passes in only 1–2 % of subjects, so the X − ZERO contrast above carries the verdict, not this margin. EF: |dEF| ≤ R + 0.3 = 2.89 pp fails for loop (3.10) and conf (3.08), passes for inter (2.81); slope
1.02–1.03 and VTC NMAE ≤ R pass for all; holes ≈ 0.

EF / VTC paired per test subject (20, rhythms averaged; feedback − ZERO; |dEF| pp and VTC NMAE %, negative = better):
loop |dEF| +0.14 (t +1.7), VTC −0.04 (t −1.2); inter |dEF| **−0.42** (t −1.9, better in 15/20), VTC +0.09 (t +1.5);
conf |dEF| +0.05 (t +0.5), VTC −0.01 (t −0.3). Inter's EF edge comes from a weak control: t_inter_zero (3.23 pp) is the
worst ZERO arm, and t_inter vs t_ft is −0.12 (t −0.6), vs t_zero −0.14 (t −0.7), vs R +0.22 (t +1.1). Every trunk arm
biases EF lower than R (−2.8 to −3.1 vs −1.8 pp) while VTC NMAE improves slightly (4.78–4.93 vs 5.00).

**Verdict: NO-GO for all three families.** Every trunk arm gains ≈ +0.5 dB over R (val +0.47 to +0.54, test +0.46
to +0.61, ≥ 95 % of test subjects), and the ZERO arms and t_ft gain the same: the gain is from fine-tuning blocks
12–23 at N=60, not from feedback. This vote-residual E gives no gain ≥ 0.1 dB (val 95 % CI upper bounds +0.04 /
+0.13 / +0.07 dB); test leans negative (loop −0.07 dB, t −2.9 over 20 subjects; inter and conf not significant), one
seed per arm, so "harmful" is not established. Iterates are flat (t_iter training val 30.49–30.50 at passes 1–5).
ORACLE's +15 dB shows the injection path can carry a strong correction; it does NOT show that a weak, realistic
signal (+1–2 dB, §5 step 1) would be learned through it, and ORACLE leaks target-phase membership. Consistent with
§5's probe (ΔdB +0.002), but "the GT-free error carries no usable information" is not proven by this run.
Debate 6 (3 agents: advocate, skeptic, methodologist; 2026-11-01): all three call it **CONCLUSIVE-WITH-SCOPE**.
Scope: N=60, one seed, the LOO confidence-weighted vote residual as a 1-channel inject (inter: head-only readout
gradients), fine-tuned copy of blocks 12–23. Not covered: small N, other error signals (reference-anchored /
cross-plane, or a learned frame-vs-volume comparison given both I and ŷ), end-to-end gradient through the readouts.
Cheapest test that would change it (advocate): a graded oracle — loop kind, ~2000 steps, E = I − GT(landing) + noise
calibrated to ≈ +1–1.5 dB on the §5 scale; if the trunk recovers little of it, this trained null is uninformative. Best control: t_ft (test 31.70 dB, +0.20 over FT60,
|dEF| 2.93 vs FT60 3.42), the strongest N=60 arm here, though its |dEF| is 0.34 pp over R. UNVERIFIED: whether
feedback would help at small N (all arms N=60) or with a different error signal (e.g. a learned comparison of raw
frames rather than a vote residual).
