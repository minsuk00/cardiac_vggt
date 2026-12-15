# 143 — "Every frame votes" round 4: eval-only probes, 224-from-518 init, phase-supervised confidence, seeds

> **TL;DR & takeaway** (2026-11-02, COMPLETE; 4 items from a 3-agent debate, decision rules fixed in advance §3)
> - **Training-seed noise is the headline (item 4).** A second seed of R moves |ΔEF| by 2.0 / 1.5 / 0.8 /
>   0.5 / 0.1 pp at N = 1 / 6 / 12 / 24 / 60, "significant" at p ≤ 1e-4 over test subjects. R336's seeds agree
>   (≤ 0.3 pp at N ≥ 6). Rule fires for R: single-seed margins against R in docs/138/139 (L − R, Rref, R224s518)
>   are retracted as unestablished (§6.4).
> - **R336 > R replicates on both seeds**, robustly on VTC NMAE (−0.35 to −1.43 at every N) and on |ΔEF| at
>   N ≥ 6 (−0.3 to −2.3 pp); its low-N EF margin is smaller with seed 1 (−0.9 pp at N=6) than docs/139
>   reported (−2.3). R336 stays the recipe.
> - **R224i518 (item 2): unresolved.** It sits inside R's seed spread on |ΔEF| at N ≥ 6, and is worse than
>   R336 at N ≤ 6 (+2.1 / +5.0 pp) and on NMAE at every N, so it does not replace R336 (§6.2).
> - **Probes (item 1, eval-only on R):** no confidence temperature helps (τ = 1 best). Read gates of blocks
>   6–11 and 18–23 are droppable at eval (≤ 0.06 dB); 0–5 and 12–17 carry the fusion (−1.7 to −4.1 dB).
>   Reference marker off −2.5 / −4.6 dB (§6.1).
> - **Phase-supervised confidence (item 3): FAIL.** ρ(c̄, oracle) rises only 0.25 → 0.37–0.39 (gate 0.6), ≤ +0.09 dB
>   over the fine-tune control; no full run (§6.3).
> - **Working rule (§8, user decision 2026-11-03):** develop / compare algorithms on R224 judged at N = 60
>   (seed noise there: |ΔEF| 0.14 pp, NMAE 0.27); add a 2nd seed when a margin is < ~0.3 pp EF or < ~0.5 NMAE;
>   don't decide low-N (N ≤ 12) questions on R224. Final model = R336 (R518 not worth ~3× cost, §8).

## 1. Debate summary (2026-10-29)

- **Train R224 longer: no** (all 3). Val N=12 +0.31 dB over 20k→30k while OneCycle anneals to ~0; val PSNR does
  not predict EF (R336 val 26.61 < R 26.69, yet better |ΔEF| at every N); no intermediate ckpts to check EF.
- **Settled, no run needed:** learned c load-bearing (C1 −4 dB, |ΔEF| 6.0 vs 2.4); Δ load-bearing for EF (S |ΔEF|
  4.14 vs 2.59, bias −4); `15·tanh(c/15)` free (trained c std 3.8, near-linear).
- **Dropped:** late reference injection (unmeasured ~2× gain, cuts the path the reference uses), two-target
  temporal-difference loss (failed docs/91), training K up to 60 (docs/141 FT60 |ΔEF| 3.42 vs 2.59), AF in
  training (af60 vs hrv60 gap ~0.2 pp), RT augmentation (n=3), more R518, 60k steps, frame order (contract,
  docs/137).
- **Contested:** (3)'s upside. docs/141: reweighting by a ρ≈0.42 phase estimate = +0.08 dB; true phase distance =
  +6.5 dB. So (3) only matters if training pushes ρ(c, phase distance) well above 0.42 → strict gate (§3).

## 2. Jobs (all spgpu2 / jjparkcv_owned1, one sbatch each, never the interactive GPU)

| job | what | est. GPU-h |
|---|---|---|
| P | eval-only probes on `R_v2/best.pt`, strat-30 val, N=12 and 60: base; read gates zeroed per block group {0–5, 6–11, 12–17, 18–23, all}; reference marker off; τ ∈ {0.5, 0.75, 1.5, 2} (weights softmax(c/τ)) | ~3 |
| I | train R224i518 (`--sample rand --init <518 paper ckpt>`, img 224, splat 256), 30k, keep 10k/20k/30k ckpts; full-test eval | ~16 + eval |
| S1 | train R seed 1 (`--seed 1`), 30k; full-test eval | ~16 + eval |
| S2 | train R336 seed 1, 30k; full-test eval | ~39 + eval |
| C | phase-supervised c: 2k-step fine-tune of R best.pt with the aux loss (C+) and the same fine-tune without it (C0, control); val-30 | ~2.5 |
| C30 | only if C passes: full 30k R + aux loss from the CardioStitch init; full-test eval | ~16 + eval |

Full-test eval = `latent/vote_eval_full.sh` (180 subjects × af60/hrv60, N=1/6/12/24/60, EF/VTC via nnU-Net).
Seed 1 changes data order, episodes and worker seeds; init is identical (zeroed last conv).

**(3) loss.** Per plane, c̄_i = mean c over the frame's in-FOV pixels; target q = softmax(s) over the plane's
frames with s = the docs/134 oracle score −(Δφ/0.5)² − (|dz|/2 mm)² (true phase distance in frames of 12,
through-plane breathing), returned by the episode (training only). Loss λ·KL(q ‖ softmax(c̄)) summed over
non-reference planes; c gets an extra zero-init parameter at lr 1e-4 (`CBoost`, §4); Δ stays at 1e-5.

## 3. Decision rules (fixed before running)

1. **τ:** adopt τ ≠ 1 only if val N=12 heart PSNR ≥ +0.3 dB with heart holes not up; then confirm on full-test
   EF (not worse). **Gates:** report only; a block group is "droppable" if zeroing it costs ≤ 0.3 dB at
   N=12 and N=60.
2. **R224i518** (full test, |ΔEF| at N=6/12/60): within 0.5 pp of R336 at all three → init explains the gain,
   224-from-518 becomes the recipe (R cost); within 0.5 pp of R → resolution is the cause, R336 stays.
3. **Phase-supervised c (C+ vs C0, val-30, N=12):** pass iff held-out Spearman ρ(c̄, s) on non-reference planes
   ≥ 0.6 AND heart PSNR ≥ +0.3 dB over C0 AND holes not up. Pass → C30 → full test; it wins iff |ΔEF| and VTC
   NMAE improve over R (paired Wilcoxon) without more holes. Fail → stop, no C30.
4. **Seeds:** seed spread (|seed0 − seed1| mean |ΔEF|) at N=24/60 ≥ 0.5 pp → retract the high-N arm margins of
   docs/138/139.

**STOP:** any NaN / divergence (|Δ| > 50 mm) → stop that job and report. No edits to `evaluation/`.

## 4. Code (all under `latent/`)

- `train.oracle_episode`: also returns the oracle score `s` (D, F) it already computed (additive key).
- `train_splat.py`:
  - `--warm <ckpt>`: start from a ckpt's trainable weights (fresh optimizer / OneCycle).
  - `--conf-sup λ` + `--lr-c` (default 1e-4): `csup_loss` (KL above, reference plane excluded) and `CBoost`, a
    zero-init 1×1 conv added to the c channel of the head's last conv via a forward hook, in its own param
    group at `--lr-c`. A gradient multiplier would not do this: Adam is per-element scale-invariant.
    `export_state` folds the boost into the last conv for best.pt / step ckpts, so evaluation loads them as a
    plain VoteHead; last.pt keeps the raw boost (resume).
  - `--keep-every k`: also save `step<k>.pt`.
  - val adds `rho_c` = mean over non-reference planes of Spearman(c̄, s) (additive key; `np.nanmean`).
  - resume check: an arg missing from an old ckpt compares to its default (old runs stay resumable).
- `probe_vote.py` + `probe_vote.sh` (new): eval-only variants on `train_splat.evaluate`, each undone after use.
- `vote_train.sh`: arms `R224i518`, `C0`, `Cplus` (`CSUP=λ`), `Rcsup`; `EXTRA` passthrough (`--seed 1`).
- `test_round4.py` (new, 3 tests, pass): CBoost is the identity at init, moves only c, folds into a plain head
  (same Δ exactly, c to 2e-3); param groups; csup loss = 0 / ρ = 1 when c̄ = s + const, no gradient into the
  reference plane; probe variants set and undo exactly. Existing `test_splat_r3.py` + `test_splat_v0.py`: 29 pass.

**Default path unchanged (proof, gl1705 L40S, arm R flags, `--max-steps`, scratchpad `bitid/`):** HEAD's
`train_splat.py` vs the new one under `torch.use_deterministic_algorithms(True, warn_only=True)`. Steps 1–2
loss / |Δ| / c-spread bit-identical across HEAD, a HEAD rerun and the new code, with identical episode draws
(k, D). From step 3, HEAD differs from its own rerun (non-deterministic scatter), and the new code differs
from HEAD by the same amount (loss rel. 3e-6; HEAD vs HEAD 2e-7 to 1e-6). So bit-identity holds wherever
the reference itself is reproducible.

## 5. Run log

- **Smoke tests** (gl1705, 30–40 steps, 1 val subject per source, `temp/owned1/round4/smoke/`): all arms run
  and validate.
  - Cplus at λ = 1: csup ≈ 1.4–2.9 vs L1 ≈ 0.01, so the aux term dominates and c's spread collapses
    (3.8 → 1.5 in 30 steps). **Deviation from §2:** C+ runs at two weights, λ = 0.01 and λ = 0.1, each
    judged against the same C0 by the §3 rule, both reported.
  - Its best.pt loads through `eval_vote.load_model` (no boost keys; c row moved 1e-3, Δ rows 8e-5).
  - R224i518 and R seed 1 at step 40 look like R early in training: c not yet spread, 12 % heart holes.
  - The probe ran base / gate18-23 / noref / τ 0.5 on 5 subjects (illustrative only).
  - R336 seed 1: smoke as sbatch 65057536 (the interactive GPU is shared with another session's processes);
    passed (40 steps + val, 23.7 GB). Full run 65057958 (`vote/R336_seed1_r4`).
- **Full-test evals** (`vote_eval_full.sh`, best.pt, `afterok` on the training job): R224i518 65064758
  (`vote_full/R224i518`), R seed 1 65064759 (`vote_full/R_seed1`), R336 seed 1 65064760 (`vote_full/R336_seed1`).
- **Jobs (2026-10-30):** probe 65057363; R224i518 65057833 (`vote/R224i518_r4`); R seed 1 65057834
  (`vote/R_seed1_r4`); C0 65057835 (`vote/C0_r4`); C+ λ 0.01 65057836 (`vote/Cplus001_r4`); C+ λ 0.1 65057837
  (`vote/Cplus01_r4`).

## 6. Results

### 6.1 Item 1: eval-only probes on R (job 65057363, `temp/owned1/round4/probe/<variant>.json`)

strat-30 val, consecutive windows, heart PSNR (Δ vs base), heart holes, ρ = Spearman(c̄, oracle s) at N=12.

| variant | N=12 PSNR | N=12 holes | N=60 PSNR | N=60 holes | ρ N=12 |
|---|---|---|---|---|---|
| base | 26.69 | 0.0001 | 30.00 | 0.0000 | 0.25 |
| read gates 0–5 off | 24.53 (−2.17) | 0.0006 | 25.90 (−4.10) | 0.0000 | 0.08 |
| read gates 6–11 off | 26.64 (−0.06) | 0.0001 | 30.01 (+0.01) | 0.0000 | 0.25 |
| read gates 12–17 off | 24.99 (−1.70) | 0.0077 | 27.91 (−2.09) | 0.0000 | 0.30 |
| read gates 18–23 off | 26.69 (+0.00) | 0.0001 | 30.00 (−0.00) | 0.0000 | 0.25 |
| all read gates off | 21.46 (−5.24) | 0.0184 | 22.18 (−7.82) | 0.0083 | 0.07 |
| reference marker off | 24.16 (−2.53) | 0.0001 | 25.43 (−4.58) | 0.0000 | −0.00 |
| τ 0.5 | 26.54 (−0.15) | 0.0001 | 29.83 (−0.18) | 0.0000 | 0.25 |
| τ 0.75 | 26.65 (−0.04) | 0.0001 | 29.99 (−0.01) | 0.0000 | 0.26 |
| τ 1.5 | 26.67 (−0.02) | 0.0001 | 29.81 (−0.20) | 0.0000 | 0.26 |
| τ 2 | 26.59 (−0.10) | 0.0001 | 29.48 (−0.52) | 0.0000 | 0.25 |

- **Temperature: none adopted.** τ = 1 (as trained) is best at both N; every other τ loses 0.01–0.52 dB. The
  rule needed ≥ +0.3 dB, so no full-test EF follow-up is needed.
- **Read gates:** blocks 6–11 and 18–23 are **droppable** (≤ 0.06 dB at N=12 and N=60). Blocks 0–5 (−2.2 / −4.1 dB)
  and 12–17 (−1.7 / −2.1 dB, holes up) carry the fusion; all off −5.2 / −7.8 dB. So the latent read matters, in two
  bands. Dropping a group is eval-only here; whether a trunk without fusion in 6–11 / 18–23 trains as well (and how
  much it saves) is untested.
- **Reference marker off:** −2.5 / −4.6 dB and ρ → 0: the model uses the single marked frame, as designed.

### 6.2 Full test: R, R seed 1, R224i518, R336 (`temp/owned1/round4/tables_*.log`)

`latent.vote_full_tables --r3 <arm> --ref <ref>` on the merged `vote_full/<arm>/summary.json`. |ΔEF| (pp) /
VTC NMAE (%) / heart holes / PSNR (dB), af60 (hrv60 gives the same pattern; in the logs):

| N | R | R seed 1 | R224i518 | R336 | R336 seed 1 |
|---|---|---|---|---|---|
| 1 | 12.52 / 10.34 / 0.187 / 22.60 | 10.73 / 9.63 / 0.179 / 22.56 | 14.38 / 11.12 / 0.183 / 22.61 | 9.58 / 8.68 / 0.144 / 22.70 | 10.40 / 9.31 / 0.177 / 22.68 |
| 6 | 8.49 / 8.11 / 0.027 / 24.15 | 6.99 / 7.72 / 0.020 / 24.16 | 8.25 / 7.93 / 0.022 / 24.28 | 5.75 / 6.80 / 0.020 / 24.49 | 6.09 / 6.95 / 0.021 / 24.65 |
| 12 | 5.22 / 6.80 / 0.005 / 25.58 | 4.39 / 6.69 / 0.004 / 25.60 | 4.63 / 6.44 / 0.004 / 25.67 | 4.19 / 5.91 / 0.004 / 25.82 | 3.84 / 5.81 / 0.003 / 26.04 |
| 24 | 4.09 / 5.76 / 0.000 / 28.04 | 3.42 / 5.83 / 0.000 / 27.99 | 3.46 / 5.56 / 0.000 / 28.02 | 3.24 / 5.21 / 0.000 / 28.13 | 3.12 / 5.04 / 0.000 / 28.22 |
| 60 | 3.08 / 5.33 / 0 / 30.33 | 2.99 / 5.62 / 0 / 30.27 | 2.48 / 5.08 / 0 / 30.41 | 2.16 / 4.94 / 0 / 30.24 | 2.27 / 4.89 / 0 / 30.18 |

Paired differences, pooled af60 + hrv60, subject level (n = 180; Wilcoxon p), Δ|ΔEF| pp / ΔNMAE:

| N | R seed 1 − R | R224i518 − R | R336 − R | R224i518 − R336 |
|---|---|---|---|---|
| 1 | −2.03 (p 1e-9) / −0.72 (1e-8) | +1.43 (2e-3) / +0.73 (2e-4) | −3.07 (4e-14) / −1.43 (3e-15) | +5.00 (9e-18) / +2.16 (6e-21) |
| 6 | −1.49 (1e-8) / −0.44 (3e-4) | −0.19 (0.87) / −0.27 (0.08) | −2.33 (8e-13) / −1.27 (1e-14) | +2.14 (2e-11) / +1.00 (3e-12) |
| 12 | −0.78 (1e-4) / −0.08 (0.63) | −0.57 (0.02) / −0.30 (0.02) | −0.94 (2e-5) / −0.77 (1e-9) | +0.37 (0.14) / +0.47 (3e-6) |
| 24 | −0.54 (1e-4) / +0.11 (0.08) | −0.56 (2e-3) / −0.20 (0.12) | −0.79 (4e-4) / −0.43 (7e-5) | +0.23 (0.08) / +0.24 (2e-3) |
| 60 | −0.14 (0.08) / +0.27 (3e-4) | −0.62 (2e-6) / −0.23 (0.09) | −0.95 (2e-8) / −0.37 (9e-5) | +0.33 (0.01) / +0.14 (0.03) |

s/volume at N=60: R 5.36, R seed 1 5.33, R224i518 5.32, R336 12.38.

**Training-seed noise is large (item 4, R).** Same recipe, new seed: |ΔEF| −2.0 / −1.5 / −0.8 / −0.5 / −0.1 pp
at N = 1 / 6 / 12 / 24 / 60, with p as low as 1e-9 over test subjects. The test-subject p-values in docs/138/139
therefore do not cover the dominant variance: a different seed of the *same* arm "wins" at the same significance.
Seed spread at N=24 = 0.54 pp (≥ 0.5 → rule 4 fires for R); at N=60 0.14 pp. NMAE moves the other way at N ≥ 24
(seed 1 worse by 0.1–0.3), so neither seed dominates.

**R224i518 (item 2): decision = R336 stays the recipe** (the "init explains the gain" branch requires
|ΔEF| within 0.5 pp of R336 at N = 6, 12 and 60; it fails at N=6 by +2.14 pp, so 224-from-518 is not adopted).
Neither branch matches exactly: vs R336 it is within 0.5 pp at N=12 (+0.37) and N=60
(+0.33) but not at N=6 (+2.14) → init does not explain the gain at low N. vs R it is within 0.5 pp at N=6 (−0.19)
but not at N=12/60 (−0.57 / −0.62) → resolution is not the whole story at high N either. Read together with the
seed result: R224i518 − R (≤ 0.6 pp at N ≥ 6) is no larger than R seed 1 − R (0.5–1.5 pp), so the init effect is
not separable from seed noise with one seed each. R336's low-N advantage (−2.3 / −3.1 pp at N = 6 / 1; R224i518
−R336 +2.1 / +5.0) is larger than R's seed spread (1.5 / 2.0) and is the one difference this round supports as a
resolution effect. At N=1, R224i518 is worse than R (+1.4 pp).

### 6.4 Item 4: second seed of R336, and the seed rule

R336 seed 1 (job 65057958, eval 65064760; `tables_R336seed.log`, `tables_R336s1_vs_Rs1.log`). af60 |ΔEF| / NMAE /
holes / PSNR: N=1 10.40 / 9.31 / 0.177 / 22.68; N=6 6.09 / 6.95 / 0.021 / 24.65; N=12 3.84 / 5.81 / 0.003 / 26.04;
N=24 3.12 / 5.04 / 0.000 / 28.22; N=60 2.27 / 4.89 / 0 / 30.18.

Seed spread, subject level (seed 1 − seed 0, n = 180), Δ|ΔEF| pp / ΔNMAE:

| N | R | R336 |
|---|---|---|
| 1 | −2.03 / −0.72 | +0.57 (p 0.09) / +0.36 (0.01) |
| 6 | −1.49 / −0.44 | −0.08 (0.46) / +0.08 (0.48) |
| 12 | −0.78 / −0.08 | −0.28 (0.04) / −0.05 (0.44) |
| 24 | −0.54 / +0.11 | −0.09 (0.24) / −0.09 (0.06) |
| 60 | −0.14 / +0.27 | +0.02 (0.54) / −0.02 (0.48) |

R336 − R within each seed (Δ|ΔEF| / ΔNMAE, subject level):

| N | seed 0 | seed 1 |
|---|---|---|
| 1 | −3.07 / −1.43 | −0.54 (p 0.09) / −0.35 (9e-3) |
| 6 | −2.33 / −1.27 | −0.91 (2e-3) / −0.75 (3e-6) |
| 12 | −0.94 / −0.77 | −0.45 (0.04) / −0.74 (2e-9) |
| 24 | −0.79 / −0.43 | −0.34 (0.10) / −0.63 (5e-9) |
| 60 | −0.95 / −0.37 | −0.80 (5e-6) / −0.65 (4e-10) |

**Rule 4 fires for R** (spread 0.54 pp at N=24), **not for R336** (≤ 0.09 pp at N ≥ 24). Consequences:
- **Margin magnitudes involving R are retracted** (docs/138 §8, docs/139 §4): R's EF moves 0.1–2.0 pp between
  seeds, so single-seed R margins of that size are not established. In particular L − R (−0.17 pp at N=60,
  docs/138) and Rref / R224s518 − R (docs/139) are within R's seed spread. R seed 0 was the worse draw at N ≤ 24.
- **What replicates across both seed pairs:** R336 beats R on VTC NMAE at every N (−0.35 to −1.43) and on
  |ΔEF| at N ≥ 6 (−0.34 to −2.33; N=24 seed 1 p = 0.10). The size of the low-N |ΔEF| gain shrinks from
  −2.3 / −3.1 pp (seed 0) to −0.9 / −0.5 pp (seed 1). So docs/139's "R336 > R" holds in direction, with smaller
  EF margins at low N than reported; the NMAE gain is the robust part.
- **R224i518 (§6.2)** sits inside R's seed spread on |ΔEF| at N ≥ 6, so item 2 stays unresolved: one
  R224i518 seed against a high-variance R cannot separate init from resolution. Against R336 (low variance) it is
  worse at N ≤ 6 (+2.1 / +5.0 pp) and on NMAE at every N (+0.14 to +2.16), so it does not replace R336.

### 6.3 Item 3: phase-supervised confidence — FAIL (no full run)

2k-step fine-tunes of R best.pt (`--warm`, fresh OneCycle), val = strat-30 at step 2000 (`vote/<arm>/log.jsonl`).
ρ = mean over non-reference planes of Spearman(c̄, oracle s).

| arm | N=12 heart PSNR | ρ N=12 | holes N=12 | N=60 PSNR | ρ N=60 | c spread N=12 |
|---|---|---|---|---|---|---|
| R (no fine-tune, probe base) | 26.69 | 0.25 | 0.0001 | 30.00 | 0.47 | 2.63 |
| C0 (fine-tune, no aux) | 26.50 | 0.25 | 0.0001 | 30.11 | 0.47 | 2.73 |
| C+ λ 0.01 | 26.59 (+0.09 vs C0) | 0.37 | 0.0009 | 29.91 | 0.56 | 1.35 |
| C+ λ 0.1 | 26.02 (−0.49) | 0.39 | 0.0002 | 29.36 | 0.56 | 1.46 |

Rule (§3.3): ρ ≥ 0.6 AND ≥ +0.3 dB over C0 AND holes not up → **fails on all three at both weights**. The
supervision moves ρ only from 0.25 to 0.37–0.39 (N=12) and 0.47 to 0.56 (N=60), costs PSNR at N=60, and
halves c's spread. Consistent with docs/141 §3.7: the frames' phase is only weakly recoverable from image
content off the reference plane, so a ρ ≈ 0.4 ranking is worth ~0 dB. Per the rule, Rcsup (full 30k) is not run.
Caveats: 2k steps of fine-tuning; two λ only; the trunk trained at its normal lr, so a longer run could move ρ
further (not tested; the gate was fixed in advance).

## 8. What the seed result means, and the working rule (2026-11-03)

**Not a convergence failure (in loss).** Val heart PSNR N=12 / N=60 at 26k → 30k: R seed 0 26.65 / 29.92 →
26.69 / 30.00; R seed 1 26.75 / 30.24 → 26.78 / 30.25; R336 seed 0 26.58 → 26.61; R336 seed 1 26.79 → 26.76. Both
R seeds plateau (≤ 0.04 dB in the last 4k steps) within 0.1 dB of each other, yet test |ΔEF| differs 0.8–2.0 pp
at N ≤ 12. Reading (not tested): equally good L1 solutions differ in how well off-reference planes find the
target-phase frames, which drives low-N EF. Whether more steps would settle EF is untested (OneCycle anneals to
~0 at 30k; R224i518's `step{10000,20000,30000}.pt` could be full-test evaluated to see if EF still moves late).
Why R's seeds disagree and R336's agree is unknown (hypothesis, untested: 224 vs 518 init).

**Working rule (user decision):**
- Algorithm development on **R224, judged at N = 60** (or N ≥ 24). R seed noise at N=60: |ΔEF| 0.14 pp
  (p 0.08), VTC NMAE 0.27 (p 3e-4); at N=24 already 0.54 pp EF. Two seeds only: rough noise levels.
- Add a **second seed** when a margin at N=60 is < ~0.3 pp |ΔEF| or < ~0.5 NMAE. Do not decide low-N (N ≤ 12)
  questions on R224 (seed noise 0.8–2.0 pp).
- **Final model = R336**: retrain the winning idea as R336 before reporting.
- **Not R518:** vs R336 same |ΔEF| at N ≥ 6, VTC NMAE −0.1 to −0.5 and N=1 EF −1.2 pp better (docs/139), but ~3×
  cost (34.2 vs 12.4 s/volume mean; ~103 vs ~39 GPU-h training; K capped; host offload at D ≥ 18), one seed
  only, and worst on MIITT (n=3). Reconsider only if VTC / very-low-N EF becomes the headline, with a 2nd seed.

## 9. Repro (worktree root, svr env; submit from a login-like env: `unset ${!SLURM_@}`)

```bash
python -m pytest -q latent/test_round4.py latent/test_splat_r3.py latent/test_splat_v0.py      # 3 + 29 pass
sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/probe_vote.sh                         # item 1
S="--account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/vote_train.sh"
ARM=R224i518 OUT=temp/owned1/vote/R224i518_r4 sbatch -J vote_R224i518 $S                        # item 2
ARM=C0 STEPS=2000 OUT=temp/owned1/vote/C0_r4 sbatch -J vote_C0 $S                                # item 3
ARM=Cplus CSUP=0.01 STEPS=2000 OUT=temp/owned1/vote/Cplus001_r4 sbatch -J vote_Cp001 $S
ARM=Cplus CSUP=0.1 STEPS=2000 OUT=temp/owned1/vote/Cplus01_r4 sbatch -J vote_Cp01 $S
ARM=R EXTRA="--seed 1" OUT=temp/owned1/vote/R_seed1_r4 sbatch -J vote_Rs1 $S                    # item 4
ARM=R336 EXTRA="--seed 1" OUT=temp/owned1/vote/R336_seed1_r4 sbatch -J vote_R336s1 $S
# full test per arm (afterok on its training job), then merge + tables
CKPT=temp/owned1/vote/R224i518_r4/best.pt OUT=temp/owned1/vote_full/R224i518 sbatch -J vfull_R224i518 \
  --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/vote_eval_full.sh             # same for R_seed1, R336_seed1
python -m latent.eval_vote_full merge --out temp/owned1/vote_full/<arm>
python -m latent.vote_full_tables --r3 R224i518,R336 --ref R            > temp/owned1/round4/tables_vsR.log
python -m latent.vote_full_tables --r3 R224i518 --ref R336              > temp/owned1/round4/tables_R224i518_vsR336.log
python -m latent.vote_full_tables --r3 R_seed1 --ref R                  > temp/owned1/round4/tables_Rseed.log
python -m latent.vote_full_tables --r3 R336_seed1 --ref R336            > temp/owned1/round4/tables_R336seed.log
python -m latent.vote_full_tables --r3 R336_seed1 --ref R_seed1         > temp/owned1/round4/tables_R336s1_vs_Rs1.log
```

R224i518 keeps `step{10000,20000,30000}.pt` (EF-vs-steps not evaluated; best.pt was used).
