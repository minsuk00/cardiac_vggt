# 138 — "Every frame votes": gating-free multi-frame CardioStitch as a confidence-weighted splat of real pixels

> **TL;DR & takeaway** (2026-10-16 → 10-20)
> - **⚠️ 2026-12-16: §8 EF numbers are Task114 (v2 n = 180; `summary_v3.json` = Task114 on v3 n = 326). CineMA-acdc on v3: `temp/owned1/vote_full/{R,L,C2}/summary_v3_cinema_acdc.json`, docs/147 §16 — |dEF| m60 R 3.60 / L 3.12 / C2 3.37, m1 R 15.2 / L 24.8 / C2 5.47 pp. Tables: `python -m latent.vote_full_tables --ef ef_cinema_acdc`. Under CineMA C2's N = 60 |dEF| lead over R/L disappears (R − C2 +0.22 n.s., L − C2 −0.26, L − R −0.48 pp) — docs/147 §16.**
> - **⚠️ 2026-11-02 (docs/143 §6.4): a second training seed of R moves |ΔEF| by 0.1–2.0 pp. Arm margins against R
>   below that size (e.g. L − R at N = 60) are not established; the p-values here cover test subjects, not seeds.**
> - **It works (full test, §8: 180 subjects × af60/hrv60, every frame a target, N = 1/6/12/24/60).** A volume
>   made ONLY of real acquired pixels, with per-voxel provenance and flagged (not filled) holes, recovers EF from
>   N ≈ 24 on: N=60 |dEF| 3.0–3.2 pp, slope 0.96–1.03, VTC NMAE 5.3 %, LV Dice ED 0.95, heart holes 0, heart PSNR
>   30.3–30.5 dB (one-frame floor: 20.8 dB, |dEF| 41 pp); N=24 |dEF| 3.8–4.0, NMAE 5.6, holes ~0.
>   **It degrades with few frames:** N=12 |dEF| 4.6–4.9 pp, holes 0.2–0.5 %; N ≤ 6 holes 1–19 % and EF biased
>   low (−6 to −21 pp) — a few frames per plane often hold no frame near the target state and a real-pixel
>   method cannot invent one. Best arm L (long-window training) at N ≥ 12, R at N ≤ 6.
> - **Reference only — the decode C2** (same trunk, generates the volume, can hallucinate; not measured here)
>   reaches lower EF error with fewer frames (N=60 |dEF| 2.38, N=12 3.41 pp) and higher PSNR at N ≤ 24; the vote
>   is +0.3–0.5 dB above it at N=60. Why the splat is the design choice: every voxel is traceable to acquired
>   pixels; the decode's extra accuracy is not verifiable content.
> - **n=20 analysis (§6–7; §8 is the definitive full-test result):** with N=60 consecutive frames per plane, arm **R** (random-subset training) matches the
>   latent-fusion decode C2 on **EF/VTC** — |dEF| 2.59 vs 2.08 pp, slope 1.00 vs 1.10, VTC NMAE 5.0 vs 4.9 %
>   (paired p = 0.52 / 0.60, n = 20, af60 + hrv60, every frame a target) — and beats it on heart PSNR,
>   **31.09 vs 30.75 dB** (p = 0.015, 15/20), above the writer's 30.47 (unmatched). Every voxel is real pixels with
>   provenance; heart holes 0. **At N=12 the decode still wins** (+2.0 dB, 20/20; EF 3.4 vs 4.9 pp, n.s.).
> - Learned confidence is what matters (equal weights −4 dB); Δ=0 (S) nearly matches PSNR at N=60 but biases EF;
>   free Δ + conf loss (V1) diverged. Cost: same linear-in-N trunk; this run's timings are confounded (§6).
> - **Design (V0, docs/137 + the goal):** latent-fusion trunk (224) reads all N·D frames; CardioStitch's DPT point
>   head, shared, runs on every frame's post-read tokens → per pixel a dense displacement Δ (uncapped) and a
>   confidence logit c; every frame's RAW pixels are forward-splatted to scanner+Δ with weight e^c,
>   coverage-normalised. No decoder, no generated fill; output carries coverage (holes) and per-voxel provenance.
>   Gating-free: image + z + one anchored target frame; no phase, breathing, order, selection, top-K or anchors.
> - **Step 0 gate (frozen trunk, no training) FAILED on dB but was a poor test** (§2): a linear probe on the
>   frozen trunk's post-read frame tokens ranks frames "right phase & at rest" with AUC 0.765 (test), but the
>   probe-weighted vote of all 60 real frames is 26.86 dB vs the matched decode 29.20 (oracle weights 35.71,
>   equal weights 24.42). Why it is not evidence against V0: CardioStitch takes the cardiac state by direct
>   attention to the reference's heart tokens (docs/126, global layer 3); in the latent trunk that path goes
>   reference → latent → gated read, and the frozen decode-trained trunk's read gates are |g| ≤ 0.052 — its frame
>   tokens barely hear the reference. The user decided to train the arms anyway.
> - **Step 1:** unit tests 14/14; init = equal-weight stack (exact); held-out gtae at init 98.7 dB (sanity);
>   head lr 1e-5 (2e-4 → Δ ran to 172 mm); one-episode overfit N=60: S (Δ=0) 42.7 dB, V0 31.6 dB (§3, §4.1).
> - **Step 2:** round 2 arms V0, V1, V2, R, C1, V4, S, L (jobs 64156284–91, `temp/owned1/vote/<arm>_v2`);
>   C2 = latent-fusion decode `seqbase_s30000`.

## 1. Code (worktree `../vggt-latent-fusion`, branch `exp/latent-fusion`, all new files under `latent/`)

| file | role |
|---|---|
| `latent/splat_v0.py` | `SplatTrunk` (LatentTrunkG returning the 4 DPT-depth token maps), `VoteHead` (CardioStitch DPT, last 1×1 conv zero-init → Δ=0, c=0; conf `fixed` = C1; `rigid` = V2; `render=fetch` = V4), `vote()` (weighted forward splat, chunked at eval), `fetch()` (V4), `run_vote()` |
| `latent/train_splat.py` | training (init from the CardioStitch 224 ckpt like latent fusion; episodes = 60-frame HRV + breathing streams, consecutive windows; `--sample rand` = R; `--conf-loss` = V1), val on the source-stratified 30 at N=12 (+ N=60 logged), requeue-safe |
| `latent/strat_val.py` | source-stratified val subset (6 per source, round-robin over centre/vendor) |
| `latent/test_splat_v0.py` | Step 1 unit tests |
| `latent/eval_vote.py` | Step 3 eval: af60/hrv60 test, EVERY frame a target (60/bundle), N=12 and 60, + all-90 val; EF via nnU-Net |
| `latent/scripts/gate_rank.py` | Step 0 gate |
| `latent/scripts/mem_vote.py` | s/step + peak memory vs K at D=20 |
| `latent/scripts/vote_figs.py` | gated 12-phase cine GIF, all-z figures with coverage / provenance / top-frame share, learned weight vs oracle score |
| `latent/vote_train.sh`, `latent/vote_eval.sh` | sbatch (spgpu2, 48g / 5 cpus as `sbatch/train_final_518.sh`, requeue + SIGUSR1) |

## 2. Step 0 gate (frozen `trunk224seq_s10000`, `temp/owned1/gate0/rank_v1/{gate.json,analyze.log}`)

Setup: every plane shows all 60 frames of its stream (consecutive), the target frame anchored. Val = the stratified
30 val subjects × 4 random targets (simulated streams, latent.train); test = 40 af60/hrv60 bundles × targets
t = 0, 15, 30, 45. Captured after each DPT depth (blocks 4/11/17/23): each frame's post-read patch tokens and its
plane's latent tokens. Label = oracle "right phase & at rest" (|Δphase| ≤ 0.5 of 12, |dz| ≤ 2 mm; positive rate
4.2 % val / 4.9 % test); reference plane excluded.

Scores: (a) cosine(frame token, same-position plane-latent token), averaged over all 16² positions ('all') or the
central 8² ('ctr'); (b) linear probe = logistic regression on [mean_p(norm frame tok ⊙ norm latent tok) at the 4
depths, mean_p(norm frame tok) at 23] (5120-d), L2 chosen on a held-out fifth of val subjects, refit on all val.

| score | val AUC pooled / within plane | test AUC pooled / within plane |
|---|---|---|
| cos all, block 4 | 0.513 / 0.676 | 0.510 / 0.673 |
| cos all, block 11 | 0.595 / 0.681 | 0.601 / 0.694 |
| cos all, block 17 | 0.378 / 0.398 | 0.404 / 0.399 |
| cos all, block 23 | 0.372 / 0.382 | 0.372 / 0.373 |
| **linear probe** | 0.759 / 0.769 (held-out) | **0.766 / 0.765** |

Vote (weights e^(z-scored score / τ) per plane, τ picked on val; reference plane = the target frame only; heart
PSNR as `tools/writer/oracle_probe.psnr`), test, 160 targets:

| weights | Δ = 0 | true breathing shift |
|---|---|---|
| linear probe (τ 0.1) | **26.86** | 27.15 |
| cos block 11 (τ 2) | 24.75 | 26.25 |
| equal | 24.42 | — |
| oracle e^s (docs/134 score) | 35.71 | 36.89 |
| latent-fusion decode, same targets | **29.20** | |

Gate rule (AUC ≥ 0.7 and vote > 29.12 dB): AUC passes, dB fails.

**Why the gate does not decide V0 (user's point, 2026-10-16).** docs/126: CardioStitch takes the cardiac state
by companions attending to the reference's heart tokens in global layer 3 (4 heads; blocking leaves 2 %), and
aligns breathing by comparing slices in layers 12–17. The latent trunk replaces global attention by write →
latent → gated read; in the frozen decode-trained trunk the read gates are |g| ≤ 0.052 in all 24 blocks
(measured from `best.pt`), so its frame tokens carry little of the reference, and nothing trained them to say
"this frame is useful for this target". The cosine-to-latent score also has no mechanistic basis. The gate
therefore tested frame tokens that cannot know the target well; training V0 end to end is the actual test.

## 3. Step 1

- **Unit tests** `latent/test_splat_v0.py`: 10/10 pass (L40S): init output = equal-weight stack of the plane's
  in-FOV frames (max err < 1e-4); vote = Σ e^c I / Σ e^c, invariant to a constant shift of c; zero-init layer gets
  gradient, read gates get gradient first (they are zero-init, so write/read weights only after the gates open);
  **permutation within planes: max |ΔV| 3.6e-7 vs 0.92 for the fault case** (pixels permuted, tokens not);
  any K = 1, 2, 7, 17; V4 fetch identities; V1 term gives no gradient into Δ; V2 shift layer trains.
  (A voxel no frame covers can show a neighbour's value through ~1e-6 float-rounding trilinear bleed with
  coverage ~1e-5: a flagged hole by the coverage map.)
- **Held-out gtae at init:** 98.7 dB on the stratified val (Δ=0 splat of the GT slices reproduces GT: plane
  order, z_scale and the splat are right). Trivially high; a sanity check, not a capacity measure.
- **Untrained floor** (equal-weight stack, Δ=0), stratified val N=12: 22.53 dB (one frame 20.53).
- **Real-pixel ceilings on the 30 stratified val episodes** (oracle weights within the shown windows):

| N (consecutive) | equal, Δ=0 | oracle, Δ=0 | oracle, true shift | best single frame, true shift |
|---|---|---|---|---|
| 12 | 22.66 | 24.38 | 27.09 | 26.61 |
| 60 | 24.38 | 38.45 | 39.52 | 38.62 |

  At N=12 no real-pixel method can reach the decode's ~27 dB on average; the vote is a long-window method.
- **Learning rate of the vote head.** train_trunk's lr 2e-4 on the pretrained DPT: Δ ran away (mean 172 mm,
  20.6 dB at step 100, one episode N=12). 5e-5 (CardioStitch's lr): 26.4 dB at 100 then regressed (25.3 at 300,
  Δ 10 → 24 mm, holes 0.5 → 4.5 %). Head 1e-5 (all lrs ÷4: 23.8 → 26.2 → 26.6 dB monotone, no holes; trunk at
  2e-4 with head 1e-5: N=60 28.97 dB at step 100, rising). **Arms use head 1e-5, trunk write/read 2e-4, frame
  blocks 1e-5** (train_trunk's).
- **One-episode overfit** (stratified val[0], vi = 6; oracle ceiling 23.5 / 27.9 dB at N=12, 45.2 dB at N=60
  with Δ=0): N=12 → 26.6 dB (above its Δ=0 oracle; ≥35 impossible there); N=60 → V0 (Δ + c) 31.6 dB at step 600,
  S (Δ = 0) **42.7 dB at step 200** (≥ 35 met; oracle 45.2), §4.1.
- **s/step + peak memory at D=20** (`mem_vote.py`, job 64135007, L40S, synthetic inputs, train step incl.
  AdamW): linear in K → arm L uses K ≤ 36.

| K | 12 | 16 | 20 | 24 | 30 | 36 | 48 |
|---|---|---|---|---|---|---|---|
| s/step | 7.1 | 9.6 | 12.0 | 14.6 | 18.6 | 22.4 | OOM |
| peak GB | 20.1 | 23.0 | 25.9 | 28.9 | 33.4 | 37.9 | — |

## 4. Arms (Step 2)

All 224, trunk + head from the CardioStitch 224 ckpt (`210823345_burst1noreg224dmax15_curatedv2`), 30k steps,
seed 0, loss = volume L1 + 0.5 heart L1, val every 2000 (stratified 30, N=12 → best.pt; N=60 logged).

| arm | knob | job | out |
|---|---|---|---|
| V0 | consecutive K~U{2..12} | 64135008 | `temp/owned1/vote/V0_s30000` |
| V1 | + confidence term γ e^c e − α c (1, 0.01), e = \|I − V_gt(x+Δ)\| with x+Δ detached | 64135009 | `V1_s30000` |
| V2 | Δ = per-frame rigid shift (linear on pooled block-23 tokens, zero-init) + dense | 64135010 | `V2_s30000` |
| R | random frame subsets per plane (reference plane = its consecutive window) | 64135011 | `R_s30000` |
| C1 | c fixed = 0 (equal weights) | 64135012 | `C1_s30000` |
| V4 | backward fetch from planes z, z±1 (softmax over their frames, neighbour bias −5 learnable) | 64135013 | `V4_s30000` |
| L | K~U{12..36} (36 = largest K that fits at D=20) | 64135339 | `L_s30000` |
| C2 | latent-fusion decode `temp/owned1/e2/seqbase_s30000` | 64055938 | |

**Primary metric = EF and the LV volume-time curve** (EF MAE / slope, VTC NMAE via nnU-Net over all 60 targets
of each af60/hrv60 bundle; user, 2026-10-16). Heart PSNR is secondary. best.pt is picked by val PSNR (N=12), so
the final eval also scores last.pt (step 30000) wherever the two differ.

Why L is ~3× slower per step: L draws K~U{12..36} frames per plane (mean 24) vs K~U{2..12} (mean 7) for the
others, and the step cost is linear in the frame count (memory probe above: 7.1 s at K=12 → 22.4 s at K=36, D=20).

### 4.1 Round 1 cancelled — bugs found, fixed, resubmitted (2026-10-16)

Round 1 (jobs 64135008–13, 64135339; out `*_s30000`, kept) was cancelled at step ~4500 (L ~1500). Step-4000
val (stratified 30, N=12 / N=60): V0 24.92/26.42, V1 24.51/25.78, V2 24.89/26.58, R 24.00/26.37, C1 24.06/24.79,
V4 24.32/26.44 (decode ~28.4 at N=60). Why cancelled:
- **NaN:** c was read as log(e^c) through DPT 'expp0' → inf once c > 88 → NaN (selection-only overfit, step 250).
  Now the raw channel is read and soft-bounded, c = 15·tanh(c/15).
- **Starved voxels:** weights e^(c − global max) fell under the splat's 1e-6 eps once the c spread grew (spread 94 →
  12.5 dB at step 300). prove-it (5 reviewers + verification) then found the same starvation via (a) the per-frame
  intensity gate applied after the softmax and (b) Δ moving a voxel's winning frame away; and that gate dropped
  4.3 % of heart-ROI pixels (dark tissue, measured on 10 val episodes) → bright bias. Now: softmax over the plane's
  frames inside the plane's FOV (any frame > 1e-3), all in-FOV pixels vote, voxel normalisation eps 1e-20.
- V1's clamp let c drift (fixed by the bound), V4's neighbour bias was frozen at lr 1e-5 (moved to 2e-4), V4 had no
  FOV gate, arm S was not wired, eval timings included recompiles (now a warm pass), resume had no config check.
- The permutation test passed only because the read gates were 0; with reads open: fp32 max |ΔV| 3e-4 vs fault
  0.94 (bf16 adds ~1-ulp reduction-order noise in attention).
- **Learned Δ hurts selection:** one-episode N=60 overfit: V0 (Δ + c) 31.6 dB at step 600; Δ = 0 (selection only)
  42.7 dB at step 200 (oracle 45.2) → new arm **S** (Δ = 0).

Round 2 (fixed code; tests 14/14; real-data smoke incl. resume + refused config change): jobs 64156284 V0,
…85 V1, …86 V2, …87 R, …88 C1, …89 V4, …90 S, …91 L (K ≤ 36); out `temp/owned1/vote/<arm>_v2`.

## 5. Results

### 5.1 Training-time val (stratified 30, heart PSNR, N=12 → best.pt; N=60 logged; round 2 = fixed code)

| arm | 2k N=12 / N=60 | 4k | 6k | mean \|Δ\| mm at 6k |
|---|---|---|---|---|
| V0 | 23.69 / 24.75 | 24.10 / 25.43 | 24.58 / 25.90 | 22.6 (2k 6.1, 4k 13.8: growing) |
| V1 | 23.27 / 25.13 | 23.51 / 24.90 | **13.72 / 13.72 diverged** | **2135** (Δ ran away) |
| V2 | 23.59 / 24.59 | 25.18 / 26.75 | **25.69** / 27.77 | 6.1 |
| R | 23.43 / 26.08 | 23.92 / 26.84 | 24.90 / **28.25** | 2.5 |
| C1 | 23.47 / 24.05 | 24.37 / 25.29 | 24.33 / 25.00 | 6.4 |
| V4 | 23.99 / 26.15 | 24.26 / 26.37 | 24.26 / 26.46 | 2.7 |
| S (Δ=0) | 23.71 / 26.78 | 23.85 / 26.52 | 23.89 / 26.63 | 0 |
| L (K 12..36) | 22.89 / 25.75 | | | 2.2 (2k) |

Step 8k (N=12 / N=60, |Δ| mm): V0 24.50 / 26.00 (16.5), V1 13.72 (diverged), V2 25.84 / 27.75 (5.6),
**R 25.42 / 29.46** (2.9), C1 25.15 / 26.01, V4 24.38 / 26.53, S 23.90 / 26.50; L at step ~3k (slow: K up to 36).
R at N=60 now exceeds the decode's ~28.4 on these subjects.

Step 10k (N=12 / N=60): V0 24.64 / 25.92, V1 13.71 (diverged), **V2 26.16 / 28.46**, **R 25.67 / 29.30**,
C1 25.30 / 25.97, V4 24.63 / 26.55, S 23.85 / 26.66; L (4k) 23.27 / 26.43. V2 now also clears the decode at N=60.

Step 12k (N=12 / N=60, |Δ| mm): V0 24.78 / 26.14 (17.1), V1 13.72 (diverged, |Δ| 8678), V2 26.30 / 28.59 (5.7),
**R 25.77 / 29.45** (3.8), C1 25.69 / 26.64, V4 24.72 / 26.84, S 23.97 / 26.80; L (4k) 23.27 / 26.43. Heart hole
fraction ≤ 0.5 % at N=12, 0 at N=60. Caveat: the ~28.4 decode figure is NOT matched (seq 10k ckpt, 4 random
targets); the matched comparison is C2 in §6.

Step 16k (N=12 / N=60, |Δ| mm): V0 26.38 / 28.54 (8.8), V2 26.58 / 29.03, **R 26.09 / 29.29** (4.1), C1 25.76 / 26.58,
V4 26.06 / 29.00, S 24.79 / 29.20 (0); V1 dead; L (4k) 23.27 / 26.43. Between 12k and 14k V0, V4 and S jumped
+1.7 to +2.4 dB at N=60 with no train-loss discontinuity and no requeue. Measured alongside: S's N=60 logc spread
5.8 → 7.5 → 8.2 (12k/14k/16k), V0's |Δ| 17.1 → 12.4 → 8.8 mm; C1 (fixed c) did not jump. So the gain tracks
confidence sharpening / Δ retreating (correlation, cause not tested). The arms are converging to ~29 dB at N=60
whether Δ is free, rigid, fetched or zero (S 29.20 ≈ R 29.29): at N=60 the vote, not Δ, carries the result.

Step 20k (N=12 / N=60, |Δ| mm): V0 26.56 / 28.79 (9.6), V2 **26.82** / 29.13 (6.9), **R 26.38 / 29.60** (5.3),
C1 25.79 / 26.50, V4 26.45 / 29.46 (3.9), S 24.97 / 29.36 (0); V1 dead; L (6k) 24.50 / 28.49 (2.6). Same picture:
N=60 spread among learned-confidence arms is 0.8 dB, Δ=0 within 0.24 dB of the best; Δ helps only at N=12
(V2 vs S +1.85).

Step 28k/30k (N=12 / N=60, |Δ| mm): V0 (28k) 26.72 / 28.78 (9.6), V1 (28k) 15.86 (diverged), V2 (28k) **27.01** /
29.25 (6.6), **R (28k) 26.69 / 30.00** (5.0), C1 (28k) 25.89 / 26.55, V4 (30k, final) 26.57 / 29.52 (3.9),
S (30k, final) 25.09 / 29.81 (0); L (10k) 25.53 / 29.41 (3.2). best.pt (chosen at N=12) vs 30k: S best 24k
25.11 / 30.03, V4 best 26k 26.58 / 29.46 — within 0.2 dB of last.

Figures (best.pt, local L40S, `figs/138/{S,V4}/`, `latent/scripts/vote_figs.py`): ACDC P102 af60 all-z at N=60, heart
PSNR S 34.39 (t00) / 32.27 (t30), V4 30.81 / 29.56. S t30 inspected: all 8 planes sharp, no holes (coverage
uniform), |error| only at edges, no visible ghosting/double edges; the reference plane takes one frame, other
planes blend a few. Learned weights vs oracle e^s on z0–z3: mass sits on the oracle's window (z2, z3 peaks coincide;
z0/z1 peaks within ~2–4 frames of the oracle peak, spread wider). Gated 12-phase cine CMRx23 P005: S N=1/6/12 =
22.0/23.0/23.4, V4 24.9/25.8/26.6; S's output there is visibly darker than GT on z5/z9 (intensity mismatch, not
holes), cause not checked.

Final (30k) val, N=12 / N=60: V0 26.75 / 28.81, V1 15.99 / 16.24 (best.pt = step 4k, pre-divergence), V2 **27.04** /
29.31, **R 26.69 / 30.00** (best = last), C1 25.91 / 26.59, V4 26.57 / 29.52, S 25.09 / 29.81; L still training.
Same figures for the other arms (best.pt), P102 all-z N=60 t00 / t30 and P005 gated cine N=12: R 30.06 / 28.72, 26.26;
V2 26.77 / 27.24, 27.29; V0 26.22 / 24.80, 26.95; C1 21.94 / 21.81, 26.45. On P102 the order is S > R > V4 > V2 > V0 >
C1, the reverse of the cine (V2 best, S worst) — one subject each, no ranking. V2 t30 inspected: z0–z6 sharp, but z7
(basal edge plane) blurred, with fragmented provenance (many frames each holding a small share) and the largest
error — the vote dilutes where no frame is clearly right. Ranking waits for §6.
L (12k snapshot) and V1 (best = 4k): P102 t00 / t30 32.54 / 26.79 and 20.34 / 20.05; P005 gated cine N=12 25.59 and
23.69 (`figs/138/{L_s12000,V1}/`). L t30 inspected: z0–z6 clean, uniform coverage; z7 (basal edge) again the
failure — fragmented provenance, bright double edges at the LV/RV wall, error concentrated there (same mode as V2).

Early reading (6k of 30k): arms whose Δ is restricted (V2 rigid + dense, R, V4, S) beat free Δ (V0, whose |Δ| keeps
growing; V1 diverged once its confidence term and free Δ fed each other). Learned confidence matters (V0 vs C1).

One-frame baseline (each window's first frame, reference plane = the target): 20.81 (N=12). Decode (latent fusion,
seq 224 10k) on the same subjects ≈ 28.4 at N=60 (gate run, 4 random targets). L: first val pending.

## 6. Final eval (af60 / hrv60 test, every frame a target; all-90 val)

Setup (`latent/eval_vote.py`, `latent/vote_eval.sh`, one spgpu2 job per model, jobs 64227484–92): best.pt of each
arm (L = frozen step-12k snapshot `temp/owned1/vote_snap/L_s12000`; L itself still training), C2 = latent-fusion
decode `seqbase_s30000/best.pt` through the same harness. Test = 20 af60 + 20 hrv60 bundles, **all 60 frames of the
reference plane are targets** (2400 volumes per N), consecutive windows N = 12 and 60. EF / LV VTC / Dice via
nnU-Net on every volume; GT EF from the same 60 GT volumes. VTC NMAE = mean |V_pred(t) − V_gt(t)| / max V_gt.
Outputs `temp/owned1/vote_eval/<model>/{psnr_summary.json, test/, ef_af60/, ef_hrv60/}`; seg masks kept in
`ef_seg/` (GPFS, 9600 per model). "frame" = one-frame baseline (each plane's first window frame, reference plane
at the target): 20.98 / 21.02 dB, EF 20.4 % (|dEF| 41) — every model is far above it.

**Test, heart PSNR (dB), pooled over subjects × 60 targets.**

| model | af60 N=12 | af60 N=60 | hrv60 N=12 | hrv60 N=60 | heart hole N=12 | sharp N=60 (af60) | LF / HF N=60 (af60) |
|---|---|---|---|---|---|---|---|
| C2 decode | **28.22** | 30.77 | **28.52** | 30.73 | — | 0.787 | 35.76 / 34.27 |
| **R** | 26.29 | **31.07** | 26.51 | **31.10** | 0.0020 | 0.792 | 35.29 / **35.44** |
| S (Δ=0) | 24.65 | 30.61 | 24.86 | 30.56 | 0.0129 | 0.843 | 34.63 / 35.20 |
| V4 | 26.51 | 30.23 | 26.74 | 30.22 | — | 0.750 | 34.35 / 34.72 |
| V2 | 26.79 | 30.19 | 26.96 | 30.24 | 0.0069 | 0.752 | 34.28 / 34.71 |
| L (12k) | 25.33 | 30.01 | 25.48 | 29.98 | 0.0033 | 0.810 | 34.00 / 34.64 |
| V0 | 26.63 | 29.65 | 26.86 | 29.72 | 0.0063 | 0.744 | 33.67 / 34.24 |
| C1 (c fixed) | 25.99 | 27.07 | 26.14 | 27.23 | 0.0100 | 0.623 | 31.02 / 31.71 |
| V1 (diverged) | 23.18 | 25.32 | 23.32 | 25.49 | 0.0124 | 0.558 | 28.31 / 31.29 |

Heart hole fraction is 0 at N=60 for every splat arm (V4 fetches, C2 decodes: no coverage). Per source, N=60
af60/hrv60, R vs C2: ACDC 26.6/26.5 vs 26.5/26.4, CMRx23 30.9/30.8 vs 30.8/30.8, CMRx24 35.5/35.3 vs 35.5/35.0,
CMRx25 34.4/34.8 vs 33.9/34.3, M&Ms 28.0/28.1 vs 27.1/27.2 — R ≥ C2 on every source.

**Test, EF / VTC (n = 20 subjects per rhythm; values af60 | hrv60).**

| model | N | \|dEF\| (pp) | slope | r | bias | VTC NMAE % | Dice LV ED / ES |
|---|---|---|---|---|---|---|---|
| C2 decode | 12 | 3.4 \| 3.5 | 0.88 \| 0.94 | 0.96 \| 0.95 | −1.2 \| −0.7 | 6.3 \| 5.1 | 0.93/0.92 \| 0.95/0.92 |
| C2 decode | 60 | **2.0 \| 2.2** | 1.11 \| 1.08 | 0.99 \| 0.98 | −1.2 \| −1.7 | 5.1 \| **4.7** | 0.96/0.95 \| 0.96/0.94 |
| R | 12 | 5.4 \| 4.3 | 0.97 \| 0.93 | 0.93 \| 0.93 | −3.9 \| −1.7 | 6.6 \| 5.6 | 0.90/0.88 \| 0.91/0.89 |
| **R** | 60 | 2.4 \| 2.8 | **1.00 \| 0.99** | 0.98 \| 0.98 | −1.5 \| −2.2 | 5.1 \| 4.9 | 0.96/0.94 \| 0.96/0.94 |
| V2 | 60 | 2.9 \| 3.0 | 1.04 \| 1.02 | 0.97 \| 0.97 | −1.6 \| −1.4 | 5.8 \| 5.5 | 0.95/0.93 \| 0.95/0.94 |
| L (12k) | 60 | 2.9 \| 3.5 | 1.06 \| 1.03 | 0.97 \| 0.96 | −1.7 \| −2.0 | 7.0 \| 6.6 | 0.95/0.93 \| 0.95/0.94 |
| S (Δ=0) | 60 | 3.9 \| 4.4 | 1.09 \| 1.05 | 0.98 \| 0.97 | −3.8 \| −4.1 | 6.0 \| 5.7 | 0.96/0.92 \| 0.96/0.92 |
| V0 | 60 | 4.4 \| 3.7 | 1.06 \| 1.02 | 0.94 \| 0.95 | −1.4 \| −0.9 | 7.0 \| 6.4 | 0.94/0.92 \| 0.94/0.93 |
| V4 | 60 | 4.6 \| 5.0 | 0.97 \| 0.95 | 0.97 \| 0.97 | −4.5 \| −4.6 | 6.1 \| 6.0 | 0.96/0.91 \| 0.95/0.91 |
| C1 | 60 | 6.0 \| 6.0 | 1.02 \| 0.99 | 0.94 \| 0.93 | −5.6 \| −4.9 | 8.3 \| 7.9 | 0.91/0.83 \| 0.91/0.85 |
| V1 | 60 | 60.0 \| 59.7 | 0.03 \| 0.03 | 0.40 \| 0.47 | −60 \| −60 | 20.2 \| 18.3 | 0.81/0.68 \| 0.78/0.71 |

N=12, other arms (|dEF| af60 | hrv60): V2 4.4 | 4.3, V0 4.8 | 5.1, L 6.0 | 5.5, V4 6.2 | 6.8, C1 5.8 | 6.1,
S 12.1 | 11.7 (bias −12 pp: with Δ=0 and only 12 frames the vote rarely holds an end-systolic frame), V1 47 | 50.

**Paired vs C2** (unit = subject, af60 + hrv60 averaged, n = 20, Wilcoxon; throwaway scratchpad script, not kept):

| model | N | \|dEF\| | VTC NMAE | PSNR | p \|dEF\| | p NMAE | p PSNR | PSNR wins vs C2 |
|---|---|---|---|---|---|---|---|---|
| C2 | 60 | 2.08 | 4.93 | 30.75 | | | | |
| **R** | 60 | 2.59 | 5.00 | **31.09** | 0.52 | 0.60 | **0.015** | **15/20** |
| V2 | 60 | 2.97 | 5.64 | 30.21 | 0.09 | 0.027 | 0.001 | 5/20 |
| L (12k) | 60 | 3.17 | 6.80 | 29.99 | 0.19 | 0.001 | <1e-4 | 2/20 |
| S | 60 | 4.14 | 5.89 | 30.58 | 0.001 | 0.004 | 0.18 | 6/20 |
| V0 | 60 | 4.08 | 6.69 | 29.69 | 0.006 | <1e-3 | <1e-4 | 1/20 |
| V4 | 60 | 4.79 | 6.06 | 30.22 | 0.001 | 0.001 | 0.001 | 5/20 |
| C2 | 12 | 3.44 | 5.69 | 28.37 | | | | |
| R | 12 | 4.85 | 6.11 | 26.40 | 0.22 | 0.48 | <1e-4 | 0/20 |
| V2 | 12 | 4.39 | 5.81 | 26.88 | 0.31 | 0.50 | <1e-4 | 0/20 |

**Val (heart PSNR, N=12 / N=60).** all-90: C2 27.30 / 29.09, R 25.51 / 29.01, V2 25.97 / 28.30, S 23.61 / 28.73,
V4 25.47 / 28.34, V0 25.64 / 27.81, L 24.39 / 28.20, C1 24.88 / 25.62, V1 22.59 / 23.95. old-30 N=60: C2 29.45,
R 29.52, S 29.55, V4 28.99, L 29.08. strat-30 N=60: C2 30.15, R 30.00, S 30.03. Val agrees with test: at N=60
R ≈ C2 (−0.08 on all-90), at N=12 C2 leads by ~1.8 dB.

**Cost (s/volume, `sec_warm` = min of 3 warm forwards after 1 warm-up, no compile).** Median over the 40 test
subjects, N=12 / N=60: R 0.87 / 6.69, V2 0.89 / 6.41, S 0.82 / 6.30, C2 0.97 / 27.4. ⚠️ Not a clean cost number:
per-subject N=60 values are bimodal for EVERY model (3.4–4 s on some subjects, 20–60 s on others of similar D,
e.g. CMRx24 P001 D=10: R 39.0 s, C2 39.9 s), jobs shared nodes (up to 5 per node), cause not checked. The isolated
probe (idle L40S, R, D=14) gave 1.24 s at N=12 and 6.36 s at N=60. No vote-vs-decode cost difference is claimed:
both are the same linear-in-N trunk; the vote replaces the decoder by a splat.

**Eval-harness fix (recorded because it cost a day).** `run_vote` resets dynamo after every forward with K > 16 (a
memory guard copied from training val), so in the first submission every N=60 target recompiled flex attention
(~15 s wall per target vs 3.4 s warm, ~30 min per bundle). `eval_vote.test()` now disables the reset over one
subject's targets and resets once at its end (verified on MNMs_A1K2P5, D=14: 6.4 s per N=60 target, 10.3 GB peak);
jobs were cancelled and resubmitted, resuming from finished bundles. Outputs are unaffected (only compilation
changes); `sec_wall` in the json still includes each subject's first compile and is not a cost figure.

## 7. Verdict

**At N=60 the vote model R matches the decode on EF/VTC and beats it on PSNR. At N=12 the decode still wins.**

- **EF / VTC (primary).** R at N=60: |dEF| 2.4 | 2.8 pp, slope 1.00 | 0.99, VTC NMAE 5.1 | 4.9 %; C2: 2.0 | 2.2,
  1.11 | 1.08, 5.1 | 4.7 — no significant difference (paired p = 0.52 |dEF|, 0.60 NMAE). R's slope is closer to 1
  (C2 over-contracts slightly), C2 has the lower |dEF|; neither wins. At N=12 R is 4.85 vs 3.44 pp (p = 0.22, n.s.)
  with lower LV Dice (0.90 vs 0.93 ED).
- **PSNR.** N=60: R 31.09 vs C2 30.75 (+0.34 dB, p = 0.015, 15/20), higher HF PSNR (35.44 vs 34.27), R ≥ C2 on every
  source. N=12: C2 +2.0 dB, 20/20 — 12 real frames per plane often hold no frame at the target state; a vote of
  real pixels cannot invent one, a decoder can.
- **vs the writer (docs/134: 30.47 dB, EF MAE 3.97; same 20 af60/hrv60 subjects, its own target set — not verified
  identical):** R at N=60 31.09 dB, |dEF| 2.59. Better on both; unmatched comparison.
- **What carries it.** Learned confidence: C1 (equal weights) is 4 dB and 3.4 pp |dEF| worse. Δ adds little PSNR at
  N=60 (S, Δ=0: 30.58, p = 0.18 vs C2) but matters for EF (S bias −4 pp at N=60, −12 at N=12). Random-subset
  training (R) beats consecutive windows (V0) by 1.4 dB and 1.5 pp. Rigid Δ (V2), backward fetch (V4) and long
  windows (L, 12k snapshot only) are all below R; V1 (conf loss) diverged.
- **What the vote gives that the decode does not:** every voxel is a weighted average of real acquired pixels, with
  explicit Δ and per-voxel provenance/coverage; heart holes 0 at N=60, 0.2 % at N=12 (flagged, not filled).
- **Cost:** same trunk, linear in N; this run's per-volume timings are confounded (§6) — no difference claimed.
- **Motion model: breathing and cardiac are NOT separated.** Per frame and pixel the head emits one Δ (3-D, a dense
  per-frame DVF) and one confidence c (`latent/splat_v0.py` `VoteHead`); a single Δ absorbs breathing + cardiac
  motion, and nothing in loss or architecture splits them (gating-free: no phase/breathing input). Closest analogue:
  V2 (per-frame rigid shift + dense residual) — the rigid part is not constrained to be breathing (not checked
  what it learned), and V2 is below R. The only design that split them explicitly is the docs/134 writer (anchor
  through CardioStitch for the cardiac state; rigid breathing shift + per-patch offset for the other frames).
  Why the split buys little: docs/134 §1 measured breathing as a CONTENT loss (a breathed frame images the wrong
  cross-section; true-position placement 25.84 < model 26.53), so the remedy is choosing near-rest frames — which
  is what c does. Consistent here: S (Δ = 0) is within 0.5 dB of R at N=60; R's mean |Δ| ≈ 5 mm acts as a
  correction that matters for EF and at N=12 (inference from the arm comparison, not a decomposition measurement).
  Untested probe: correlate V2's rigid shift / R's low-frequency Δ with the simulated breathing displacement.

Recommendation (n=20, **superseded by §8**): R is the end-state candidate for long windows (N=60: decode-level
EF/VTC, +0.3 dB, real pixels with provenance). At N=12 it does not replace the decode.

**L at 30k (final, same 20 + 20 test bundles, job 64239657, `temp/owned1/vote_eval/L`):** PSNR N=60 **31.27 |
31.26** (best arm; R 31.07 | 31.10), N=12 26.18 | 26.40; N=60 |dEF| 2.7 | 2.8 pp, slope 1.07 | 1.02, VTC NMAE
5.7 | 5.3 %, Dice LV ED 0.96. Not paired-tested at n=20 (the full-test §8 supersedes it).

## 8. Full-test N sweep (180 subjects, R / C2 / L, 2026-10-19 → 20)

Setup: af60 / hrv60 bundles for all 180 test subjects built by the unchanged evaluation builder
(`latent/build_eval60_full.{py,sh}`, `temp/owned1/eval60_full`); check job: all 360 bundles' frames 0..23 and
pos_per_plane bit-identical to the existing af24 / hrv24 bundles, the 40 probe bundles bit-identical to
`scratch/interp/eval60` (ALL CHECKS PASSED). Eval `latent/eval_vote_full.py` + `latent/vote_eval_full.sh`
(jobs 64241193 R, 64241194 C2, 64241195 L = 30k best.pt), 30 array tasks per model. Every frame of the
reference plane is a target (60 per bundle); per plane one window centre drawn from the manifest seed, windows
N = 1, 6, 12, 24, 60 consecutive and **nested** (asserted), so N=12 ⊂ N=24 ⊂ N=60 with identical breathing /
R-R; reference plane = window at the target. EF / VTC / Dice via nnU-Net on every volume (seg masks kept in
`<task>/ef_seg`); "frame" = one-frame baseline. Summaries `temp/owned1/vote_full/{R,C2,L}/summary.json`.

**Pooled af60 + hrv60 (n = 360 bundles; per-rhythm tables in the merge logs — af60 and hrv60 agree within
~0.3 dB / 0.6 pp).**

| N | PSNR R | PSNR L | PSNR C2 | \|dEF\| R | \|dEF\| L | \|dEF\| C2 | slope R / L / C2 | NMAE R / L / C2 | hole R / L |
|---|---|---|---|---|---|---|---|---|---|
| frame | 20.80 | 20.80 | 20.80 | 41.2 | 41.2 | 41.2 | 0.35 | 17.5 | — |
| 1 | 22.64 | 22.42 | **25.23** | 12.59 | 21.15 | **5.17** | 0.88 / 0.69 / 0.99 | 9.91 / 12.46 / **7.10** | 0.187 / 0.129 |
| 6 | 24.25 | 24.05 | **26.61** | 8.01 | 9.00 | **4.44** | 0.89 / 0.89 / 0.99 | 7.84 / 8.34 / **6.41** | 0.026 / 0.011 |
| 12 | 25.69 | 25.57 | **27.91** | 4.94 | 4.62 | **3.41** | 0.92 / 0.98 / 1.01 | 6.49 / 6.59 / **5.66** | 0.0045 / 0.0020 |
| 24 | 28.18 | 28.15 | **29.19** | 3.98 | 3.80 | **2.80** | 0.92 / 1.01 / 1.01 | 5.55 / 5.76 / **5.34** | 1e-4 / 2e-4 |
| 60 | 30.34 | **30.54** | 30.08 | 3.17 | 3.00 | **2.38** | 0.96 / 1.03 / 1.01 | 5.25 / 5.42 / **5.12** | 0 / 0 |

**Per rhythm and per source** (all N, R / L / C2: PSNR, hole, |dEF|, slope, NMAE): `latent/vote_full_tables.py`
→ `temp/owned1/vote_full/tables.log`. af60 and hrv60 agree within 0.3 dB / 0.6 pp at every N. Per source,
L at N=12 / N=60 (|dEF| pp, af60 | hrv60): ACDC 5.6 | 5.8 / 3.7 | 3.6, CMRx23 3.8 | 4.1 / 2.8 | 2.8, CMRx24
3.8 | 3.6 / 3.0 | 2.7, CMRx25 5.5 | 4.6 / 2.7 | 3.3, M&Ms 4.5 / 2.9 | 3.0 (hrv60 M&Ms in the log). Per-source EF
slopes are noisy (0.6–1.1 at N ≥ 12) where the EF range is narrow (CMRx24 = healthy volunteers); this holds for
C2 too (CMRx24 N=60 0.89 | 0.90), so read slope on the pooled set.

**Paired vs the decode C2 (reference; unit = bundle, n = 360 = 180 subjects × 2 rhythms — not independent, so p
is optimistic; Wilcoxon; `latent/vote_full_tables.py`). Δ = model − C2; "wins" = bundles where the model is better.**

| N | R ΔPSNR (wins) | R Δ\|dEF\| (wins, p) | R ΔNMAE (p) | L ΔPSNR (wins) | L Δ\|dEF\| (wins, p) | L ΔNMAE (p) |
|---|---|---|---|---|---|---|
| 1 | −2.60 (0) | +7.43 (76, 2e-39) | +2.81 (2e-33) | −2.81 (0) | +16.0 (24, 1e-55) | +5.36 (1e-52) |
| 6 | −2.36 (0) | +3.57 (103, 1e-22) | +1.43 (3e-18) | −2.56 (0) | +4.56 (93, 7e-25) | +1.93 (6e-28) |
| 12 | −2.22 (0) | +1.53 (127, 3e-11) | +0.83 (8e-11) | −2.35 (1) | +1.21 (142, 4e-7) | +0.92 (2e-12) |
| 24 | −1.01 (35) | +1.18 (114, 1e-10) | +0.20 (3e-3) | −1.04 (31) | +1.01 (120, 7e-12) | +0.42 (3e-7) |
| 60 | **+0.26 (262)** | +0.79 (129, 2e-9) | +0.13 (1e-3) | **+0.46 (273)** | +0.62 (135, 4e-8) | +0.30 (1e-5) |

L − R at N=60: +0.20 dB (246/360 wins), |dEF| −0.17 pp (p = 0.10, n.s.), NMAE +0.17 % (p = 0.007); at N ≤ 6 L is
worse than R on EF (L's long-window training never sees short windows; m1 slope 0.69).

Per source at N=60 (PSNR / |dEF| pp; R | L | C2): ACDC 27.32/3.07 | 27.51/3.61 | 27.47/2.97; CMRx23 32.47/3.06 |
32.61/2.80 | 32.38/1.96; CMRx24 32.40/2.77 | 32.51/2.85 | 32.29/2.02; CMRx25 32.86/3.55 | 33.24/3.02 |
32.26/2.45; M&Ms 26.55/3.23 | 26.69/2.95 | 26.21/2.55 — C2 has the lowest |dEF| on every source; ACDC PSNR goes to C2
over R.

Cost (median `sec_warm` s/volume, R / L / C2): N=1 0.10 / 0.10 / 0.14, N=12 0.89 / 0.88 / 0.99, N=60 5.03 / 5.05 /
5.30 — linear in N, vote ≈ decode (same trunk; jobs shared nodes, so not a clean benchmark).

**Verdict (definitive; the question is whether the real-pixel vote works, not whether it beats the decode).**

- **Works from N ≈ 24.** Pooled 360 bundles, L / R: N=60 |dEF| 3.00 / 3.17 pp, slope 1.03 / 0.96, bias −1.4 /
  −1.8 pp, VTC NMAE 5.42 / 5.25 %, LV Dice ED 0.95, heart holes 0, PSNR 30.54 / 30.34 dB; N=24 |dEF| 3.80 / 3.98,
  NMAE 5.8 / 5.6, holes ≤ 2e-4. No amplitude regression to the cohort mean (slope ≈ 1, unlike the flat-EF
  models of docs/22–25), and it holds on every source and both rhythms. Every voxel is a confidence-weighted
  average of acquired pixels with explicit Δ and provenance.
- **Usable at N=12, degraded at N ≤ 6.** N=12 |dEF| 4.6 / 4.9 pp, slope 0.98 / 0.92, holes 0.2 / 0.45 %. N=6:
  |dEF| 8–9 pp, bias −6 to −7, holes 1–2.6 %; N=1: |dEF| 13–21 pp, bias −12 to −21, holes 13–19 %. Mechanism (by
  construction, not separately measured): with few frames per plane the window often holds no frame near the
  target (esp. end-systole), and a real-pixel splat cannot synthesise one — the shortfall shows up as flagged
  holes and an EF biased low, not as invented anatomy.
- **Arms.** L (long consecutive windows) is the best arm at N ≥ 12 (L − R at N=60: +0.20 dB, |dEF| −0.17 pp,
  n.s.); R (random subsets) is better at N ≤ 6 (L never trained on short windows; L m1 slope 0.69). Learned
  confidence is essential (equal weights −4 dB, §6).
- **Decode C2 as reference.** C2 reaches lower EF error with fewer frames (|dEF| 2.38 at N=60, 2.80 at N=24,
  3.41 at N=12; paired p ≤ 1e-3 vs the vote at every N) and 1–2.8 dB higher PSNR at N ≤ 24; the vote is
  +0.26 (R) / +0.46 (L) dB above it at N=60 (≈ 75 % of bundles). C2 generates the volume, so its extra accuracy
  at short windows is not traceable to acquired pixels — whether it hallucinates was NOT measured here.
- n=20 (§6) was underpowered for the EF comparison (p = 0.52); its numbers stand, its "matches C2 on EF" does not.
  The writer (docs/134, 30.47 dB) has no full-test number; comparison stays unmatched.
- Open: a hallucination measurement for C2 (e.g. structure present in its output but absent from every
  acquired frame), figures of L 30k on the full test set, a clean cost benchmark.
