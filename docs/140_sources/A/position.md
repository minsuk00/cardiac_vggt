# Debater A (ADVOCATE): ENS-style corrector on top of the docs/138 vote

## Verdict: VIABLE WITH CHANGES
Viable only as a **reweighting-and-placement corrector on the vote (arm R/L), at long windows (N ≥ 24)**. It
outputs updates to each frame's confidence c and displacement Δ, never intensities, so every voxel is still made
of real pixels with provenance. Not viable at N ≤ 12 (see below).

## Residual F: per-frame re-projection residual against the current estimate
For each frame i of plane z: `e_i(x) = blur_2px(|I_i(x) − V_k(x + Δ_i(x))|²)`. Here `V_k` is the current
target-phase vote volume. It is computed from images + z + the model's own outputs only. Summary channels per
voxel: `r_min = min_i e_i` ("can any real frame explain V here?") and the weighted spread `Σ w_i e_i / Σ w_i`.

- **Gating-free?** Yes. It uses no t, no r, no label and no selection stage. Every frame goes through one
  uniform, permutation-invariant path (a per-frame map plus symmetric pooling). The target enters only through
  `V_k`, which is anchored by slot-0's reference, exactly as c already is. It is the learned form of classical SVR's
  robust slice/voxel reweighting (reconstruct, re-slice, residual, reweight). It is not candidate (c), because
  no 4-D cycle is built and no frame is assigned a phase. The objection that "it implicitly picks the right-phase
  frames" applies equally to the vote's c, which the contract already accepts.
- **Does it carry error information?** MEASURED (`A/probe_residual.py` → `A/probe.log`; 30 test subjects ×
  af60/hrv60 cohorts × 4 targets, saved R and C2 volumes from `vote_full/*/ef_in`, Δ = 0 frames from the bundles.
  Frames were checked bit-identical to the model's inputs: `chk` = 0). Median per-volume Spearman with |V_R − GT|
  over heart voxels:

| residual | N=12 Spearman / partial(edge) / AUROC(top-10% error) | N=60 |
|---|---|---|
| r_min | 0.45 / 0.39 / 0.73 | **0.44 / 0.37 / 0.76** |
| r_rms (equal-weight spread) | 0.50 / 0.42 / 0.78 | 0.39 / 0.29 / 0.76 |
| decode-vs-vote | **0.52 / 0.46 / 0.84** | 0.35 / 0.27 / 0.75 |
| edge control \|∇V\| | 0.34 / — / 0.69 | 0.31 / — / 0.70 |

  "Partial" removes the rank-linear effect of edge magnitude. So the residual's information is not just "errors
  sit on edges". The correlation is moderate, not PDE-grade.
- **Is it actionable?** MEASURED (`A/probe_reweight.py` → `A/reweight.log`). This is a hand-written, untrained
  ENS-style loop: `w_i = exp(−e_i/τ)`, `V_{k+1} = (1−β)V_k + β·Σw_iI_i/Σw_i`, with Δ = 0 and the reference plane
  kept. At N=60 with τ = 0.002 and β = 0.3, heart MAE falls monotonically: −2.2 / −3.3 / −3.8 / −4.1 / −4.2 % over
  steps 1–5, and step 1 helps in 8/9 volumes. **Caveat: n = 3 subjects (9 N=60 volumes, ACDC and CMRx23 only;
  the probe was stopped there to keep it light), and τ/β were picked from a 6-point grid on the same volumes.** It is a sign of life, not a result. Larger τ or β hurts badly
  (up to +81 %). At N=12 every setting hurts (+0.3 to +37 %). The "real frame near the target" is often missing,
  matching docs/138 §3's ceilings.
- **Is the problem ill-conditioned where ENS helps?** Yes, at long N. There is a large one-shot gap: at N=60 the
  oracle-weight real-pixel vote reaches 38.45 dB (Δ = 0), against ~30 dB for R (CITED docs/138 §3, §8). The
  failure mode is a blend: fragmented provenance and double edges on basal planes (CITED docs/138 §5, V2/L
  figures). That is exactly what `r_min` flags, because a blend of different states matches no single frame.
- Rejected alternatives: (a) reference plane only has one plane of support (Spearman 0.44 on that plane, but it is
  not volumetric). (b) Raw comparison against all frames is my F once weighted by the current c and smoothed.
  (c) A 4-D cycle with best-phase matching is self-gating and breaks premise 1. (e) Decode-vs-vote is the best raw
  correlate at N=12, but it imports generated content as the reference. I keep it only as an optional training
  ablation.

## Corrector design and training
- **Predictor:** frozen R (or L) `best.pt`. Run the trunk once, then cache its post-read frame tokens.
- **Corrector C:** a light per-frame CNN (DPT-sized at most, zero-init last layer) on
  `[I_i, e_i, c_i, Δ_i, r_min, spread, coverage, cached tokens]`. One mean-pooled cross-frame channel per plane
  keeps it permutation-invariant. It outputs `δc_i, δΔ_i` (Δ update capped, e.g. tanh × 3 mm, because free Δ
  diverged in V0/V1). Update `c ← c + β δc`, `Δ ← Δ + β δΔ`, then re-splat. β = 0.1 fixed.
- **Training (ENS recipe):** unroll K = 5 and detach each step's input. Loss = docs/138 loss (volume L1 + 0.5
  heart L1) **vs GT on every iterate**. No residual-minimisation loss: V1 and ENS both show it fails. Use
  random-subset episodes with N ~ U{12..60}.
- **Cost (UNVERIFIED estimate):** trunk once (the measured R cost; docs/138 L used K ≤ 36 at D=20 on 38 GB). The
  corrector touches pixels only, chunked over frames. At N=60, D=21 that is 1260 × 256² ≈ 83 M pixels per
  iteration. Detach keeps memory to about one step. Inference runs 5–20 steps and stops when mean `r_min`
  plateaus.
- **Why docs/134's 2-pass failure (−0.94 dB) does not refute this:** that pass re-ran a writer never trained on
  its own outputs (a score tuned to "my anchor is breathed", docs/134 §9b). ENS's unrolled training on its own
  iterates targets exactly that train/test shift.

## Cheapest decisive experiment (no training)
Extend `probe_reweight.py` to ≥ 40 test subjects × N ∈ {24, 60}, with τ/β chosen on val subjects only. Score
heart PSNR and nnU-Net EF/VTC on the iterates.
- **GO** (train the corrector): untrained loop gives ≥ +0.3 dB heart PSNR at N=60 in ≥ 70 % of subjects, with
  |dEF| not worse (paired).
- **NO-GO:** < +0.1 dB, or EF worse. If the hand-written loop cannot move the vote, a learned one has no
  evidence base.

A sharper version (one GPU eval, still no training) uses R's real c and Δ instead of Δ = 0.

## Strongest argument against my position
The residual compares the estimate against frames that are legitimately in other states. A low residual
therefore means "agrees with the current guess", not "correct". The loop can lock in and sharpen R's own phase
error, and the measured gains came from a sharp, nearly hard-min τ that snaps voxels to the single closest frame:
a self-confirming bias. The N=12 regime, where we most need help, got only worse. The best raw correlate there
(decode-vs-vote) imports generated content. And on the tiny probe the gain is ~4 % MAE, while docs/138 already
shows learned c is what carries the result. A better-trained single-pass c might take the same headroom without
iteration.
