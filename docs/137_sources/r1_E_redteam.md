# r1 — E (red team + new ideas)

## 0. New measurement (CPU, no training): can a decoded guide pick real pixels for free?

Script: `debate2/guide_merge.py`. All 40 af60/hrv60 test bundles × 12 targets (same targets and mask as docs/135 §10). Correctness check: my recomputed guide PSNR equals the stored `trunk8`/`trunkall` value for every subject, exactly.

Setup:
- **Guide G** = the saved seq-224 latent-fusion output.
- **Frames** = every frame of the plane at its ACQUIRED position (identity placement, no breathing correction).
- **Per-pixel weight** w_f = exp(−(LP(I_f) − LP(G))² / 2s²), with LP = Gaussian σ = 2 px.
- **full** = (Σ w·I + G) / (Σ w + 1).
- **hf** = LP(G) + Σ w·HP(I) / (Σ w + 1).

| arm (heart PSNR, n = 40) | N=8 | N=60 |
|---|---|---|
| guide (latent fusion) | 26.43 | 29.12 |
| plain mean of the plane's frames | 22.20 | 24.07 |
| guide-agreement merge, best s (0.02, full) | 26.11 (3/40 beat guide) | 28.54 (2/40) |
| other s / hf variants | −0.8 to −1.9 dB | −1.2 to −2.3 dB |
| LP(GT) alone (perfect low-pass guide) | 28.73 | 28.73 |
| LP(GT) + agreement-weighted real HF (hf, s = 0.02) | 30.73 | **33.85** |

**What this shows:**
1. The latent-fusion output (29.12) is worth about a σ ≈ 2 px blurred GT (28.73).
2. **Real frames carry the missing high frequencies.** With a perfect low-pass guide, agreement-selected real HF adds +5.1 dB at N=60 and +2.0 dB at N=8. This holds even at identity placement.
3. **A hand-set intensity comparison against our current guide selects the WRONG pixels.** It loses at every s, on 37–40 of 40 subjects. Wrong-phase and breathed frames agree with a blurry guide about as well as right ones do.

So "compare to a guide" (docs/136 R4) is right in principle, but it must be LEARNED, in feature space. No closed-form kernel on intensities works. This result is the yardstick for everything below. (The gtguide "full" arms in the JSON leak GT; ignore them.)

## 1. Red team: the obvious failure of each expected position

**A — every frame predicts Δ + confidence, softmax-splat all of them.**
- **Confidence collapse = mean blur, and the floor is measured.** If the logits flatten, the output is the plain mean: 24.07 here, 26.62 for "all 60 averaged at true position" (docs/134 §4, sharpness 0.60).
- **Scores computed from a frame alone do not rank frames.** The writer's own ranking of 60 frames gave −0.39 dB. With selector candidates it gave +2.01 dB (docs/134 §7).
- **Rebuttal A must make:** after the trunk's READ, frame tokens have seen the latent, which contains the reference. Untested.
- **Δ hurts good frames.** CardioStitch moves right-phase rest frames and loses ~5 dB (36.17 placed directly vs 31.15 through the model). A shared Δ head must learn "identity when right, large when wrong", and wrong-phase transport is capped at ≤ 1.4 dB (R6 oracle).
- **Softmax over N is not N-free.** The denominator collects N near-misses, so a temperature tuned at K ≤ 12 is an implicit K at N = 190. Needs a test at N = 60 vs 190 with K ≤ 12 training.

**B — the latent fetches real pixels by attention.**
- **Already measured, and losing.** Arm B (per-64²-cell softmax over the plane's raw-pixel features) is at 25.41 vs base 26.80 at N = 12, 14k steps. Arm C is at 24.66 (docs/135 §13.5).
- **The latent alone cannot carry resolution.** Arm A gtae = 21.6 dB.
- **Attention output is a convex combination, i.e. an average.** At a 4×4-px cell it quantises where a pixel comes from unless an offset is added.
- **E1 v1 "copy" reached 36.85 only with ORACLE frames.**

**C — keep decoding, add consistency/uncertainty.**
- The decoded output sits on the σ ≈ 2 px line (§0). Its own ceiling is 34.6 (gtae) vs 33.9–39 for real pixels.
- The writer's +1.35 dB edge is mostly high frequency (+2.2 HF vs +0.5 LF, docs/136).
- An uncertainty map without paired real data is uncalibrated. Trust is not bought with a second generated image.

**D — precision-weighted ML fusion in a canonical space.**
- An inverse-variance mean is still a mean. In dynamic voxels (3–5 % of the volume, where EF lives) the frame distribution is bimodal (ED-like vs ES-like). A Gaussian posterior mean puts the wall between the two modes, so it ghosts.
- **Precision has to be learned, which is A's collapse risk again.** §0 shows the closed-form version (precision from guide residual) fails.
- "Canonical space" implies transport of wrong-phase frames, measured ≤ 1.4 dB.
- A robust (Student-t / Tukey) kernel fixes the bimodality only if it is seeded on the right mode, and seeding needs a good guide: back to §0.

**Common lesson.** Every proposal reduces to one per-pixel decision: *which real frames are right here*. The only measured working signal is a learned comparison against something that knows the target phase.

## 2. New ideas (gating-free, any N, uniform, simple)

**N1 — Pointer reconstruction ("every voxel points to one acquired pixel").**
- **What.** Per output pixel of plane z, a logit over every frame of planes z−1, z, z+1, from dot(q(x), k_f(x + u_f)):
  - q = the trunk latent read at x (it knows the reference);
  - k_f = frame f's post-read token map (the same head for every frame);
  - u_f = a small bounded offset (breathing).
- **Output.** Train with a softmax and anneal to hard (Gumbel straight-through). Output = I_f*(x + u_f*), one real pixel per voxel. The provenance map IS the output.
- **Properties.** Permutation-invariant (set softmax), any N, no K, one path for every frame.
- **Risks.**
  - Hardness forfeits averaging: soft top-4 beat the best single frame by +1.21 dB (37.38 vs 36.17).
  - Seams between patches.
  - At N ≤ 12 the right pixel often does not exist: in-window oracle 22.3/23.1 vs latent 25.4/26.4. So a pure pointer caps below latent fusion there.
- **Verdict:** trustworthy, but not quality-safe at short N.

**N2 — Decode-then-explain: "the decoder draws the low frequencies, real frames supply the detail, and the model decides per pixel."**
- **What.** Output = LP(G) + Σ_f π_f(x) · HP(I_f)(x + u_f), with π a softmax over {all frames of the neighbouring planes} ∪ {"none"}.
  - G = the existing latent-fusion decode.
  - π comes from learned q·k (as in N1) and uses the same head for every frame.
  - "none" = keep G's own HF, flagged.
- **Why this split.** It is exactly what §0 measured: the decoder is good at LF (≈ σ 2 px GT), and real frames hold +5.1 dB of HF *if* selection is right. Generated content is confined to LF ≤ σ 2 px, where clinicians cannot see "texture invention". Edges and texture are real or explicitly flagged "none".
- **How it meets the premises.**
  - Gating-free: π is learned only from the reconstruction loss.
  - Any N: set softmax.
  - Uniform: every frame goes through the same q·k.
- **One sentence:** "a blurry consensus from all frames, sharpened only with pixels that were actually acquired."

**N3 — Cine-as-a-set with a coverage loss (a training signal, pairs with N1/N2).**
- **What.** Run the trunk once and read out a volume for every frame of the reference plane as the anchor. This gives the whole cine with no phase labels (targets = reference frames).
- **Coverage loss.** On REAL RT data with no GT: every acquired frame of plane z must be matched by some output's plane-z slice, min over outputs (Chamfer in time). This gives gating-free, self-supervised fine-tuning on Zenodo 10117943.
- **Risk (hypothesis).** The loss is per plane, so it does not enforce cross-plane consistency. Use it only as an auxiliary loss.

## 3. Judgement against the premises

| | gating-free | any N | uniform | simple | trust | expected PSNR (hypothesis) |
|---|---|---|---|---|---|---|
| A splat-all + conf | yes | softmax T risk | yes | yes | high | 29–31 if logits learn; 24–27 if they collapse |
| B attention fetch | yes | yes | yes | medium | medium (averaged pixels) | measured losing (−1.4 dB, arm B) |
| C decode + UQ | yes | yes | yes | yes | low | 29.1–29.7 (measured) |
| D precision fusion | yes | yes | yes | medium | high | ghosting in dynamic voxels |
| N1 pointer | yes | yes | yes | **very** | **highest** | ≥ writer at N=60; < latent at N ≤ 12 |
| **N2 decode-then-explain** | yes | yes | yes | yes | high (generated = LF only, flagged) | **≥ 29.1 by construction (π→none); bound 33.9 at N=60, 30.7 at N=8** |

**Top pick: N2.** Reasons:
- It is the only design that cannot fall below latent fusion: "none" recovers G.
- It keeps the latent decoder's measured strengths (EF MAE 2.8–3.5, N ≤ 12) and spends real pixels only where they help.
- Its ceiling under perfect selection is measured (33.85 / 30.73), above the writer (30.47).
- **Honest weakness:** §0 shows the selection is the whole problem and is NOT free. N2 lives or dies on the learned q·k comparison.

**Cheapest falsifying experiment** (no new architecture training; ~1 GPU-day, head only):
1. Freeze the seq-224 trunk and decoder; cache trunk read-tokens for the 628 training subjects' episodes.
2. Train only q, k (two linear layers) + the "none" logit, with the N2 output formula and L1, identity placement (u = 0).
3. Kill criterion: on the 40 test bundles at N = 60, N2 must beat the guide by ≥ +0.5 dB on ≥ 30/40 subjects AND not lose at N = 8.

Before that, a zero-training sanity check: a linear probe from frozen post-read frame tokens to the §0 GT-guided weights (w from LP(GT)). If the probe's R² is near zero, the trunk tokens do not encode "is this frame right here", and N1/N2/A/D all need a different comparison signal.
