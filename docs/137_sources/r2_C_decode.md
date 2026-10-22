# C, round 2: rebuttal and revision

## 1. Strongest objection to each other position

**A (every frame votes, weight e^c).**
- A's own table limits the design.
  - The 36.86 dB uses oracle scores.
  - With score noise σ=4 it falls to 32.2, and that is still on a partial subset with no M&Ms or CMRx25.
  - With a 12-frame window, even oracle weights reach only 24.88, below latent fusion at N=8 (26.3/26.6).
- Two measured facts cut against learned weights:
  - The writer's learned score could not find good frames on its own (−0.39 vs +2.01 dB, docs/134 §6.5).
  - Running right frames through a learned Δ costs ~5 dB (36.17 → 31.15, E §1).
- My round-1 probe adds a third. A real-pixel blend fits the acquired breathed frames *better than the GT does* (writer residual 0.87× the GT's), and the more it does so, the larger its error (ρ = −0.52). "Convex combination of acquired intensities" therefore does not mean "correct end-expiration anatomy".

**B (fetch).**
- The ceiling is an 8×8 patch oracle chosen by GT-SSE, so it is a collage that sees the answer.
- B's own control shows offset search buys +2.7 dB even against the wrong level, 30 mm away. The K=12 ceiling (~29–31) is inflated by that much.
- The closest measured relative, arm B (pixel softmax), trails base by 1.4 dB at 14k steps.
- At N≤12 B accepts falling below decode. That gives up the regime where real-time scans actually live.

**D (precision fusion + prior).** This is the strongest position: the decoder is in the sum, so its floor is structural. Objections:
1. **Swamping.** D's own arithmetic says each wrong frame needs a ≥5.2-nat log-precision gap at N=190, learned with no selector. That is exactly the writer's failure.
2. **Ghosting in moving voxels.** A Gaussian mean of bimodal ED-like and ES-like frames ghosts (E §1).
3. **The real-share map ρ is self-reported, not measured.** λ is the model's opinion of itself; nothing checks it against data. My probe shows that a check based on data needs a search over breathing offset r.

**E (N2: decode LF + real HF, with a "none" option).**
- E's own §0 shows that hand-set agreement with the current guide picks the wrong pixels on 37–40 of 40 subjects. N2 rests entirely on a learned q·k that does not exist yet.
- Residual risk (hypothesis): if q·k is wrong at a moving edge, wrong-phase HF gives a double edge. A double edge is worse for segmentation than blur.

## 2. What I concede, and how my design changes
1. **The blur is recoverable from real pixels, and my fix was too small.**
   - E measured that the decode ≈ a GT blurred at σ≈2 px (29.12 vs 28.73).
   - LP(GT) plus correctly selected real high frequencies (HF) gives 33.85 at N=60 and 30.73 at N=8.
   - My raw-pixel skip (a) would have learned this implicitly and without provenance. Making the real-HF term explicit is strictly better for trust.
2. **My naive data-consistency check is weak.** ρ = 0.25 after normalisation, so it is not yet a trust signal.
3. **Uncertainty without paired real data is uncalibrated (E).** Its calibration must come from Zenodo 10117943 / MIITT.

**Revised design (my position moves to E's N2, with D's continuous hand-off):**
- **G** = the latent-fusion decode, unchanged; it is the low-frequency (LF) base.
- **HF term** = Σ_f π_f(x)·HP(I_f)(x+u_f).
  - π is a set softmax over the frames of planes z−1..z+1 plus a "none" slot.
  - Logits come from one shared q·k on post-read tokens.
- **Shown with the output:** "% inferred" = π_none. Data consistency with the r-search is reported, not trusted blindly.

## 3. Where the positions converge
1. Everyone keeps the latent-fusion trunk: one path for every frame, any N, linear cost.
2. Everyone's selection signal is a *learned comparison* between post-read frame tokens and something that knows the reference. Nobody has measured that it exists:
   - A: linear probe;
   - B: Spearman;
   - D: AUC;
   - E: R².
3. Everyone concedes that synthesis is needed at N≤12. A and B accept the loss; D and E (and now I) keep the decoder as the floor.
4. Provenance must be per voxel. EF does not separate the families (p = 0.29).

## 4. Revised design and the decisive experiment
**One sentence:** *Latent fusion draws the target heart's low frequencies; every acquired frame, through the same head, may lend its own high-frequency detail where the model finds it matches; otherwise the voxel is marked "inferred".*

**Decisive experiment: zero training, one forward pass per bundle.** It unifies the A/B/D/E probes.
- **Inputs.** Run the frozen seq-224 trunk on the 40 af60/hrv60 bundles at N=60 and N=8. Dump each frame's post-read token map and the plane's read-latent.
- **Step 1, ranking.**
  - Per token, compute the training-free score cos(frame token, latent token at the same xy).
  - Measure the per-plane AUC for "right phase ±1 bin AND |dz| < 2 mm" (sim labels, used for scoring only).
- **Step 2, use in reconstruction.**
  - Upsample that score to per-pixel π (softmax over frames, plus "none" = the median score).
  - Insert it into E's `guide_merge.py` hf formula, with G = the saved trunk output.
  - Compare with G alone (29.12 / 26.43).

**Reading the result:**
- **AUC < 0.65 and no gain:** the trunk does not encode "this frame is right here". Every real-pixel design (A, B, D, N2) then needs a trained selection head with no evidence it can learn one. The default stays decode + flagged uncertainty.
- **AUC ≥ 0.75 and > +0.5 dB on ≥ 30/40 subjects:** run the head-only N2 job (E's spec).
- **Anything between:** the head-only job decides.
