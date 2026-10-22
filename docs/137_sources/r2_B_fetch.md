# B, round 2: rebuttal

## 1. Strongest objection to each position

**A (every frame forward-splats with e^c).**
- Forward placement of *good* frames is measured harmful. CardioStitch moves right-phase rest frames and loses about 5 dB (36.17 placed directly vs 31.15 through the model; E §1, docs/134). The 518 splat route costs another 3.1 dB (A's own citation).
- A shared Δ head must learn "identity when right", and forward splatting has no notion of a target pixel asking for content.
- Backward fetch with a bounded offset starts at identity (zero-init) and never opens holes.
- That said, A and I share the same head and the same conf→logit, and A's ceiling table is consistent with mine: 12 consecutive frames give 24.88 for A vs 27.12 own-plane patch oracle for me. So the forward-vs-backward difference is second order. I concede A and B are nearly the same design.

**C (decode + trust maps).**
- E measured that the decode sits on the σ ≈ 2 px line: 29.12 vs LP(GT) 28.73. The decoder's gtae ceiling is 34.6, while my own-plane fetch ceiling at N=60 is 42.8.
- Trust maps without paired real data are uncalibrated, and C's own r=0 residual check is weak (0.25 normalised).
- C's dc_probe (the writer imports breathed content) is the best argument against my side. I answer it below.

**D (unnormalised precision + decoded prior).**
- D computed the swamping arithmetic itself: a log-precision gap of at least 5.2 nats is needed at N=190.
- A Gaussian posterior mean of a bimodal ED/ES pixel set lands between the modes and ghosts at the walls, which is where EF lives (E §1).
- Heteroscedastic NLL plus λ plus π₀ adds three learned quantities to get "the prior is one more candidate". A softmax with the prior as one more candidate gives the same thing with one quantity.

**E (N2: LP(G) + gated real HF).**
- The LP/HP cutoff σ is a hand-set choice, the kind the user objected to.
- At moving walls, LP(G) is a blurred wall. Adding real HF taken from a frame whose edge sits 1–2 px elsewhere creates a double edge (hypothesis).
- Full-band candidates avoid both problems: if a real pixel is right, take all of it; if none is, take G.

## 2. What I concede and how my design changes
1. **Arm B's measured loss is real** (25.41 vs 26.80 at N=12). My diagnosis is a hypothesis, not a result: shallow conv keys, zero offset, then a decoder. My design is still unproven.
2. **Short windows are capped.** My own oracle gives about 27 dB own-plane at N=12 (about 29 with genuine neighbour gain), while C has +3.1 dB over the best in-window frame. Pure fetch loses there.
3. **Selection must be learned in feature space** (E §0: a hand-set intensity comparison loses on 37–40/40).
4. **Real pixels can import breathing** (C §2.3). My response is the through-plane PSF: a pixel's own Δz reassigns it to the plane it actually imaged rather than the one it was acquired at. This is untested.

**Change:** add the latent-fusion decode G as **one more candidate in the same softmax**. When no real pixel scores well, the weight goes to G, so the design cannot fall below latent fusion. The weight on G is the per-voxel "generated share" map. This takes D's prior idea and E's "none" slot, but full-band and with no extra loss.

## 3. Where the positions converge
A, B, D and E-N1/N2 all reduce to one structure: post-READ per-frame trunk tokens → per-pixel logit (+ small offset) → convex combination of real pixels, optionally with a decoded fallback. C is the same trunk minus the pixel step.

The remaining disagreements are second order:
- forward vs backward placement
- softmax vs unnormalised weights
- full-band vs HF-only real pixels

**The decisive unknown is shared by all of us:** do the post-READ frame tokens encode "this frame is right here"? The writer's frame-alone scores could not rank frames (−0.39 dB). A's linear probe, D's F0, E's probe and my Spearman test are the same experiment.

## 4. Revised design and the decisive experiment
**One sentence:** each output pixel is a softmax over the real pixels of its plane's and neighbouring planes' frames, each fetched at a small offset, plus the decoded latent value as one flagged candidate. The weights come from per-frame tokens that have read the reference through the shared latent.

**Decisive experiment (zero training, then head-only).**
- **Step 0 (forward pass only):**
  - Frozen seq-224 trunk, 30 val episodes, N=60.
  - At each 37² token cell, score = cosine(post-READ frame token, the plane latent read at that cell).
  - Report the per-plane AUC for "right" (phase within ±1 bin AND |dz| < 2 mm) against the oracle score.
  - Then feed the scores (with τ fitted on val) into the existing CPU harnesses: A's `probe_softall.py` and my `fetch_ceiling.py`. This turns AUC into dB.
  - **Kill rule:** AUC < 0.7, or the resulting real-pixel output below 29.1 dB. Either means every real-pixel design must learn ranking from scratch (the writer's failure), and C wins by default.
- **Step 1 (if Step 0 passes; head-only):**
  - Train only q/k + offset + the G-logit on the frozen trunk and frozen decoder, 2k steps, L1.
  - **Adopt if** N=60 ≥ 30.0 and N=8 ≥ the trunk decode (26.4).
