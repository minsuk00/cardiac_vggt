# r2 — E (red team), rebuttal

## 1. Strongest objection to each position

**A, "every frame votes".**
- **No floor at short N.** A's own probe gives 24.88 dB at 12 consecutive frames, and that is with ORACLE weights and true placement. Latent fusion scores 26.3–26.6 at N=8 on test. A refuses a fallback, so at the short end it loses by construction.
- **The long-N win assumes what the debate is about.** A's 35–37 dB values are oracle score + true breathing. My §0 shows that a hand-set comparison against the real 29 dB guide loses on 37–40 of 40 subjects. So "c will peak" is still pure hypothesis.
- **Real pixels can carry the wrong anatomy.** C's dc_probe found the writer explains breathed frames better than the GT does (0.87×), and its error grows as it does so (ρ = −0.52). A blend of all frames moved by Δ can import breathed content.

**B, "latent fetches real pixels".**
- **The headline ceiling is partly collage.** B's own control: offset search gains +2.7 dB even against anatomy 30 mm away.
- **The ceiling is weak evidence.** It is n = 6, with a patch oracle that picks by GT error. At N=12 it is ≈ 27–29, i.e. at the base level (27.0), so there is no expected gain where windows are short.
- **No fallback**, like A.

**C, "decode, make it honest".**
- **(a) is not a demonstrated sharpness fix.** The 42 dB `diag_skip` gtae comes from a path that "copies the answer in gtae" (docs/135 §4). It is an identity leak, not evidence of sharpness.
- **The trust checks are weak, by C's own numbers.** The naive data-consistency residual has Spearman 0.25 after normalisation. The r-search version is untested.
- **§0 quantifies the cost of decode-only.** Latent fusion ≈ GT blurred at σ = 2 px (29.12 vs 28.73). With good selection, real-frame high frequencies are worth up to +5.1 dB at N=60 and +2.0 at N=8. C gives that up.

**D, "precision-weighted canonical".**
- **The design works only if the prior precision π₀ and the frame precisions λ are calibrated against each other.**
  - If π₀ is too high, it silently becomes C.
  - If λ swamps (D's own 1/189 arithmetic), it blurs toward the phase average (24.1 dB, my §0 mean).
  - The heteroscedastic NLL can lower its loss by inflating σ in hard voxels. Seitzer et al. (ICLR 2022, β-NLL) report this NLL pathology. I am citing from memory and have not re-read it.
- **Full-band blending lets real pixels set the low frequencies, which is exactly where C showed breathing gets imported.**

## 2. What I concede and how my design changes
- **I drop N1 (hard pointer).** A's probe (soft weights over all 60 at τ = 0.25 ≥ top-4) and B's ceiling show that sharp soft weights suffice. Hardness only costs denoising (−1.2 dB, docs/134).
- **I adopt D's formula over my softmax-plus-"none" logit.** The prior is one more observation with its own precision. This is cleaner, has no K, and ρ = real share is the provenance map.
- **I adopt Δ placement.** A's probe shows breathing placement is worth 1.6 dB even with oracle weights. My §0 used identity placement only, so it understated real pixels.
- **I keep one difference from D, and label it a hypothesis: real pixels contribute only above the decoder's band (HP, σ ≈ 2 px).** LF comes from μ₀.
  - Why: C's dc result, plus my §0 GT-guide numbers (hf 33.85 vs full ≈ 33.6 at N=60, where "full" leaks GT).
  - It should limit breathing import to edges.
  - Not measured with a learned λ. If the head-only run shows full-band ≥ HF-only, drop the split; it is one line.

## 3. Where the positions converge
- **Shared by all five:** the latent-fusion trunk stays unchanged, and one shared head runs on every post-read frame token map.
- **A, B, D and E add** a per-pixel (Δ, weight) head that splats or fetches native 256² pixels. D, E and (implicitly) C keep the decoder as the prior.
- **Nobody needs gating, K or anchors.**
- **Everyone's design rests on one untested claim:** *post-read frame tokens know whether a frame matches the reference here.* A, B and D each proposed a probe for it, and §0 proves it cannot be skipped.

## 4. Revised design and decisive experiment
**One sentence:** *"Every frame, through one shared head, says where its pixels belong and how much to trust them. The volume is the latent-fusion decode plus a trust-weighted sum of real pixel detail, with a per-voxel map of how much of it is real."*

**Decisive cheap experiment (forward only, no training; one eval-length GPU pass, then CPU).**
1. On the frozen seq-224 and rand-224 trunks, dump post-read frame tokens (pooled, plus 16² maps) for the 40 af60/hrv60 bundles.
2. Score each frame two ways:
   - (i) training-free: cosine to the plane's read-latent (D's F0);
   - (ii) a linear probe fitted on val to the oracle score (A).
3. Report AUC for "right phase ±1 bin AND |dz| < 2 mm", and Spearman vs the writer's 0.72.
4. Feed the scores as weights into A's existing `probe_softall.py` splat, with μ₀ (saved trunk NIfTIs) as the prior.

**Decision rule:**
- AUC ≥ 0.75 and splat ≥ 30.47 → head-only training of the A/D/E head.
- AUC ≈ 0.5 → every real-pixel design is dead on this trunk, and C wins by default.

One run discriminates all five positions.
