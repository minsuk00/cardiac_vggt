# Round 2 — Debater E (red team): rebuttal

## 0. Correction to my round 1
- In round 1 I quoted the writer on oracle anchors at 31.45 / 32.30. Those are eval v1 numbers at step 2000.
- The verdict model under eval v2 scores **33.22** (docs/134 l.183; B is right).
- So with perfect anchors, the trained writer sits 4.2 dB below the no-model oracle top-4 splat (37.38). My round-1 figure of 5.5 dB was wrong. The "writing loss" claim shrinks but survives.

## 1. Strongest objection to each position
**A (compress → trainable trunk on M anchors → Δ-splat).**
- On correct frames, the trunk+Δ path is *measured* to destroy information:
  - breathing-free right-phase frames: 39.2 (native, no model) → 36.1 (518 point splat) → 32.1 (frozen CardioStitch) (docs/134 §1).
  - A pushes the best frames through exactly that path.
- A's falsifier runs the latent-fusion trunk on subsets. It tests *compression*, not A's *output* path, so it cannot falsify A's design.
- FPS-in-DINO assumes the embedding separates phase from breathing. The selector needed four fixes before it beat chance (docs/130). A's anchor picker is therefore an untested hypothesis.

**B (GateSplat: frozen anchors + gate + entmax splat).**
- Anchors still go through frozen CardioStitch Δ. That is the same objection as for A.
- The gate cross-attends to target-specific anchors, so the gate must be recomputed for each of the 12 phases.
- B's own oracle-anchor writer (33.22) is still 4 dB under the no-model oracle splat. The anchor path is the residual loss.

**C (latent fusion, decode-to-blend).**
- C's synthesis win is +3.1 dB over the best in-window frame at N ≤ 12 under the seq protocol. That windows are shorter than one breath explains it.
- The brief's real-time protocol is 60–190 frames per plane. At N = 60, C's own measurements put the writer +1.3 dB ahead, 80% of it high-frequency.
- C's decode-to-blend head converges to the writer's output form. The open question is whether the latent trunk *scores frames* as well as the selector + writer score (C's experiment 2). Until that is shown, "no selector" is a cost argument, not a quality argument.

**D (physics gather + residual EM).**
- In the simulation, a breathed frame's content is a linear blend of gated planes. It adds no information, and true-position placement alone scores 25.84, below the model's 26.53 (docs/134 §1).
- D concedes the sim under-rewards placement. Its one sim lever is therefore residual weighting against V⁰. D names the confirmation-bias risk itself: V⁰ carries the appearance wall.
- On real data, rigid per-slice breathing leaves 3–4 mm of non-rigid residual (docs/131), which weakens the forward model D relies on.

## 2. What I concede, and how the design changes
1. **C: the short-window regime belongs to synthesis.** GateSplat is scoped to N ≥ about one breath. Below that, fall back to a bounded-ρ decoder, flagged in the provenance map.
2. **B: entmax over softmax.** Exact zeros on wrong-phase frames give clean provenance and plausibly fix the writer's EF slope of 0.85 from cycle-smoothing leakage. B's sharpening sweep tests this directly.
3. **D: backward gather (GaLA top-K query) instead of forward splat** wherever offsets are non-zero, so there are no holes. Also adopt D's GT-free forward residual and C's interleaved-subset σ as label-free checks on real data (MIITT, OCMR).
4. **Lead from the user: token warping (arXiv 2604.02870).** I have not read it; I am going by the coordinator's summary. It supports the principle that converged here anyway: **features for estimation (gating and offsets), pixels for output.**

**Revised GateSplat.**
- A target-independent per-frame gater runs once per scan: phase embedding, rest logit, rigid offset.
- Weights are an entmax over each plane's frames against the reference embedding.
- Output is a native-256 backward gather of real pixels.
- No trunk on the output path. If anchors are used at all, they only *inform* the gater.
- Bounded-ρ decoder only in grade-C regions and at short N.

## 3. Where the five positions converge
1. **The default output is real pixels.** C now concedes this via decode-to-blend; A, B and D already held it.
2. **Gating is the lever.**
   - Gating is phase plus rest selection, learned from image content.
   - Train with the reconstruction loss only, or train the gater separately. Aux losses co-trained with reconstruction hurt (docs/134 §6.3).
3. **Cache DINO once per scan;** per-target work must be cheap.
4. **EF does not separate the families.** C's paired test: 3.15 vs 3.97, p = 0.29. Decide on PSNR, sharpness, trust and cost, then confirm EF.
5. **The sim flatters selection.** MIITT paired RT/gated is the real arbiter.
6. **Acquisition order is the user's call.** All of us flag it.

## 4. Recommendation and the decisive experiment
**Recommendation.** Build revised GateSplat, conditional on the experiment below.

The open question across the leading designs (A, B, C/E) is one thing: **once the scores are fixed, does any learned network on the output path add or remove quality?** One experiment, no training, 40 af60/hrv60 bundles, existing scores, existing `oracle_probe.py` splat with z-clamp:

| | no-model native-256 splat (identity + writer rigid offset) | writer full output (frozen anchors + Δ) |
|---|---|---|
| **learned scores** (selector top-16 → writer score) | **X** (new) | 30.47 (known) |
| **oracle scores** (true phase + \|dz\|) | 37.38 (known, top-4) | 33.22 (known) |

Add two more cells and two reference rows:
- **Weight forms:** X with entmax and with top-k ∈ {1, 2, 4} (this is B's question too).
- **Short window:** X on 12-frame seq windows, compared against latent fusion's 26.36 (C's regime).
- **Reference rows:** latent fusion at 29.07 / 29.70, and nnU-Net EF on the best X arm.

**How to read X:**

| result | meaning | consequence |
|---|---|---|
| X ≥ 30.47 | the output-path network is net harmful even with learned scores | revised GateSplat wins; A's and B's trunk path should be dropped |
| 29.0 ≤ X < 30.47 | the trunk's Δ is compensating for scoring errors | B's anchored version is justified |
| X < 29.0 | learned gating cannot stand alone | C's integrated decoder keeps the lead |

The N = 12 cell separately decides whether short windows require synthesis.

**Cost:** about 1 GPU-hour for the scores, plus one segmentation pass.
