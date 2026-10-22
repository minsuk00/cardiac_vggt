# Position A, round 1: "Every frame votes with its own pixels"

## One sentence
The latent-fusion trunk reads all N·D frames, and then ONE shared DPT head turns every frame's token map into a per-pixel displacement Δ and a log-confidence c. Every acquired pixel is splatted to `scanner + Δ` with weight e^c and the result is coverage-normalised. Nothing is selected. Each frame earns its weight.

## What is output, for which frames
- **For every frame (the reference included):** Δ (3 channels) and c (1 channel). These are CardioStitch's existing 4 DPT channels; the 4th is "conf", unused today.
- **The volume:**
  - V(x) = Σ_i e^{c_i} I_i k(x − p_i) / Σ_i e^{c_i} k(x − p_i)
  - This is `splat_to_volume(..., weight=e^c)` with a per-plane max shift (docs/134 §6.6a underflow gotcha).
  - It runs on the **native 256² pixels**, with Δ resized from 518 (`resize_field`).
  - Measured: splatting via 518 costs 3.1 dB on perfect frames (36.1 vs 39.2, docs/134 §1).
- **Nothing is decoded.** Every voxel is a convex combination of acquired intensities.

## How a wrong-phase or deep-breath frame stops corrupting the target
Two mechanisms, both learned only from the reconstruction loss:
1. **Its weight drops.**
   - With w = e^c, the gradient is ∂L/∂c_i = w_i (I_i − V)·∂L/∂V / Σw.
   - So a frame's confidence rises only where its pixel pulls V toward the GT. This is the same signal that trains softmax splatting's importance metric (Niklaus & Liu, CVPR 2020).
2. **It is moved to where it belongs.** A breathed frame shows the 55 mm cross-section, so its through-plane Δ sends it to 55 mm, not 50 mm. Its pixels then contribute there, not at the target plane.

**Can c FIND good frames when the writer could not?** I argue yes, for two reasons, but this is the central hypothesis.
- **(a) The writer's failure was partly a training artefact.** It was trained on candidates already curated by true phase (anchor + 8 nearest-phase + 7 random). It never had to rank a full 60-frame pool. Ranking its own top-16 then lost −0.39 dB (docs/134 §6.5).
- **(b) The writer's score had only frozen DINO tokens and a 4-layer dim-192 network.** The selector shows that raw DINO tokens "mostly encode static anatomy" and needed four fixes before learning phase (docs/130).
  - In this design, by contrast, each frame's token map has passed 24 trained blocks. These include latent READs from a 3D latent that already holds the target-phase reference.
  - The trunk encodes the target phase well: on af60/hrv60 its EF slope is 0.95–1.03 (docs/135 §10).
  - So c is a **comparison of a frame to the target estimate**, not a frame-alone score. Debate 1 found that this is the regime where learned per-frame scores work (burst SR, softmax splatting).
- **Risk to (b):** the read gates are small (|g| ≤ 0.05), and the read path carries only 1.3–1.8 dB (docs/135 §13.5). Frame tokens may carry less target information than I am claiming.

## N-agnostic, permutation invariant, no K
- The splat is a sum, so it is order-free.
- Coverage normalisation makes it N-free.
- The trunk is already both (docs/135).
- More frames means more candidate votes, and a good frame is never displaced by count, because its share is e^{c}/Σe^{c}.

**Is "no K" affordable? New CPU measurement**, no-model splat:
- **Setup:**
  - Weights e^{s/τ} over ALL 60 frames of every plane, where s is the oracle score from `oracle_probe.py` (phase + |dz|).
  - True breathing placement unless noted.
  - 10 af60/hrv60 bundles (ACDC, CMRx23, CMRx24), 4 targets each.
  - Script: `scratchpad/debate2/probe_softall.py`, log `probe_softall.log`.
  - The splat was checked bit-equal to `splat_true` against stored per-target values.
  - This is a partial subset (no M&Ms or CMRx25, which are the harder cohorts), so the numbers lean high.

| weights (no top-K unless noted) | heart PSNR |
|---|---|
| oracle top-4, softmax (the old K=4 reference) | 36.21 |
| **all 60, τ=1** | 35.74 |
| **all 60, τ=0.25 (sharper)** | **36.86** |
| all 60, τ=4 (soft) | 33.27 |
| all 60, τ=1, score + N(0,2²) noise | 33.79 |
| all 60, τ=1, score + N(0,4²) noise (≈ one phase bin of noise) | 32.21 |
| all 60, τ=1, **Δ = 0** (identity placement) | 34.10 |
| **12 consecutive frames, τ=1** | **24.88** |
| 12 consecutive, Δ = 0 | 22.15 |
| (all 60 equal weights, docs/134, 40 bundles) | 26.62 |

Readings (measured on this subset):
- **No K is needed.** Soft weights over every frame match or beat top-4 when the score is sharp (+0.65 dB).
- **Sharpness is the lever.** τ=4 costs 3.6 dB, and equal weights cost ~10 dB. The model must learn a *peaked* c. Its scale is learnable, so no temperature has to be hand-set.
- **Noise tolerance is large.** Even with σ = 4 score noise, the result is 32.2 dB, above the writer's 30.47. The writer number is on 40 bundles, so the comparison is not like-for-like.
- **Δ matters but is not dominant.** Breathing placement is worth 1.6 dB even with oracle weights.

## Blur and ghosting
- The table shows the blur risk exactly. Blur is a **confidence-sharpness** problem, not a "many Δ" problem.
- The user's earlier objection ("many DVFs will blur") applies when weights are flat (26.6 dB). It does not apply to peaked weights (36.9 dB).
- Ghosting needs two confident frames that disagree. I would ship two diagnostics:
  - the weighted variance Σŵ(I − V)²;
  - the effective contributor count 1/Σŵ².

## Generated vs real; provenance
- **Nothing is generated.** Each voxel is a weighted average of acquired pixels that were *moved* by an explicit Δ.
- **Provenance per voxel:** the top contributors (frame id, source pixel, ŵ) and the effective count. Per frame: its Δ field and its confidence map.
- **Is a weighted average still "real pixels"?** It is less pure than a pick. When ŵ is peaked, which is the regime the table shows is needed, it is close to a pick, and n_eff makes that visible.
- **Honest limit:** CardioStitch's one-frame Δ already *synthesises appearance by moving pixels* (21 → 25 dB). A moved pixel is real but can be an implausible arrangement, so the Δ field must be shown.

## Where no frame has the right content (N ≤ 12)
- This is the position's real weakness, and it is measured.
- With **oracle** weights and true placement, a 12-frame consecutive window reaches only **24.88 dB**. That is below:
  - latent fusion at N=8 on test (26.3/26.6);
  - one-frame CardioStitch (25.1).
- A short window often has no rest frame and no right-phase frame. Real pixels cannot fix that, and a learned c cannot either.
- The learned Δ can partly compensate, as one-frame CardioStitch shows, but I expect ~1–2 dB below latent fusion at N ≤ 12 (hypothesis).
- **My answer:** report coverage and n_eff, and flag such voxels. I do not answer this by adding a decoder.
- At the protocol's real N (60–190), the right content exists (36.9 dB oracle).

## Cost
- **Trunk:** unchanged, 32.5 s per volume at 518, N=60, linear.
- **DPT:** measured at 137 ms for S≈10 frames (docs/47), so ~14 ms per frame. For N·D ≈ 900 frames that is ≈ 12 s, giving **≈1.4× the trunk, still linear in N**.
- **Splat:** 59M points, negligible (<1% in docs/47).
- **Memory:** 4 DPT layers × 900 frames × 1369 × 2048 bf16 ≈ 20 GB. They must be chunked per plane or spilled to CPU.
- **Cheaper variant (hypothesis):** predict c and Δ on the 37² token grid and upsample.

## Reuse
- **Trunk:** the latent-fusion trunk checkpoint (`trunk_opt_rand_s10000` at 518). It already emits the exact DPT input: `cat(frame_out, tokens)` at layers 4/11/17/23 (`trunk.py:_segment`).
- **Head:** CardioStitch 518's DPT head as initialisation. Its conf channel becomes c. Initialise the conf bias so that c is constant, which gives an equal-weight start.
- **Splat:** `splat_to_volume(weight=)` unchanged. No new modules: trunk → shared head → splat.

## Cheapest falsifying experiment
1. **Linear probe, about 1 GPU-hour of token extraction plus CPU.**
   - Freeze the latent-fusion trunk. Dump the mean-pooled final token of every frame on 30 val episodes.
   - Fit a linear probe to the oracle score s (relative to the target), then plug the probe scores into the table above (τ fitted on val) on the 40 test bundles.
   - **Falsified if** the probe does not beat the writer's learned score (Spearman 0.72 vs |dz|), or its splat is < 30.47 dB. That would mean the trunk tokens cannot rank frames, and a shared head would have to learn ranking that the representation does not contain.
2. **If it passes:** a short head-only fine-tune (Δ, c) with the trunk frozen, against the writer.

## Biggest risk and expected numbers
- **Risk 1: c does not peak.** Without weight on rest frames, the gradient w_i(I_i − V) is weak for frames that start at low weight (rich-get-richer). τ=4-like softness alone costs 3.6 dB.
- **Risk 2: the sim flatters.** Breathing returns exactly to rest.
- **Expected (hypothesis):**
  - N=60: 30.5–32 dB, i.e. writer level or above, with one path and no selector.
  - N ≤ 12: ~1–2 dB below latent fusion.
  - EF: between the writer and the trunk. I give no strong claim, because EF follows selection purity (oracle pick slope 1.04).
