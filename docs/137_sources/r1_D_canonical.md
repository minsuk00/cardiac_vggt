# D — "One canonical heart; frames are observations of it" (round 1)

## One sentence
**Every frame, through one shared network, reports where each of its pixels sits in the target-phase heart and how much it should be trusted there. The volume is the precision-weighted mean of those real pixels, with a decoded prior counted as one more observation with its own precision.**

This is classical robust SVR (Kuklisova-Murgasova 2012: Gaussian likelihood × per-slice/voxel inlier probability, solved by EM) made feed-forward. The inlier probability is *predicted* by comparing the frame against the reference through the trunk. It is not re-estimated against the current volume, so the EM confirmation bias I conceded in debate 1 does not arise.

## Output, for every frame f and pixel p (identical path)
Latent-fusion trunk (docs/135; reference marked by camera token 0, otherwise ordinary) → per-frame token map → one shared 1×1 head outputs:
- **Δ_f(p)**: displacement to target-phase canonical space, i.e. CardioStitch's `world_points = scanner_coords + Δ`. Initialised at 0 and bounded (|Δz| ≤ a few mm, |Δxy| ≤ 2 px).
- **log λ_f(p)**: learned likelihood precision, meaning "this pixel images the target-phase heart at that location".

Fusion on the native 256 grid, with H_z = the GaLA through-plane PSF (Gaussian of the signed distance between the voxel and the displaced pixel):

  π_f(p→x) = H_z(x − p − Δ_f(p)) · λ_f(p)
  Π(x) = π₀(x) + Σ_f π_f(p→x)
  V(x) = [π₀(x)·μ₀(x) + Σ_f π_f·y_f(p)] / Π(x)

Here μ₀, π₀ come from the existing latent decoder head (a prior with its own precision map). This is exactly `splat_to_volume(..., weight=π)` plus one extra "frame", the prior.

**Loss: one heteroscedastic Gaussian NLL** of the GT target volume under N(V, 1/Π): ½Π(V−GT)² − ½log Π, plus the existing L1. That single loss trains Δ, λ, μ₀ and π₀ together. No auxiliary labels: docs/134 §6.3 measured that aux label losses hurt.

## The canonical-space choice: target phase directly, not a template + deformation
I reject the phase-agnostic template + per-target deformation. Measured: ED→ES through-plane motion is about 13 mm, oracle elastix transport buys at most +1.4 dB and collapses at ES (recov 0.09), and the writer's warp heads "barely move" (docs/134). Base descent and breathing are both *content* loss, not placement (docs/134 §1). So the canonical space is the target-phase volume, and Δ only carries what genuinely is placement: breathing z (the model's through-plane EPE is already 0.90 mm) and small in-plane residuals.

A 12-phase cine is 12 reference-conditioned passes: 12 × 8.8 s = ~106 s at 224, N=60, linear in N. Per-frame patch-embed and frame attention could be cached, but the trunk mixes the reference at every block, so most of the cost is per target.

## How wrong-phase / deep-breath frames stop corrupting the target, with no gating stage
- **Wrong phase.** λ_f is read from trunk tokens that have cross-attended the shared latent, and that latent contains the marked reference. So the score *can compare the frame to a guide*. That is the debate-1 condition for per-frame scores to learn (burst SR, softmax splatting). Under the NLL, a pixel's gradient on log λ is ∝ π_f·[(y_f − V)·(V − GT) term], so a frame that disagrees with GT loses precision. Selection is implicit; nothing estimates phase.
- **Why this is not the writer's failure repeated (hypothesis).** The writer could *use* good candidates but not *find* them: −0.39 dB own top-16 vs +2.01 dB selector top-16 (docs/134 §6.5). Its scores came from **frozen per-frame DINO tokens that never saw the reference** (docs/134 §5: only anchors entered the 24 blocks). My λ sees the reference through the trunk. This is the single claim my design rests on (see the falsifier).
- **Deep breath.** It is **not** down-weighted for being breathed. Δ_z moves it to where it actually imaged, and H_z hands it to the voxels it really observed. This is the physics difference from "drop it". GaLA's ablation is evidence that physics weighting matters: PSF-weighted 29.47 dB vs Uniform-K 28.10 vs Nearest-1 28.37 (dHCP, Table 3a). Off-level content that fits no target plane gets low λ by the same NLL route.

## Any N, permutation invariant, no K
Σ_f is a sum: order-free, defined for N = 1…190, no K, no softmax temperature.

**The sharpening relative to A ("every frame votes").** If A is a softmax-normalised vote, it is the same family. The difference that matters is that **π is unnormalised (product of Gaussians), so the total evidence Π(x) is an absolute quantity:**
1. Adding frames can only raise Π, so posterior σ = 1/√Π is non-increasing in N. "Improves with N" is built into the estimator, not hoped for.
2. A softmax always sums to 1, so it cannot say "no frame here is good". Π can, and Π → π₀ is the hole detector.
3. The decoder is not a separate fallback branch. It is *the same formula* with one more term.

**Known risk, by arithmetic: weak-voter swamping.** With one correct frame at λ=1 and 189 wrong ones at λ=ε, the wrong mass exceeds the right mass when ε > 1/189 ≈ 0.005. That is a ≥ 5.2-nat log-precision gap the head must learn. Softmax has the same problem, which is why the writer used top-16. Mitigation: train with N sampled log-uniformly over 1…190. The NLL penalises exactly that mis-calibrated mass, and trunk tokens see all frames through the latent, so λ can be context-dependent. Untested.

## No good frame (N ≤ 12, no rest frame)
Σπ_f → 0 and V → μ₀, the decoded prior. This is the regime where latent fusion beats the best in-window real frame by ~3.1 dB (debate 1), and the formula hands over to it continuously, with no switch or threshold.

## Generated vs real: provenance is a by-product
Per voxel:
- **real share** ρ(x) = Σπ_f / Π ∈ [0,1], where 1 = pure acquired pixels and 0 = pure prior
- **σ(x)** = 1/√Π
- the **top-contributing frame ids** and their weights

Render ρ as an overlay. A reviewer sees exactly which voxels are copies of acquired pixels and which are inferred. "Never generate silently" holds by construction. Calibration (does σ predict |error|?) is checkable on val.

## Reuse
- Latent-fusion trunk + Latent64 decoder (as μ₀ and the π₀ head)
- `splat_to_volume` with `weight` (already supports it)
- native-256 splat and the z-clamp fix from docs/134 §6.6b
- the GaLA PSF form

New code: one 1×1 head (Δ, log λ, log π₀) and the NLL. The aux-free, reconstruction-only recipe is already validated in docs/134.

## Cheapest falsifying experiments
**F0: zero training, forward pass only on the 224 rand-trained trunk.** Use the training-free precision λ_f(p) = exp(cos(frame-token after READ, latent token at same plane/xy)). On val, compute AUC for "right phase (±1 bin) AND |dz| < 2 mm" frames against the rest, per plane.
- AUC ≈ 0.5: the trunk carries no frame-level match information, my central hypothesis is in trouble, and λ must learn it from scratch (the writer's failure mode).
- AUC ≥ 0.75: go.

**F1: zero training, CPU, fusion rule only.** Use oracle precision λ = exp(−Δφ²/σφ² − dz²/σz²) (oracle, so a ceiling, not a method) on bundles with N = 4…190, comparing unnormalised Σπ vs softmax vs top-1. This tests the swamping arithmetic and N-monotonicity of the *rule*.

**F2 (needs a go): frozen trunk, train only the 1×1 head with NLL.** Decision rule:
- PSNR ≥ the trunk's own decode at N=60 and ρ-weighted error calibration Spearman ≥ 0.3: adopt.
- PSNR < 29.1 dB: drop.

## Biggest risk and expected number
**Risk:** λ cannot *find* right-phase frames among 60–190 (the writer's −0.39 dB), and swamping blurs toward the phase-average. If so, the output degrades gracefully to μ₀ ≈ latent fusion (29.1–29.7), not below. The prior is in the sum, so that floor is structural, not hoped for.

**Expected (hypothesis):** somewhere between latent fusion and the oracle pick, 29.7 to 31.5 dB on af60/hrv60. I expect it to beat the writer's 30.47 if F0 passes, because real-pixel blends of correct frames reach 37.38 dB (no-model top-4, docs/134). I expect EF to track latent fusion (2.8–3.5 pp), since where frames are ambiguous (ES) the prior dominates. Unverified.
