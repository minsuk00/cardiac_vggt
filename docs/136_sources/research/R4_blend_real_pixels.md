# R4 — Blending real pixels with learned weights: rejection, holes, sharpness, provenance

Papers read in full text (pypdf extraction) unless marked *(abstract/knowledge only)*.

## 1. What the literature does

**Forward vs backward warping.** Softmax splatting ([Niklaus & Liu, CVPR'20](https://arxiv.org/abs/2003.05534)) forward-warps because a target-centric flow was hard to get. Its output is `Σ exp(Z)·I / Σ exp(Z)`. That is shift-invariant in Z. Scaling Z by α moves the result between averaging (small α) and z-buffering (large α), and α is learned. The paper's Fig. 2 notes that splatting makes holes and many-to-one collisions. **Key detail:** Z is the brightness-constancy residual `α·‖I0 − backwarp(I1)‖` refined by a small U-Net. The authors "were unable to make Z = υ(I0) converge" from the image alone. This matches docs/134: the writer could use good candidates but could not find them. Token warping ([Lee et al., arXiv 2604.02870, CVPR'26](https://arxiv.org/abs/2604.02870)) compares the two directions directly. Forward warping "yields irregular, sparse token distributions with large holes". Backward warping (a dense target grid fetching from the source) "consistently outperforms forward warping". Their fetch variants are *nearest* (reuse precomputed tokens) and *adaptive* (re-patchify at the mapped centre).

**Learned blending in image-based rendering (IBR).**
- [IBRNet](https://arxiv.org/abs/2102.13090) gives each view's feature the cross-view **mean and variance** as a consistency cue. It blends source colours with a soft-argmax `c = Σ C_i e^{w_i}/Σ e^{w_j}`. Ablation (Table 2): blending gives 25.13 dB / LPIPS 0.205, and direct colour regression gives 24.73 / 0.220. The authors attribute the more natural look to blending real colours.
- [GPNR](https://arxiv.org/abs/2207.10662) blends **input pixel values** using its attention weights instead of projecting features. It reports better generalisation and "sharper details and less blurring at boundaries" than IBRNet.
- [NeuRay](https://arxiv.org/abs/2107.13421) predicts per-view **visibility**, which separates occlusion-caused inconsistency from a wrong hypothesis.
- [FVS](https://arxiv.org/abs/2008.05511) picks top-K views (rejecting pixels whose depth disagrees by >1%), then GRU confidences feed a soft-argmax. The blended colours are decoded, not raw. [SVS](https://arxiv.org/abs/2011.07233) aggregates features on a surface.

**Burst merging (the most relevant family).**
- [Handheld Multi-Frame SR (Wronski et al., SIGGRAPH'19)](https://arxiv.org/abs/1905.03277) is a **gather** merge. The output is `C = ΣΣ c·w·R̂ / ΣΣ w·R̂`, where w is a local anisotropic Gaussian kernel and R̂ is a per-frame **robustness mask**. R̂ is computed as follows:
  - `R = s·exp(−d²/σ²) − t`, clamped. d is the 3×3 local-mean difference between the aligned frame and the **base frame**. σ is the local spatial standard deviation, clamped from below by a noise model, and d is Wiener-shrunk (Eq. 6).
  - d below σ means the frame is consistent, so it is merged and denoises. d near a fraction of σ means aliasing that carries real detail, so it is merged. d above that means misalignment, so the frame is rejected.
  - Where the local flow spread `M` (max−min over 3×3) exceeds a threshold, s is raised (a motion prior).
  - Finally R̂ is a **5×5 min-filter** (erosion) of R.
  - The base frame always has R̂ = 1. **Fallback (§7.4):** where all else is rejected, only the base frame contributes (single-frame quality plus spatial denoising).
  - The accumulated mask (Fig. 9) is a per-pixel merged-frame count, i.e. a provenance map.
  - Edge-aligned anisotropic kernels remove misalignment zipper artifacts (Fig. 7); kernel width trades blur against noise.
- [KPN burst denoising (Mildenhall et al., CVPR'18)](https://arxiv.org/abs/1712.02327) predicts a per-pixel kernel per frame. Two findings matter here:
  1. Training collapses to "only the reference frame filter nonzero". An **annealed per-frame loss** `+βα^t Σ ℓ(f_i(X_i), Y*)` forces each frame to be aligned on its own first. After that, "well aligned frames contribute strongly and poorly aligned frames are ignored".
  2. Training data must **simulate complete alignment failure**: n ∼ Poisson(1.5) frames shifted ±16 px.

  KPN beats direct synthesis at every gain: 36.47 vs 35.93 dB at gain 1, and 31.19 vs 30.70 at gain 4. The kernels make it possible to "visually inspect how each burst image is being used".
- [Deep Burst SR (Bhat et al., CVPR'21)](https://arxiv.org/abs/2101.10997) uses per-element softmax fusion weights from `W(base features, residual r_i = e_i − e_base, sub-pixel flow)`. Table 4 inputs to W: features only 37.46 dB → residual only 38.14 → residual + base 38.41 → + flow 38.61. Table 3: the learned weights beat MaxPool (36.24) and AvgPool (35.45) by 2.4–3.2 dB. Base-frame content lets W use uniform weights in flat regions (denoising) and edge-aware weights at edges (no oversmoothing).
- [BIPNet](https://arxiv.org/abs/2110.03680) uses pseudo-burst feature fusion and decodes rather than blending raw pixels.

**HDR and exposure fusion.**
- [AHDRNet](https://arxiv.org/abs/1904.10293) computes sigmoid attention from concat(Z_i, Z_ref) to "suppress … misalignments", then *hallucinates* the missing detail, so it also falls back to generation.
- [Kalantari'17](https://cseweb.ucsd.edu/~viscomp/projects/SIG17HDR/) aligns with flow, then uses a weight-estimating CNN *(knowledge only)*.
- [Mertens exposure fusion](https://web.stanford.edu/class/cs231m/project-1/exposure-fusion.pdf) blends per-pixel quality weights through a **Laplacian pyramid**, so weight seams do not show *(knowledge only)*.

**Sparse weights.** [Sparsemax](https://arxiv.org/abs/1602.02068) and [α-entmax](https://arxiv.org/abs/1905.05702) produce exact zeros with an adaptive support size. Entmax-1.5 sits between softmax and sparsemax and can be differentiated through. Top-k plus softmax gives exact zeros with a fixed k.

## 2. Common pattern: how unlabelled ghost rejection works

No method labels bad frames. Each scores a candidate by its **residual against a trusted reference**, normalised by local signal statistics: d/σ against the base frame (Wronski), a feature residual or concat with the base (DBSR, AHDRNet), backward-warp photometric error (softmax splatting), or deviation from the cross-view mean and variance (IBRNet). The only supervision is the reconstruction loss, and learning works when the residual cue is an **input**. A score predicted from the candidate alone does not converge (softmax splatting) or ranks poorly (our writer: −0.39 dB on its own top-16 vs +2.01 dB on the selector's). Holes are filled by the reference frame (Wronski), by synthesis (AHDRNet, BIPNet, FVS, GridNet) or by wider kernels. Sharpness comes from merging **few, well-aligned** samples with narrow or anisotropic kernels. Averaging blurs: our oracle sharpness is 0.60 for all 60 frames averaged, 0.88 for top-4 softmax and 0.96 for the best single frame (docs/134 §4).

## 3. Takeaways for "gate, then backward-gather real pixels"

**A. Borrow the Wronski robustness mask, with a guide in place of the base frame.** We have a real base frame only at slot 0. Elsewhere, use a **guide volume** G and compute per candidate i and voxel v:
`d_i = LP(x_i) − LP(G)` and `σ = max(local std of LP(x_i), σ_noise)`,
`R_i = clamp(s·exp(−d_i²/σ²) − t, 0, 1)`, then a min-filter over 5×5 in-plane.
- G is either the latent-fusion decode or the per-plane robust median of the gate's top-k frames, as in HDR+.
- Compare only **low frequencies** (LP = a Gaussian at the decode's effective resolution). The decode is blurry (sharpness 0.75), so its high frequencies cannot judge a real frame. The d/σ normalisation keeps genuine edge detail from being read as a misfit.
- Use the Wronski motion prior too: a large local spread of our residual warp means raise s.
- Also feed `r_i = x_i − G` (and the token residual) to the learned gate as an input. This is the DBSR finding: +0.68 dB from the residual alone. It directly addresses "the writer cannot find candidates".

**B. Weighting form.**
`w_i(v) = g_i(target) · R_i(v) · PSF(z_v − z_i − δ_i) · k_aniso(v)`, normalised over i.
- g_i is the sparse per-frame gate (entmax-1.5, or top-k with a learned-temperature softmax).
- δ_i is the rigid breathing offset.
- Keep the softmax-splat temperature α learnable but initialise it high (z-buffer-like). That keeps the output sharp. Let DBSR-style content-aware weights spread out only in flat regions, where averaging denoises without blurring.
- Gather backward on the native 256 grid (token-warping result; no forward holes). The inverse map is trivial because motion is rigid plus small.

**C. Decode fallback as a prior term, flagged.**
`V(v) = [Σ_i w_i x_i + λ·V_dec(v)] / [Σ_i w_i + λ]`, with a small λ.
- Where real mass `W = Σ_i w_i` is high, real pixels dominate; where every candidate is rejected, the decode takes over smoothly. This is Wronski's base-frame fallback with the decode as the base, and it generalises the writer's +1e-4 floor.
- Report the real-pixel fraction `ρ(v) = W/(W+λ)` and flag voxels with ρ < 0.5. Blend through a Laplacian pyramid (Mertens) to hide seams.
- Never inject decode high frequencies where ρ is high.

**D. Training recipe.**
1. **KPN annealing:** add a decaying per-candidate loss so the gate does not collapse onto the anchor.
2. **Failure injection:** deliberately include wrong-phase and deep-breath frames among the candidates. The sim already has them; oversample them.
3. Supervise only through reconstruction. Keep R analytic (no learned parameters beyond s, t), so rejection is explainable.

**E. Provenance outputs (free from the merge):** per-voxel argmax frame id, time and weight; effective frame count `1/Σŵ²`; the accumulated R count (Wronski Fig. 9); the d/σ residual map, which doubles as a data-consistency check; and ρ. KPN and Wronski show such maps as interpretability evidence. None of the IBR papers frame per-pixel provenance as a trust product, so this would be novel framing for medical imaging.

**F. Expected sharpness and PSNR.**
- In the literature, blending beats regressing by a modest PSNR margin (+0.4 dB in IBRNet, +0.5 dB in KPN). The gain is larger in perceptual and boundary quality (GPNR; IBRNet LPIPS).
- Our own sharpness bounds: best single correct real frame 0.96, top-4 softmax 0.88, writer 0.85–0.87, decode about 0.75.
- Expect a well-gated, high-temperature, min-filtered gather to land at 0.85–0.95. Expect it to beat the writer where it skips the learned Δ (no-model splat on correct frames 37–39 dB vs 32.1 through the model), and to equal the decode where ρ is low.
- **Caveats:**
  1. The sim flatters picking: a right-phase rest frame IS the GT slice, so MIITT paired data is the arbiter.
  2. R is only as good as the guide (NeuRay's ambiguity). A decode biased toward the cohort mean (our flat-EF history) would reject correct extreme-phase frames. **Test R against an oracle gate at ES.**
