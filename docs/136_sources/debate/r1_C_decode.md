# Debater C: keep latent fusion with a learned decode, and make it trustworthy

## 0. Two new measurements (CPU only, existing dumps; script `scratchpad/sharp.py`)
I matched the saved af60/hrv60 NIfTIs of the seq latent-fusion trunk (`af60seq_final/ef_in`, arm `trunkall`) to the
writer's (`scratch/writer/ef_final/in`, arm `sel_writer`). The GT volumes are bit-identical (max diff < 1e-4) for 479/480.

| arm (479 vols) | PSNR* | low-freq PSNR* (Gauss σ=2 px) | high-freq PSNR* (residual) | sharpness (grad energy / GT) |
|---|---|---|---|---|
| latent fusion (trunkall) | 36.96 | 41.69 | 40.67 | **0.75** |
| writer | 38.26 | 42.22 | 42.88 | **0.85** |
| selector anchor | 33.81 | 37.50 | 38.88 | 0.69 |
*Whole masked volume, so absolute values are inflated. The writer−trunk gap is 1.30 dB here, versus 1.35 heart PSNR in docs/135.

**About 80% of the PSNR gap is high-frequency.** The writer leads by +2.2 dB on the high band and only +0.5 dB on the
low band. Latent fusion places the anatomy almost as well as the writer. Its deficit is blur.

**Paired EF, same 40 bundles** (`score2_*/rows.json` vs `ef_rows.json`, matching GT EF): EF MAE 3.15 (trunk) vs 3.97
(writer). The trunk is better on 23/40 bundles, Wilcoxon **p = 0.29**. LV curve NMAE is 5.88 vs 5.51% (trunk better on
19/40, p = 0.68). **So the "decode wins on EF" claim is not established.** Both are about tied on EF and VTC. I drop it as an
argument and build the case on other grounds.

## 1. What a learned decode buys that a splat of real pixels cannot (measured)
1. **Synthesis beyond any acquired frame.** Under the seq protocol the best single real frame inside each plane's window
   gives 22.29 dB (N=6) and 23.13 dB (N=12). The trunk gives 25.42 and 26.36 (docs/135 §9), i.e. **+3.1 to +3.2 dB above
   the best real pixel it could pick.** The right cross-section at the right phase often does not exist when the window
   spans less than one breath. A splat can only move and blend pixels that are wrong in content (docs/134 §1: the content
   loss is 5.6 dB, and placement EPE is already 0.90 mm). Only something that borrows from neighbouring planes and other
   phases, through 3D latent self-attention, can partly fill this. Real-time scans of 1–2 s per plane are exactly in
   this regime.
2. **No selector or frozen anchor model.** The writer needs the docs/130 selector's top-16 and a frozen CardioStitch pass.
   Its ceiling is bounded by what the selector shortlists. Latent fusion is one model. It is frame-permutation
   invariant and N-agnostic, and **cost is linear in N** (8.8 s/vol at N=60 at 224, vs 34.3 s for global attention).
3. **N-monotone by construction.** N=1 → 60 gives +4.0 dB on 20/20 subjects (p = 2e-6). There is no top-K cutoff.
4. **Hole filling is NOT a unique advantage.** The writer's softmax-splat also fills holes (holes 0.21 → 0.003). I concede
   this point.

## 2. Why the decoded volume is blurry (ranked; evidence vs hypothesis)
- **(a) Output parameterisation (measured indirectly).** The free CNN decoder regresses an L1 conditional median.
  Wherever frame phase or breathing is ambiguous (moving edges), the median is a smeared edge. The writer uses the same
  L1 loss, but its output is a convex blend of real pixels. When the weights concentrate (92% on rest frames), it
  inherits real texture: sharpness 0.85 vs 0.75.
- **(b) Bottleneck resolution (measured).** At 224 the trunk tokens are 16² (one token covers 16 px of the 256 grid,
  about 22 mm). The head's 64² latent cells are 4 px. Decoding from a 37² grid alone caps at 26–28.5 dB. The 64² latent
  with a raw-pixel stem reaches **34.6 dB on GT-autoencode**, versus 37.5 for the oracle real frame. So even perfect
  input loses about 3 dB in the decoder. That explains the blur at the reference plane: the true target-phase frame
  passes through a 4×-downsampled bottleneck. Its breathing shift also differs from GT, so a copy would be wrong anyway.
- **(c) Loss.** Plain L1 has no high-frequency term (hypothesis that this matters; GaLA-SVR uses L1 + D-SSIM).

**Fixes, in order:** a full-resolution real-pixel path in the output (§3), which addresses (a) and (b). In E1,
`diag_skip` showed a 256² raw-pixel skip raises gtae from ~28 to 42 dB. Then add a gradient-L1 or SSIM term. **No GAN or
perceptual loss**, because that adds texture hallucination, which is exactly what reviewers distrust. More trunk tokens
(518, 37²) give only +0.35 dB (518 vs 224 trunk at N=60, 29.49 vs 29.14), so resolution of the trunk is not the main lever.

## 3. Concrete design: "decode-to-blend" head on the latent-fusion trunk
Keep the trunk unchanged: frame attention → per-plane latent write → 3D latent self-attention → gated read. Change only
what the head outputs, per output pixel x of plane z:

  V(x) = Σ_k w_k(x) · I_k(x + u_k(x))  +  clip(ρ(x), ±ε)

- k runs over the frames of plane z and of planes z±1 (through-plane content for breathing).
- w = softmax of logits from the 64² latent, upsampled with a full-resolution guided refinement.
- u_k is a bounded sub-pixel in-plane warp. The writer's warps barely move, so ±2 px is enough.
- ρ is a decoded residual, bounded by ε (e.g. 0.1 of the intensity range) and penalised with λ‖ρ‖₁, so the model
  prefers real pixels and synthesises only where no frame has the content.

This differs from arm B, which is failing (25.41 vs base 26.80 at 14k). B decodes the trunk latent only and adds the
pixel softmax as a zero-init side branch. Here the blend IS the output, the per-frame-token head stays (it is what
works),
and ρ is constrained. It is the writer's output form with latent fusion's brain: no selector, all N, linear cost.

Hypothesised numbers (unverified): PSNR ≥ the writer's 30.5 (same output form, better frame scoring from all N),
sharpness ≥ 0.85, EF MAE about 3, at about the same cost as now. At N ≤ 12, the ρ channel should keep most of the +3 dB
over the best real frame. If it cannot, the synthesis advantage needs unbounded decoding, and that should be stated
openly.

## 4. Safeguards that make a decoded output acceptable
1. **Provenance map (free with §3):** per voxel, the fraction from real pixels versus |ρ|, plus which frames (and which
   planes) contributed. Display "% synthesised" inside the LV/RV contours with every result.
2. **Data consistency against observations, with no labels needed.**
   (i) *Reference:* re-slicing V at the reference plane, shifted by the predicted breathing offset r̂, must reproduce
   the observed reference frame: residual ‖S_{z_ref+r̂}(V) − I_ref‖. Use it as a training loss and a test-time check.
   (ii) *Whole-acquisition explanation:* the 12-phase cine {V_t} must explain every acquired frame k:
   e_k = min over t and |r| ≤ r_max of ‖S_{z_k+r}(V_t) − I_k‖. This is classical SVR's data term, applied post hoc. A
   plane whose frames are poorly explained is flagged. It uses only z, as the contract allows.
3. **Free uncertainty from N-invariance.** Split the N frames into M=4 *interleaved* subsets (every 4th frame, so each
   still spans all beats and the full breath). Run M passes and take the per-voxel std. Because cost is linear in N,
   **M passes of N/M frames cost the same as one N pass**. Report σ maps. If LV-ROI σ > τ, abstain or rescan the plane.
4. **Explicit failure detection target.** ACDC_patient106 (dilated LV, flat predicted VTC, EF ≈ 0) is the known
   failure. Safeguards 2 and 3 must flag it, otherwise they are cosmetic.
5. **Hard rules:** no GAN or perceptual loss, ρ bounded, and report heart PSNR, sharpness and EF together.

## 5. Speed, N-invariance and ZPressor
- The per-plane latent is *already* a ZPressor-style compression: fixed-size states Z that all frames write into by
  cross-attention. ZPressor uses FPS-chosen anchor views as queries. We use learned, position-addressed queries, which
  need no camera-distance metric. ZPressor's own ablation supports fusing over dropping (w/o fusion −0.5 dB, "fuse
  anchors" also worse). Its anchor selection needs a geometric distance. We have none for phase or breath, and
  pre-trunk dropping risks discarding exactly the one right-phase, rest-breathing frame for some target.
  **Verdict: pre-trunk compression hurts.** The latent already gives N-invariant state size.
- The real speed lever is that **a 12-phase cine re-runs the whole trunk 12×** (12 × 8.8 s = 106 s at 224; 12 × 32.5 s =
  6.5 min at 518). Only the anchor flag is target-dependent. Proposal (hypothesis): make the first L frame blocks and
  the write anchor-free, so they are cached once per scan, and inject the reference only into the latent self-attention
  and the head. That gives about 1 encode + 12 cheap decodes, roughly 5–10× for a cine. A milder ZPressor-like step is
  late-block frame dropping: frames write for the first L blocks, then only the latent continues. It is learned, not
  FPS.

## 6. Cheapest falsifying experiments (existing checkpoints, eval only)
1. **Done (CPU):** the high/low-frequency split above. If the low-band gap had dominated, decoding would be
   mislocalising anatomy, and I would concede to the splat side. It does not: 0.5 vs 2.2 dB.
2. **Does the trunk already know which real pixels to trust? (GPU, about 1 h, eval only).** For
   `trunk224seq_s10000` on the 40 bundles, take the write-attention mass per frame and its Spearman with the true |dz|
   and |Δphase| (the writer's score reaches 0.72). If ρ_s < 0.3, the decode-to-blend head would need the selector
   after all, which falsifies §3's "no selector" premise.
3. **Bootstrap σ calibration (GPU, about the cost of one all-frames eval).** Run 4 interleaved 15-frame subsets per
   bundle and compute Spearman(σ, |err|) per voxel in the heart ROI. Check whether σ flags ACDC_106. A Spearman below
   0.3, or a miss on ACDC_106, falsifies safeguard 3.

## 7. Biggest risk
The trust safeguards cover the easy pixels. With a bounded ρ, the model either loses the +3 dB synthesis advantage at
short windows, or the synthesised residual is large exactly where clinicians care (moving endocardial edges at
extreme phases). There it gets flagged rather than fixed. Also, by my own paired test, latent fusion has **no
significant EF advantage** over the writer (p = 0.29). If §3 does not close the 1.3 dB blur gap, the honest position
is: latent fusion is the cheaper, selector-free, N-monotone engine, and the writer's real-pixel output form is the one
to ship.
