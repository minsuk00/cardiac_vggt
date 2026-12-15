# C, debate 2, round 1: "Decode, and make it honest"

## One sentence
**One permutation-invariant set model reads every frame of every plane and writes the target-phase volume. It
earns trust by checking that volume against the frames that were actually acquired, not by restricting the
output to copies of pixels.**

## 1. Design (this is latent fusion as it exists, with three additions)
- **Input.** All N·D frames, each with its z. One reference frame carries the index-0 camera/register token.
  Nothing else.
- **Path, identical for every frame.** Frame attention → write into a per-plane latent → 3D latent
  self-attention → gated read. ×24 blocks. Head (Latent64) → one image per plane.
- **Output.** The target volume (D×256²). No motion field, no per-frame weights. Plus two per-voxel maps (§4).
- **Additions** (none adds a stage, a K or a gate):
  - (a) A full-resolution raw-pixel skip into the decoder. In E1 `diag_skip`, this took gtae from ~28 to 42 dB.
  - (b) A gradient-L1 term in the loss. No GAN and no perceptual loss.
  - (c) The trust maps of §4.

## 2. Why "splat real pixels" is false comfort here (measured)
1. **The right pixel often does not exist.**
   - Breathing is a content loss of 5.6 dB at the correct phase. A breathed frame images the wrong cross-section,
     and moving it cannot fix that (docs/134 §1). Placement is already solved (EPE 0.90 mm).
   - With consecutive windows, the best real frame inside a plane's window reaches 22.29 dB (N=6) and 23.13 dB
     (N=12). Latent fusion reaches 25.42 and 26.36 (docs/135 §9). That is **+3.1 dB above any splat that is
     limited to the pixels it was given.**
2. **A blend is not a measurement.**
   - The writer outputs a softmax average of up to 16 frames. No scanner acquired that pixel.
   - Which anatomy appears is decided by learned weights, so it is a learned prior as well.
   - Bhadra et al. (arXiv 2012.00646) define hallucination as the part of the reconstruction that the
     measurements do not determine (the null space). Writing the output as a blend does not change that part. It
     only hides it.
3. **New measurement (CPU, `debate2/dc_probe.py`, 40 af60/hrv60 bundles, 386 planes).**
   - Method: for each plane, I compared every acquired (breathed) frame with the 12 output volumes and kept the
     best match, e(z,k) = min_t ‖V_t[z] − I_k‖² over the heart ROI.
   - **The writer explains the acquired frames better than the ground truth does.** Its residual is 0.87× the
     GT's, and it exceeds the GT on only 11% of planes. Latent fusion's residual is 1.09× the GT's.
   - So the writer partly reproduces breathed content that the end-expiration target does not contain.
   - Its error **grows** the more it does this: Spearman(dc/dc_GT, relative error) = −0.52 per bundle.
   - **Real pixels do not mean a correct anatomy. The real-pixel output is what imports the breathing.**

## 3. The brief's questions
- **How are wrong-phase and deep-breath frames kept out, with no gating stage?**
  - Each latent cell cross-attends all frames. The keys are content plus position (RoPE, |Δp|², |Δz|). The
    reference reaches every cell through 3D self-attention.
  - Down-weighting a frame is learned end to end from the L1 loss. Nothing is selected.
  - Evidence that it works:
    - No ghosting at N=60 (all-z figures were viewed, test split).
    - EF slope 1.03 (af60) and 0.95 (hrv60). The writer's is 0.85.
    - PSNR rises with N on 20/20 subjects (+4.0 dB, p = 2e-6).
  - A blurring average of wrong frames would show the opposite on each of these.
- **N-agnostic, permutation-invariant, no K.**
  - Cross-attention is a softmax over a set, with log-N scaling.
  - The invariance test passes, and its fault case fires (docs/135 §6.2).
  - Cost is linear in N: 8.8 s per volume at N=60 at 224 px.
- **Uniform path.** Every frame goes through the same blocks. The reference frame differs only in its token
  index.
- **What is generated vs real, and how is it shown?**
  - All of the output is inferred, and that is stated plainly.
  - Provenance is not "which pixel was copied". It is "how well this voxel is supported by the acquisitions" (§4).
- **What it reuses.**
  - The trunk checkpoints `trunk224seq_s10000` and `trunk_opt_rand_s10000`, with E1's head.
  - The eval chain `eval_af60_seq` → `run_seg` → `ef_eval`.
  - Additions (a) and (b) are about 20 lines in `model64.py` and the loss.

## 4. Earning trust without changing the architecture
1. **Breathing-aware forward data consistency.**
   - The check: the 12-phase output {V_t} must explain each acquired frame up to an unknown cardiac phase t and a
     breathing offset r:
     e_k = min over t and |r| ≤ r_max of ‖S_{z_k+r}(V_t) − I_k‖ (S = re-slicing at height z_k + r).
     This is classical SVR's data term, used as a post-hoc check. It is allowed because it only uses z.
   - My probe shows that **the naive version (r = 0) is a weak signal**:
     - Raw residual vs error: Spearman 0.93 per bundle, but this is driven by subject intensity scale.
     - After normalising by the GT's residual: only 0.25 for latent fusion.
     - Between the two models, the arm with the lower residual is also the arm with the lower error on 277/386
       planes (72%).
     - It ranks ACDC_patient106, the known EF failure, 5th–6th of 40.
   - **Therefore the r-search is required, not optional.** Without it, the check rewards copying breathed
     content (§2.3).
2. **Uncertainty for free, from N-invariance.**
   - Split each plane's frames into M = 4 interleaved subsets (every 4th frame), run 4 passes, and report the
     per-voxel standard deviation.
   - Because cost is linear in N, this costs about the same as one N=60 pass.
   - To turn it into a guarantee, calibrate the σ-scaled interval with conformal risk control on val
     (Angelopoulos et al., ICML 2022, image-to-image conformal regression; cited from memory). The output then
     carries a coverage statement, not just a heat map.
3. **Stability.** Antun et al. (PNAS 2020) found learned reconstructions where more samples made results worse.
   Our N-monotonicity on 20/20 subjects is the relevant test, and it passes.
4. **Sharpness.**
   - Measured: sharpness 0.75 of GT, vs 0.85 for the writer. 80% of the 1.3 dB gap is high-frequency (round-1
     `sharp.py`).
   - Cause: a 64² bottleneck plus L1 regression to the median.
   - Fixes (a) and (b) target exactly this, while keeping the output a decode.

## 5. Weaknesses, stated plainly
- **PSNR.** −1.35 dB vs the writer pooled (29.12 vs 30.47). The rand-trained trunk is −0.8 dB.
- **CMRx2024.** −2.7 to −3.0 dB vs the writer. Its low band is also −2.5, so this is mislocalised anatomy, not
  just blur. Cause unknown. CMRx2024 is absent from the 30-subject val set, so val never showed it.
- **EF.** The EF advantage is not established: 3.15 vs 3.97 pp, p = 0.29.
- **ACDC_patient106.** A flat volume–time curve (EF ≈ 0). This is a silent prior failure, which is exactly the
  kind of failure a reviewer fears.

## 6. Cheapest falsifying experiments, no training
1. **Breathing-aware data-consistency residual (CPU, extend `dc_probe.py` with an r-search over the existing NIfTIs
   plus the breath stacks, about 1 h).**
   - Falsified if: Spearman(normalised e, relative error) stays below 0.5 per plane, or ACDC_106 is not in the
     top 5.
   - In that case the trust argument rests only on uncertainty (σ), and I would say so.
2. **σ calibration (GPU, eval only, about one all-frames eval).** Four interleaved subsets on the 40 bundles,
   measuring Spearman(σ, |err|) per voxel in the heart ROI.
   - Falsified if: below 0.3.
3. **Sharpness, cheapest form (GPU, 500 steps).** The gtae gate with skip (a): must reach ≥ 38 dB, sharp. Only
   then train (a)+(b) on the seq recipe.

## 7. Biggest risk and expected numbers
- **Risk.** Fixes (a) and (b) may not close the high-frequency gap, and CMRx2024 may be a domain failure that no
  trust map catches.
- **Expected numbers (hypothesis, unverified):**
  - (a)+(b): +0.5 to +1.0 dB, giving 29.6–30.2 pooled, sharpness ≥ 0.82, EF MAE about 3.
  - Still at or slightly below the writer's 30.47, and below the oracle pick's 31.46.
- **The trade I defend.** About 0.3–0.9 dB of PSNR buys no selector, no K, one uniform path, linear cost, +3 dB at
  short windows, and a measured residual plus a calibrated interval per voxel, in place of the implied honesty of
  copied pixels.
