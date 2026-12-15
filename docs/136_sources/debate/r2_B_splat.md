# Round 2, B (explicit motion + real-pixel splat): rebuttal

## 1. Strongest objection to each position

**A (compress first).** Compression runs *before* the trunk, so a frame dropped there is lost for good. The trunk is also the measured lossy step. On the same oracle frames, the frozen CardioStitch Δ costs 4.0 dB against a no-model splat (32.1 vs 36.1, docs/134 §1). The writer on oracle anchors (33.22) still sits about 4 dB under the no-model top-4 splat (37.38). A spends its budget making the trunk see M fused anchors, which is the part that loses information, not the part that is missing it. A also concedes that ZPressor's quality gains were measured against baselines that degrade with N, and ours do not. What remains of A is speed, and gating once per subject (E) gets the same speed without a trunk.

**C (decode, made trustworthy).** C's best number, +3.1 dB over "the best real frame", has two limits:
- It holds at N ≤ 12 consecutive frames, i.e. less than one breath. The protocol is 60–190 frames.
- It is measured against a *single* frame. A top-4 real-pixel splat beats the single best frame by +1.21 dB at oracle scores (docs/134 §4).

C's own split shows the latent path loses mostly high-frequency content: 2.2 dB of the gap is high-frequency, 0.5 dB low-frequency, and sharpness is 0.75 vs 0.85. That is the blur a reviewer sees on endocardial edges. The bounded ρ in C's design runs into this: with a tight bound it gives up the synthesis advantage, and with a loose one the synthetic content lands at the moving edges. C states this risk itself (§7).

**D (physics gather + residual weights).** Residual weighting is circular. ρ is measured against V⁰, which carries CardioStitch's appearance wall (88% of its error, docs/44), so the right-phase frames that disagree with a wrong V⁰ get rejected. Placing breathed frames at z+r adds nothing in our sim, because off-level content is a blend of gated planes (D concedes this). D's cardiac warp branch is bounded by the oracle-transport probe: at most +1.4 dB, collapsing at end-systole (ES).

**E (gate, then splat).** E is closest to my position, and I accept most of it. Two corrections:
- The "3.1 dB native-256 vs 518 splat" gain is **already banked in the writer**, which splats at native 256² (docs/134 §5, step 5). E's "learned models lose 5–7 dB in writing" therefore partly double-counts. The real remaining writing loss is the anchor Δ (about 4 dB on oracle frames), and E's D−A arm tests exactly that.
- A gater supervised on simulated phase and |dz| labels has the sim-to-real risk E itself flags.

## 2. Concessions and how my design changes

1. **EF.** C's paired test (EF MAE 3.15 vs 3.97, p = 0.29) means neither the decode nor the splat side has an EF advantage. My entmax-sharpening claim stays a hypothesis.
2. **"Never generate" becomes "never generate silently".** In short windows the right content may not exist (C at N ≤ 12; E §2.i). I adopt E's tier F. Grade-C voxels may take a fallback (flow interpolation between the bracketing real frames, then the generative prediction). Every fallback voxel is flagged and its PSNR is reported separately.
3. **Gate once per subject** (E §4G), not once per target. One sorting serves all 12 phases, which makes the curve internally consistent by construction and makes extra phases cost one splat each.
4. **Drop the cardiac warp of far-phase frames.** I adopt D's arm-4 kill rule: if a warp adds less than 0.1 dB, there is no warp branch. If any warping survives, it is for *estimation* only, in line with the user's lead (arXiv 2604.02870: backward warping of ViT tokens is more robust than forward pixel warping). Output pixels are never resampled through a deformable field. Pixels move by at most a rigid offset plus a bounded residual.
5. **Adopt the trust checks from C and D.** These are leave-one-frame-out forward residuals (C §4.2, D's L_fwd) and interleaved-subset σ maps (C §4.3). They need no labels and work on real data. That turns my provenance story from "traceable" into "traceable and checked".

## 3. Where the five positions converge

- **Everyone outputs real pixels by default:** A splats, C now proposes "decode-to-blend", D gathers, and E splats. Free decoding is no longer anyone's first choice.
- **The core problem is gating** (phase and rest from image content), not motion. Nobody defends warping far-phase frames.
- **The simulation flatters picking.** MIITT paired RT/gated data, scored on EF/VTC, is the real arbiter.
- **No GAN or perceptual loss.** Provenance and flagged maps are required.
- **The cost of a 12-phase cine should be one encoding plus 12 cheap read-outs.**
- **Acquisition order** should be put to the user as a decision; E and I both flag it.

## 4. Revised recommendation and the decisive cheap experiment

**Recommendation: B+E merged "GateSplat".**
- Gate once per subject, with docs/130 selector phase plus the writer's rest score, for all 12 targets.
- Per target, a sparse top-k/entmax splat at native 256, placed at identity plus a rigid offset.
- The anchor Δ is kept only if the D−A arm shows it helps.
- Provenance and residual/σ checks on every output; flagged fallback only on grade-C voxels.

**The most decisive experiment needs no training.** It discriminates pick-and-splat against latent decoding in *both* regimes:
- **Bundles:** the 40 af60/hrv60 bundles, 12 targets each.
- **Windows:** consecutive windows of N ∈ {12, 60}.
- **Arms:**
  - (a) untrained GateSplat (E arm A) at k ∈ {1, 2, 4} and two temperatures;
  - (b) the writer;
  - (c) the seq latent-fusion trunk, from saved volumes or the existing eval;
  - (d) the frame-limited oracle pick.
- **Metrics:** heart PSNR, high/low-frequency split (C's `sharp.py`), and nnU-Net EF slope/MAE through the existing `ef_dump → run_seg → ef_score` chain.

**Decision rules (set before running):**
- **GateSplat at N = 60 reaches ≥ the writer − 0.5 dB, and EF slope ≥ 0.95 at k ≤ 2:** an explicit, untrained design matches the best learned one. Build it.
- **At N = 12 it trails latent fusion by more than 2 dB:** synthesis is needed in short windows. Ship GateSplat with C's flagged fallback, and pin the regime boundary at N ≥ 12.
- **GateSplat < 29.0 dB at N = 60:** gating quality is the bottleneck, and the money goes to a better gater, not a decoder.

Cost: about one GPU-hour of inference on cached selector/writer scores, plus about 2 h of segmentation.
