# Debater A — "Compress first": CardioStitch-Z

## 0. Thesis in one paragraph
For any one target phase, almost all of the information sits in a handful of real frames per plane: those at
the right phase and near rest breathing. Measured evidence: a no-model splat of the oracle top-4 frames gives
37.38 dB, against 26.62 for an average of all 60 (docs/134 §4). The writer already compresses 60 frames to the
selector's top-16 per plane, and it is the best PSNR model we have: 30.47 dB, against 29.07–29.70 for latent
fusion using all 60. So compress first, using image content only. Run the expensive trunk on M fused anchor
frames per plane, then splat REAL pixels of the anchors and their supports with an explicit Δ. In this design,
compression and the splat do not compete: compression decides **which real pixels are eligible to be
splatted**. That is the user's "which information to splat" problem.

**Honest caveat up front.** ZPressor's quality gains (+0.97 dB at 12 views up to +4.65 dB at 36) are measured
against baselines that *degrade* as N grows ("representation overload", ZPressor Tab. 1). Latent fusion does
not degrade with N: it improves with every N, +4.0 dB from N=1 to 60 with 20/20 subjects improving
(docs/135 §13.1). So the ZPressor quality argument does **not** transfer directly. What does transfer is speed,
memory, a fixed cost per target, and the synergy with the splat described in §3.

## 1. Architecture (per target phase; S0 is computed once per scan)
- **S0 Encode (once per scan).** Frozen DINOv2 `patch_embed` on all N·D frames. This is exactly the selector's
  `embed_all` (docs/130 §3.1), and the cache is shared across all 12 targets.
- **S1 Score (label-free, conditioned on the target).** Each frame f of plane z gets s = s_phase + s_rest.
  - s_phase comes from the docs/130 selector: reference tokens vs candidate tokens, with per-plane centring,
    RMS scaling and attention pooling.
  - s_rest is a per-frame scalar head trained **only through the reconstruction loss**. The writer showed that
    this objective alone learns a breathing detector (Spearman 0.72 vs true |dz|, 92% of the weight on rest
    frames).
  - Neither score takes t or r as input. Both read pixels plus z, which satisfies the contract.
- **S2 Anchors and supports (ZPressor eqs. 4–5, with appearance in place of camera distance).**
  - Pick M anchors per plane by score-weighted farthest-point sampling (MMR): a₁ = argmax s, then
    a_{k+1} = argmax_j [s_j − λ·max_k cos(e_j, e_{a_k})].
  - e is the plane-centred, pooled DINO embedding. Within one plane, appearance varies along only two axes,
    cardiac phase and breathing, so distance in e is a label-free proxy for distance in (t, r).
  - Every other frame becomes a support of its nearest anchor in e.
  - Plain FPS would be wrong: off-rest frames are corrupted (wrong cross-section), so the score dominates and
    diversity only breaks ties.
- **S3 Fuse.**
  - Two ZPressor blocks: anchor tokens cross-attend to their cluster's supports, then self-attention.
  - They carry the measured lesson: RoPE plus a −|Δp|² bias. Unaddressed cross-attention went uniform and gave
    flat output (docs/135 §3).
  - Plus one **cycle token per plane**: a cross-attention over the pooled tokens of all N frames. It keeps the
    whole-cycle context that latent fusion has (see the EF risk in §4).
- **S4 Trunk.** CardioStitch-518 with its **original, pretrained global attention** over M·D + 1 frames. The
  fused tokens enter through the existing `patch_tokens` input of `Aggregator.forward` (docs/130 §3.1).
  - Compression makes global attention affordable again. At 224, CardioStitch at N=4 costs 0.59 s, the same as
    latent fusion (0.61 s).
  - Alternative: the latent-fusion trunk at M=8.
- **S5 Output: explicit, no generative decoder.**
  - Anchors: the DPT outputs Δ per pixel (world = scanner + Δ) plus a per-pixel score.
  - Supports: start at their own position, plus a per-frame rigid offset and a residual read from their
    anchor's fused tokens (writer lesson §6.1: identity base +15.3 dB vs anchor base −2.7 dB with oracle
    scores), plus their own score.
  - Softmax-splat of real pixels: `splat_to_volume(..., weight=e^score)`.
  - Wrong-phase frames are never eligible, because they were neither anchors nor high-scoring supports.
  - Supports fill holes: in the writer, hole filling contributed +2.63 of its +4.49 dB, and the hole fraction
    fell from 0.21 to 0.001.
- **Loss and regime.** L1 + 0.5·heart L1 + Δ smoothness. Train on consecutive windows (seq regime) with N drawn
  from U{12..60} and M fixed (default M=4; ablate 2/4/8).

## 2. The five hard points
**(1) Anchors without labels.**
- Anchors are conditioned on the target through the reference image. That is the selector's job, and it is
  honest: test phase error is 1.26–1.54 bins against 3.0 for random.
- Breathing is handled by s_rest, which the writer learned from the reconstruction loss alone.
- Diversity comes from FPS in a centred DINO embedding.
- Fallback that does not depend on the target: FPS over e with M=12. Per plane this approximates "one rest
  frame per phase bin", computed once per scan. This is a hypothesis: breathing and phase might not separate
  in e.

**(2) The compressed state.** M **real** anchor frames per plane. Each keeps its own pixels and z; its DINO
tokens are rewritten by fusion with its supports. There is also one cycle token per plane. There are no free
latent tokens, so every trunk output stays pixel-aligned to an acquired image. That is what makes an explicit
Δ plus splat possible.

**(3) Output, and why compression helps the splat.**
- The trunk sees M fused anchors; the splat writes M anchors plus their supports, all raw pixels.
- Compression is the gate that solves "most frames are the wrong phase". Ghosting from splatting all 60 is
  measured: 26.62 dB, sharpness 0.60.
- The writer did "compress, then splat" with a 1-anchor frozen trunk. CardioStitch-Z gives the trunk M fused
  anchors instead of one.

**(4) What is lost vs latent fusion, quantified.**
- *Speed (224, D=15, L40S, docs/135 §13.2; the projection is a hypothesis).*
  - Latent fusion at N=60: 8.83 s/volume, so a 12-phase cine takes 106 s.
  - CardioStitch-Z at M=4: about 0.6 s of trunk per target, plus DINO once per scan, plus the selector (about
    +0.5 s/subject measured, docs/130). Under 10 s per cine, roughly 10× faster.
  - At 518: the latent-fusion trunk takes 32.5 s/volume and 30 GB, so about 390 s per cine. The 518 trunk at
    N=4 was 2.6 s and 7.2 GB in the eval loop, so CardioStitch-Z at M=4 is about 30–40 s per cine.
- *Information.*
  - (a) A frame that is badly ranked AND badly clustered is gone before the trunk sees it. This is irreversible.
    ZPressor's "w/o fusion" ablation costs only −0.5 dB, which bounds the value of supports, but only in
    ZPressor's own setting.
  - (b) A splat cannot synthesize a phase that was not acquired. With 60 frames, about 5 per phase bin,
    oracle1 = 37.5 dB shows the right frame almost always exists.
  - (c) Whole-cycle context goes. That may be why latent fusion has the best EF (2.8–3.5 vs the writer's 3.97);
    the cycle token is my hedge for it.
- *Quality prediction (hypothesis).* Pooled af60/hrv60 heart PSNR **≥ 30.5 dB**: the writer's 30.47 was
  reached with ONE frozen anchor per plane, and CardioStitch-Z trains the trunk on M fused anchors. EF MAE
  **≤ 3.5 pp**. Both at ≤ 1/8 of latent fusion's N=60 time.

**(5) Cheapest falsifying experiment: eval only, no training, existing checkpoints.**
- Take the rand-trained 224 latent-fusion trunk (`temp/owned1/e2/trunk224_rand_s10000/best.pt`) under the
  `latent/eval_af60_rand.py` protocol on the 40 af60/hrv60 bundles.
- Replace "all 60" for each non-reference plane with:
  - (a) the selector's top-M, M ∈ {4, 8, 16} (`writer.train.selector_candidates`);
  - (b) random M;
  - (c) FPS-in-e, M=12, independent of the target.
- Known reference points: random-8 = 28.40 / 28.52; all = 29.70 / 29.64.
- Cost: about 1–2 s per volume, so a few GPU-hours.
- **Pass:** selector top-8 ≥ all-60 − 0.5 dB AND ≥ random-8 + 0.8 dB.
- **Falsified:** selector top-8 ≤ random-8 + 0.3 dB. That would mean label-free selection carries no
  information, so the model must see every frame, and compress-first dies.
- Conservative: the trunk was trained on random subsets, so phase-concentrated selector subsets are a shift
  against my design.

## 3. Falsifiable prediction (headline)
1. In the experiment above, selector top-8 lands within 0.5 dB of all-60 at 1.16 s vs 8.83 s per volume.
2. Once trained, CardioStitch-Z (M=4) beats latent fusion all-60 by ≥ 0.5 dB pooled PSNR, without being worse
   on EF MAE, at ≥ 5× lower cost per cine.

## 4. Biggest risk
- **EF.** The writer is a compress-then-splat model too: its PSNR beat everything, but its EF gain over the
  selector was not significant (3.97 vs 5.87, p=0.10). Latent fusion, which sees every frame and decodes
  generatively, has the best EF (2.8 / 3.5).
- If the cycle token does not recover that, compress-first wins PSNR and speed but loses the clinical metric.
- Secondary risks:
  - Selector errors are worst on CMRx25, ACDC and M&Ms (docs/130). Wrong anchors are a hard failure, not a
    soft one.
  - The writer's warp heads "barely move", so explicit per-support Δ may add nothing beyond choosing frames.
