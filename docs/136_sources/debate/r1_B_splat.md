# Position B: explicit motion + splat REAL pixels only (no generative decode)

## 0. Thesis in one line
The N-frame problem is a **retrospective-gating problem, not a synthesis problem**: for any target phase the right-phase, at-rest content usually *already exists* among the N frames. So the model's job is to **pick it, place it, and say where it came from**, not to decode an image. Clinicians already trust this operation. Retrospective / self-gated binning of free-running data (self-gated cine, XD-GRASP-style respiratory and cardiac binning) is standard MRI practice (cited from memory, not re-read here). What we add is a learned, image-only gate plus a small, bounded motion field.

## 1. Evidence that selection, not generation, is the lever (all measured)
- **Real pixels have the higher ceiling.** With true positions and no model, the best phase+rest frame per plane scores 36.17 dB, and a softmax splat of the top 4 scores 37.38 (docs/134 §4). The decoder fed the *GT target slices* (gtae) reaches only 34.6 on val (brief). The generative path loses about 3 dB even with perfect input. A splat of real pixels does not have that cap.
- **The explicit writer beats every decoder on PSNR**: 30.47 vs 29.07–29.70. It is −0.99 dB from the oracle one-frame pick (p = 0.13), and **33.22 with oracle anchors**.
- **The writer's gain is selection.** Its score is a breathing detector (Spearman 0.72 vs |dz|; 92% of weight on rest frames). The warp heads move under 1 mm. Copies of the anchor give 26.08, so the gain comes entirely from new real frames.
- **The best measured volume-time curve is a real-pixel pick.** The oracle one-frame pick has EF slope 1.04 and curve NMAE 3.6%, the best of every arm (docs/134 §9c). Its EF MAE of 3.27 matches the latent trunk's 2.8–3.5. EF accuracy needs *correct selection*. It does not need a decoder.
- **Warping wrong-phase frames to the target is a weak lever.** The oracle-transport probe (elastix DVFs, n=60) gains +1.4 dB at most. It gives +2.2 at ED but collapses at ES (recov 0.09). Gold-standard inter-phase registration explains only ~37% of the motion-region variance. Inter-phase change in a fixed SAX plane is largely **non-diffeomorphic**: the base descends through-plane in systole, which is a content change, just like breathing. **Conclusion: do not warp far-phase frames. Exclude them.** Warp only within ±1 phase bin, where the residual is small and close to diffeomorphic.

## 2. Architecture: "GateSplat"
Frozen CardioStitch trunk + a writer-style gate. This is the writer made *explicit, sparse and factorised*.

1. **Reference and anchors (contract kept).** Slot 0 is the target-phase reference frame. Its pixels are written at fixed top weight because they *are* the target. Anchors (one per plane) go through the frozen CardioStitch trunk exactly as today, giving per-pixel Δ. This is the only place the target phase enters, and it enters as image content only.
2. **All N·D frames → frozen DINO tokens.** These are already computed for the selector, use per-slice centring, and are **target-independent**: computed once per scan and reused for all 12 target phases.
3. **Gate network** (4-layer, dim 192, as in the writer). Each layer runs intra-frame attention, then attention among the plane's frames, then cross-attention to the anchors' final tokens. It is a set transformer, so it is permutation-invariant and N-agnostic. It has **three separate, inspectable heads per frame** instead of one entangled score:
   - `p_f`: phase-consistency with the target, i.e. "does this frame look like what the anchors and reference imply for this plane". This is learned from images, the same as the selector (phase error 1.22 bins today).
   - `r_f`: rest-ness, i.e. "is this the reference cross-section". The writer already learns this (ρ = 0.72).
   - `m_f(u,v)`: a per-patch validity map, for local corruption such as through-plane inflow at the base. The per-patch writer measured +0.17 dB from this.
   - Weight: `w = entmax_α(p_f + r_f + m_f)` over the plane's frames, with α ≈ 1.5 (sparse). **Wrong-phase frames get exactly zero weight**, not e⁻⁵. Hypothesis: the writer's slope of 0.85 comes from off-phase frames leaking weight and smoothing the cycle extremes. Exact zeros remove that leak and make provenance clean.
4. **Bounded explicit motion per contributing frame.** A rigid in-plane plus through-plane offset (breathing), plus a smooth residual DVF on the writer's 37² token grid. The residual is tanh-bounded to ≤ 3 mm and allowed only for frames in the support set. Candidates start at identity (docs/134 §6.1: +15.3 vs −2.7 dB for starting at the anchor's Δ).
5. **Softmax/entmax splat of real intensities** with `splat_to_volume(..., weight=w)` at native 256², per-plane max-shift, and z clamped (the §6.6 gotchas). Every voxel is a convex combination of trilinear-spread real pixels.

**Holes without generation.** Each voxel gets a provenance grade:
- **A**: covered by in-window frames.
- **B**: covered only after a fallback that widens the entmax window to ±2 phase bins. This is still real pixels and is flagged.
- **C**: empty. It is shown hatched and reported as a fraction.

There is no in-painting. The writer already reached a hole fraction of 0.001 from real frames alone. Hypothesis: the fraction of grade-B voxels will be small, because 60 frames over 5 beats give ~5 samples of every phase bin.

## 3. Explicit outputs (the trust package)
For each target phase, alongside the volume:
1. Per-frame **DVF** (rigid + residual) for every contributing frame, viewable as a quiver overlay.
2. Per-voxel **provenance**: the top-3 (frame id, acquisition time, source pixel, weight). Since α-entmax support per plane is typically 2–5 frames, this is exact rather than truncated.
3. Per-frame **gate decomposition** (p_f, r_f) over the acquisition timeline. This works as a learned self-gating trace that a physicist can check against ECG and bellows when they exist, as in MIITT.
4. **Disagreement map**: the weighted variance among a voxel's contributors. This is an honest, model-free confidence: high variance means the real frames disagree.
5. Coverage / grade map (A/B/C).

**Trust claim**: no output intensity exists that is not a weighted average of acquired intensities. A reviewer can click any voxel and see the raw frames it came from. A decoder cannot offer this, and it showed visible blur even at the reference plane (brief).

## 4. Speed and N-invariance
Cost = DINO on N·D frames (once per scan) + one trunk pass on D anchors per target + a gate that is linear in N with a small constant + the splat. The writer at this scale costs one trunk pass plus a 4-layer dim-192 head. The latent trunk costs 8.8 s per volume at N=60, 224 px, linear in N with the large constant of a 24-block replacement. I have not measured GateSplat's wall-clock. My hypothesis is that it is well under the 518 trunk's 32.5 s per volume, because only D anchors pass through the 1B trunk. ZPressor-style compression comes almost for free: entmax support *is* the anchor/support split, so per-plane work after gating scales with the 2–5 selected frames, not with N.

## 5. Expected numbers (hypotheses, to be falsified)
- PSNR: writer level or better, 30.5–31.5. Sparsity should not cost PSNR, because top-4 softmax at oracle scores beats a single frame (+1.21).
- **EF**: slope 0.85 → ≥ 0.95, EF MAE ≤ 3.3, which matches the latent trunk. The basis is the oracle pick (slope 1.04, NMAE 3.6%), i.e. EF follows selection purity.
- Bounded warps add ≤ 0.5 dB, because the writer's warps did not move, and transport collapses at ES.

## 6. Cheapest falsifying experiment (no training, existing checkpoints)
On the 40 af60/hrv60 bundles with `w_d4_selcand_recon` s6000 (`tools/writer/eval_writer2.py` path):
1. **Sparsify the existing writer scores.** Arms: softmax T ∈ {1, 0.5, 0.25}, top-k ∈ {1, 2, 4}, entmax-1.5. Measure PSNR, and EF slope / NMAE through the existing `ef_dump → run_seg.sh → ef_score` chain (~30 min × 4 shards).
2. **Purity probe (val, `mech_dump.py`):** the weight share on frames with true phase error > 1 bin, per target, and its correlation with per-subject EF error.

**Falsified if** sharpening does not lift the EF slope above ~0.92 without costing > 0.5 dB, *or* off-phase weight share does not correlate with EF error. Either result would mean the EF gap is not a blending artefact, and that weakens my EF argument.

A second cheap oracle: score with the true phase plus true |dz| (oracle entmax), splat, then segment. If oracle-gated real-pixel splatting does not beat the latent trunk's EF MAE (2.8–3.5), the "no decoder needed for EF" claim falls.

## 7. Biggest risk (honest)
**The simulation flatters selection.** In the sim every plane returns *exactly* to the GT breathing level (rest frames are ~43% of frames, docs/134 caveat), and off-level content is a linear blend of neighbouring planes. On real data with end-expiration drift, irregular breathing, or deep-breath-only planes, there may be **no** frame with the right cross-section. Explicit splatting then cannot create it. It can only flag it (grade B/C, high disagreement), whereas a decoder would invent a plausible one. My position is that flagging is the *correct* clinical behaviour. But it will cost PSNR against a sim GT, and M&Ms is already −4.1 dB from the oracle pick. The second risk: `p_f` must infer phase from images under AF/HRV. The writer could *use* good candidates but not *find* them (−0.39 vs +2.01 dB, docs/134 §6.5). If the phase gate cannot be learned end-to-end, GateSplat inherits the selector's 1.22-bin phase error. The fix then is the anchor picker, not the writer: the writer on oracle anchors scores 33.22.

## 8. Contract notes
- Phase is **inferred** from image content relative to the reference. It is never an input, which is the same status as today's selector.
- Within-plane **acquisition order** (timestamps) would make self-gating far easier, because the frames form a periodic stream. Timestamps are not t or r, but the contract as written ("only z") excludes them. I flag this as a decision for the user; default is permutation-invariant.
