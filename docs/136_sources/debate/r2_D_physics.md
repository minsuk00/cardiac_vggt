# D — Round 2 rebuttal (physics-grounded hybrid)

## 1. Strongest objection to each other position

**A (compress first).** A sends the selected anchors back through a learned trunk + Δ, but E's table shows that this is where the dB go. On identical oracle frames: native-256 no-model splat 39.2, 518-point splat 36.1, frozen CardioStitch 32.1, oracle-anchored writer ≈31.9 vs no-model top-4 splat 37.38 (docs/134 §1, §4). A trained trunk on M fused anchors re-buys that writing loss to fix a gating problem. Its dropping is also irreversible on the selector's 1.26–1.54-bin phase error (docs/130), and its own falsifier tests a random-trained trunk on phase-concentrated subsets, which is a distribution shift A itself flags.

**B (GateSplat with entmax).** Exact zeros need a phase head `p_f` that is learned end-to-end. docs/134 §6.5 measured that the writer can *use* good candidates but not *find* them (−0.39 own top-16 vs +2.01 selector). A sparse gate makes a wrong pick a hard failure, not a soft one. B's EF-purity hypothesis is untested: writer slope 0.85 could equally be the selector's phase error rather than weight leak.

**C (decode-to-blend).** The "+3.1 dB above the best real pixel" compares against the best *single* real frame at its own plane in short windows (N ≤ 12). It is not compared against a multi-frame blend that includes z±1 frames at their *true* breathing positions. The relevant measured ceiling is no-model top-4 = 37.38 vs single 36.17, both above the decoder's gtae of 34.6. The 1.3 dB gap is 80% high-frequency (C's own measurement), so it is the decoder losing detail that a copy keeps. C's §3 head is also untested, and its closest relative, arm B, is currently losing (25.41 vs 26.80).

**E (gater + native splat).** The gater is supervised on *simulated* phase, rest and offset labels. On real data, every assumption that makes copy ≈ GT breaks (RT 2.3 mm vs gated 1.5 mm in MIITT, drifting end-expiration, non-rigid breathing). E's provenance map says where a pixel came from, but not whether the pixel is *consistent* with everything else acquired. Provenance without a data-consistency check is bookkeeping, not verification.

## 2. What I concede and how my design changes
- **Drop the deformable cardiac warp of wrong-phase frames.** B cites the oracle-transport probe: elastix DVFs give at most +1.4 dB, collapse at ES (recov 0.09), and explain about 37% of motion-region variance. Base descent is a through-plane content loss, the same as breathing. My §1 already suspected this; the measurement settles it. Keep at most a bounded ±1-bin, ≤2 px warp, and only if it earns its place on val.
- **Drop EM reweighting against V⁰ as the main gate.** Its confirmation bias (my own stated top risk) is worse than a once-per-subject gater. Adopt E's gater (phase on S¹, rest logit, rigid offset o_f) as the weight driver. My r_i becomes E's o_f.
- **Adopt the native-256 gather/splat** (worth 3.1 dB on oracle frames). Within the plane drop the trained Δ; E's arm D measures it.
- **What I keep is the trust layer, which is my distinct contribution.**
  - PSF weighting H_z(z_x − z_p − o_f,z): breathed frames feed the voxels they actually imaged, which is GaLA's top-K backward query.
  - The **forward residual** e_f = min_|δ|≤δmax ‖S_{z_p+o_f+δ}(V) − y_f‖, per frame and per patch. This is a label-free check that also works on real data.
  - The GT-free forward loss, for adapting the gater on MIITT/OCMR.

## 3. Convergence
1. The output should be a convex blend of REAL pixels with per-voxel provenance (B, E, me; C's §3 is the same form plus a bounded ρ). Generative synthesis is at most a flagged, bounded filler (B's grade B/C, C's ρ, E's F, my Stage 3).
2. Gating (phase + rest) is the bottleneck, not warping: the writer's warps barely move, transport collapses at ES, and the writer's gain is a breathing detector.
3. ZPressor anchors are gating under another name (A, C, E agree).
4. The sim flatters "pick" designs. MIITT paired RT/gated, scored on EF/VTC, is the real arbiter.
5. EF is tied: C's paired test gives 3.15 vs 3.97, p = 0.29. Nobody owns EF yet.

## 4. Revised recommendation and the decisive experiment
**Recommendation.** Use E's once-per-subject gater feeding a native-256, PSF-weighted gather of real pixels, with no trunk in the writing path. Outputs: volume, provenance, disagreement map (B), and forward-residual map (mine). Latent fusion stays as the flagged filler for voxels where gate mass is low, and as the low-N (N ≤ ~10) model.

**Decisive cheap experiment (no training; 40 af60/hrv60 bundles; `tools/writer/oracle_probe.py` infrastructure).** Use E's arm A (selector phase score × writer rest score, own plane + writer rigid offset, native 256, top-4). Add two arms and one readout:
- **A_psf:** A with H_z-weighted placement of the off-level frames at their offset, instead of discarding them.
- **A_518:** A splatted on the 518 point grid, to isolate the 3.1 dB resolution term on *learned* picks.
- **Readout:** nnU-Net EF/VTC for A, the writer and latent fusion, all on the same bundles. For each method's saved volumes, also the per-voxel forward residual e_f (CPU), with Spearman(e, |err|) in the heart ROI and whether it flags ACDC_patient106.

**Decision rule, set in advance:**
- If A ≥ 30.47 dB and EF MAE ≤ 3.97: GateSplat beats every trained model with zero training. Stop investing in decoders and trunks for N ≥ 10.
- If A < 29.97 dB: gating quality is the blocker. Invest in the gater, not the writer.
- If residual Spearman ≥ 0.3 across all three methods: the forward residual is a valid label-free trust metric and becomes the MIITT quality gate.
- If residual Spearman < 0.3: drop my trust claim.
