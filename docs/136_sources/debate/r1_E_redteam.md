# Round 1 — Debater E (red team + new ideas)

## 0. Claim in one line

The task is really **gating** (which acquired frames show this plane at the target phase and at rest
breathing?) followed by **writing** (put those pixels in place). In our simulation, writing is almost free.
Every learned model we have loses 5–7 dB *in the writing step* that a no-model splat does not lose. So I
propose a gate-then-splat design (§4). It is not a bigger network. The cheapest test to falsify it needs
no training (§5).

## 1. The numbers that matter (all measured, docs/134 §1, §4)

| arm (same frames) | heart PSNR |
|---|---|
| breathing-free right-phase frames, **no model, native-256 splat** | **39.2** |
| same frames, no model, 518-point splat | 36.1 |
| same frames, **frozen CardioStitch** | 32.1 |
| af60: no model, oracle phase+rest frame (true position) | 36.17 |
| af60: no model, oracle top-4 frames, softmax splat | **37.38** |
| af60: frozen model on the same oracle pick / 4 passes | 31.15 / 31.82 |
| writer with oracle anchors (af60 / hrv60) | 31.45 / 32.30 |
| writer, honest (selector anchors) | 30.47 |
| latent-fusion decoder ceiling (gtae, inputs = GT slices) | 34.6 |

What follows from the table:
- **With perfect gating, the learned models are the bottleneck.** On the same oracle frames, going
  native-256 → 518 resample costs 3.1 dB. The frozen Δ costs another 4.0 dB. The writer with oracle
  anchors (≈31.9) is still 5.5 dB below a no-model softmax splat of oracle frames (37.38).
- **Generative decoders have a lower ceiling than copying.** Latent fusion's gtae ceiling (34.6) is below
  the no-model oracle pick (36–37). Even fed GT, the decoder blurs. This fits the brief's note that decoded
  volumes look blurrier "even at the reference plane".
- **With imperfect gating, gating is the bottleneck.**
  - The selector's phase error is 1.54 / 1.26 phases (af12 / hrv12). Random is 3.0; the frame-limited
    oracle is 0.43 / 0.27 (docs/130).
  - The writer's breathing score reaches only Spearman 0.72 vs |dz|.
  - Writer 30.47 vs oracle-anchored writer ≈31.9 → about 1.4 dB is lost to anchor choice. The rest of the
    gap to 37 is lost to the writing machinery.

So the current lineage (CardioStitch → writer → latent fusion) puts its capacity into synthesis. That was
the right move for one frame per plane, where 88% of the error was the appearance wall (docs/44). It is
the wrong move once N ≥ ~10 frames make the right-phase rest frame likely to exist.

## 2. Red-teaming the framing itself

**(i) The simulation flatters any "pick" method. This is the biggest threat to every design here,
including mine.**
- docs/134 §9c caveats: every slice returns *exactly* to the GT breathing level, about 43% of frames are
  rest frames, and there is no real-time noise or resolution loss.
- So a right-phase rest frame *is* the GT slice, up to phase-interpolation error. "Pick + copy" therefore
  solves the sim almost exactly. That is why the no-model oracle reaches 36–39 dB.
- On real data:
  - RT frames are lower resolution than the gated target (MIITT: RT 2.3 mm vs gated 1.5 mm, per project
    memory).
  - End-expiration varies from breath to breath.
  - Docs/131 notes 3–4 mm of non-rigid residual breathing deformation and hysteresis, which the sim lacks.
- Consequences:
  - Sim PSNR cannot rank "pick" designs against "synthesise" designs fairly. Synthesis designs are trained
    to *undo* sim-specific degradations; pick designs get the GT for free.
  - The paired MIITT gated/RT data is the only real arbiter. Any design decision should be confirmed there,
    using EF/VTC agreement against the gated scan, not PSNR.

**(ii) "Reconstruct at the reference's phase" is a per-target framing. It hides a per-subject problem.**
- Each of the 12 target phases is solved independently: 12 × 32.5 s for the 518 trunk at N=60.
- Nothing forces temporal consistency across phases. EF is a *difference* of two such independent
  solves. This is a plausible reason why PSNR gains have not carried to LV EF (writer +4.5 dB, EF n.s.,
  slope 0.85).
- The physics is "sort all frames once, then read out any phase". A sorting computed once per subject
  makes the cine consistent by construction and makes extra phases nearly free.

**(iii) The contract question we keep deferring: acquisition order.**
- docs/129 §5 left it to the user. docs/130 deliberately ignores order.
- Order and timestamps are not t and are not r. Every scanner records them, and every classical self-gating
  method depends on them:
  - x-f / k-space-centre periodicity;
  - manifold self-gating (Usman et al., JMRI 2015);
  - SToRM's manifold Laplacian (Ahmed/Jacob, arXiv 1901.05542).
- With order, beat segmentation within a plane is a 1D periodicity problem. It stays per-beat under AF.
  Without order, we make a network re-derive periodicity from an unordered set, which is a harder problem
  than the physical one.
- **I recommend the user explicitly rule order IN** as an "inferred, not given" cue. My design works
  without it, but works better with it (hypothesis).

## 3. The candidate reframings, judged

| idea | contract | trust | N-invariant / speed | vs the measured facts | verdict |
|---|---|---|---|---|---|
| **(a) Learned self-gating → bin → native splat** | OK: t and r are inferred from images and used as training labels only, as the docs/130 selector already does | best: every voxel is a convex mix of acquired pixels from that plane, plus a rigid offset | gating once per subject, linear in N; each extra phase costs ms | targets the measured bottleneck (gating) and drops the measured 5–7 dB writing loss | **pick** |
| (b) Template + per-phase deformation, V(t)=warp(T, φ_t) | OK | medium: an explicit motion field, but the template is a fused or synthesised volume | one model for the whole cine; EF-consistent | breathing is a *content* loss, so a warp cannot recreate the wrong cross-section (docs/134 §1). Base descent through 8–12 mm pitch needs out-of-plane content the template lacks. Expect blur. The DMoCo / M-DIP line (arXiv 2505.03149, 2412.04639) is per-subject k-space optimisation, not feed-forward | secondary: useful only to *fill* phases where no good frame exists |
| (c) Per-subject TTO (INR / Gaussians) initialised feed-forward | label-free TTO needs per-frame latent (t, r) codes, i.e. gating inside the optimiser | high if data-consistent | minutes per subject (our CiNeVol baseline: 149 s/fit, *with* R-peak labels, docs/116) | in the sim, the data-consistency target is the frames themselves, so it collapses back to gating. Identifiability of t vs r is a known failure mode | optional polish, not the core |
| (d1) Flow-based phase interpolation between two real frames (softmax splatting, Niklaus & Liu 2020) | OK | high: explicit flow, real pixels | cheap | addresses the case where a plane's frames miss the target phase. The oracle phase error at af12 is still 0.27–0.43, and smaller at N=60 | add-on to (a) |
| (d2) ZPressor anchors | needs a distance to pick anchors. The right one is exactly the gating embedding of (a) | — | — | ZPressor uses FPS on camera *poses*. Our pose analogue is (phase, breath), so (a) *is* the anchor selector ZPressor would need | subsumed by (a) |

## 4. Proposed design: **GateSplat**

The design has three parts.
- **G, the gater:** runs once per subject.
- **W, the writer:** runs per target phase and is almost free.
- **F, the filler:** optional.

**G — gater (once per subject, all D×N frames).**
- **Input:** the frozen DINO patch tokens. These are already computed and shared in the docs/130 selector:
  - per-plane centring and RMS scaling;
  - attention pooling with heart-ROI attention.
- **Order (only if the user allows it):** add a small 1D temporal conv over frame order within a plane.
- **Outputs per frame f:**
  - a cardiac embedding `e_f ∈ S¹` (cos/sin of phase);
  - a rest logit `b_f`;
  - a rigid breathing offset `o_f = (dx, dy, dz)`, i.e. 3 explicit numbers per frame.
- **Training: supervised on simulated labels, as training labels only.**
  - Phase uses a circular loss. Rest uses |dz|. Offset uses the known shift.
  - The gater is trained **separately and frozen first**. docs/134 §6.3 measured that co-training these
    auxiliary losses with reconstruction hurt.
- **The reference frame is embedded the same way, giving `e_ref`.** Cross-plane phase alignment comes for
  free because every plane maps into the same S¹. This is the selector's job, done once for all 12 targets
  instead of per target.

**W — writer (per target phase).**
- **Weights:** within plane z, `w_f = softmax_f(κ·cos∠(e_f, e_ref) + λ·b_f)`, top-k (k≈4).
  - κ and λ are learned scalars, or fitted on val.
- **Placement:** frame f at `scanner_coords + o_f`. There is **no dense Δ by default**. An optional dense
  residual is zero-initialised and penalised. It must earn its place on val.
- **Splat:** `splat_to_volume(..., weight=w)` on the **native 256 grid**, not the 518 point grid. This
  alone is worth 3.1 dB on oracle frames.
- **Output:** the volume plus a **provenance map** (per voxel: which frames, which weights, and the offsets
  used). This is the trust story. Every output pixel is auditable back to an acquisition.

**F — filler (optional, only where max_f w_f is low).**
- Use flow interpolation between the two best-bracketing real frames of that plane (d1).
- If that is still empty, fall back to the existing CardioStitch / latent-fusion prediction, flagged in the
  provenance map.
- This is where (b) and the generative models stay useful: as a labelled fallback, never the default.

**Properties.**
- **N-invariance:** the gater is per-frame; the writer is a softmax over a set.
- **Speed:** DINO embedding of D·N frames dominates. The selector measured +0.5 s per subject at F=12, so
  roughly 2–3 s at N=60 (hypothesis). A 12-phase cine then costs about 12 splats. Compare latent fusion at
  12 × 8.8 s (224) or 12 × 32.5 s (518).
- **EF:** one sorting serves all phases, so the VTC is internally consistent.
- **Known risk:** blending smooths the cycle extremes. The writer's slope was 0.85, while the oracle *pick*
  had the best curve NMAE (3.6%) and slope 1.04. Mitigation: keep the temperature low (near-argmax) at the
  ED/ES extremes, and tune κ on val **EF**, not only PSNR.

**What this gives up.**
- Appearance synthesis for planes where no right-phase rest frame was acquired. F only partly covers this.
- At low N (e.g. N ≤ 4), CardioStitch-style synthesis should win. So GateSplat is the N ≥ ~10 regime. The
  real-time protocol (60–190 frames per plane) is in that regime.

## 5. Cheapest falsifying experiment (no training, existing checkpoints and code)

**Base:** `tools/writer/oracle_probe.py`. It already has the no-model softmax splat with z-clamp, as the
docs/134 §6.6 bug fix requires. Run it on the 40 af60/hrv60 bundles, 12 targets each.

| arm | phase score | rest score | placement |
|---|---|---|---|
| **A (the design, untrained)** | docs/130 selector (`frame_selector/`, best step) | docs/134 writer's learned score (`snap_w_d4_selcand_recon_s6000`) on the selector top-16 | own plane + writer's rigid offset; no model; native 256; top-4 softmax |
| B | oracle phase | writer score | as A |
| C | selector | oracle \|dz\| | as A |
| D | as A | as A | Δ from the frozen 518 model instead of identity + offset |

**Kill criteria (stated before running).**
- **A < 29.97 dB** (writer 30.47 minus 0.5): the premise that gating can stand alone with the writing
  network removed is false at today's gater quality. GateSplat is dead, and the money stays on
  writer / latent fusion.
- **A ≥ 30.47:** GateSplat beats the best model with *zero* training, and the decision is clear.
- **The middle band:** B − A and C − A tell whether to invest in phase gating or breathing gating.
- **D − A:** measures directly whether the model's Δ helps or hurts on learned picks. The prediction from
  §1 is that it hurts.
- **EF:** run nnU-Net EF/VTC on A. It must reach EF MAE ≤ 3.97 (writer) to count as a win on the second
  axis.
- **Cost:** CPU/GPU-light inference over cached selector and writer scores, roughly one GPU-hour. Nothing
  in `evaluation/` is touched; output goes to `temp/`.

**Second gate (before any paper claim):** repeat A on the MIITT paired RT/gated subjects. There, copying no
longer equals the GT (§2.i), so this is where pick-vs-synthesise is decided honestly.

## 6. Hypotheses vs facts

- **Measured (cited):** every number in §1; the selector's phase errors; the writer score's Spearman 0.72;
  the sim caveats; the cost numbers in the brief.
- **Hypotheses, not measured:**
  - that learned gating plus native splat beats the writer (that is what §5 tests);
  - the ~2–3 s gater cost at N=60;
  - that a temporal-order cue improves gating;
  - that one shared sorting improves EF consistency.
- **Literature:** read from abstracts or snippets only, not full text:
  - Usman 2015;
  - SToRM;
  - DMoCo;
  - M-DIP.

Sources: [Usman et al. manifold self-gating](https://www.ing.uc.cl/publicaciones/manifold-learning-based-ecg-free-free-breathing-cardiac-cine-mri), [SToRM spiral](https://www.arxiv.org/abs/1901.05542v1), [DMoCo](https://arxiv.org/pdf/2505.03149v3), [M-DIP](https://arxiv.org/abs/2412.04639v1), [MoCo-INR](https://arxiv.org/pdf/2511.11436).
