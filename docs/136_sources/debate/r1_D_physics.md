# D — Physics-grounded hybrid: forward model + motion-compensated GATHER of real pixels

## 0. Thesis in one paragraph
The writer (30.47 dB) already is an implicit SVR: its learned score is a breathing detector (Spearman 0.72 vs |dz|, 92% weight on rest frames) and its warps barely move (docs/134 §9b). In GaLA-SVR's terms its score is a **learned through-plane PSF weight** and its output is the **adjoint** of a forward model with near-identity motion. I propose making that explicit: estimate each frame's motion relative to the target-phase volume, then build the output by a forward-model-consistent gather of REAL pixels, with weights that come from physics (PSF distance) and data consistency (forward residual) instead of an opaque score. Every output voxel then carries a provenance: which frames, at which estimated motion, with what residual. The generated part is a separate, masked residual. The model never sees t or r; both are *estimated from image content* (as the selector and writer already do).

## 1. Forward model (cardiac version of GaLA Eq. 4)
For frame i of plane p (known z_p), unknown breathing r_i, unknown phase φ_i:

  y_i = D_{z_p + r_i} · B · W_i(V*) + ε_i

V* = target-phase volume (phase defined by the slot-0 reference). r_i = through-plane (+AP) rigid breathing shift; W_i = in-plane deformable cardiac warp from target phase to frame i's phase; B = slice profile H_z (Gaussian, FWHM = slice thickness, GaLA Eq. 6); D = sampling.

Two consequences that the measured facts already support:
- **Breathing is a content loss only at the NOMINAL plane.** A breathed frame is a *correct* measurement of V* at z_p + r_i. Placed at its true position with no model it already gives 25.84 dB alone (vs 23.6 at own plane), and top-4 PSF-free softmax at true positions reaches **37.38 dB** (docs/134 §4). So the right treatment is not "discard breathed frames" but "assign them to where they were acquired, weighted by H_z(d)". Caveat: in our SIM, off-level content is a linear blend of gated planes, so breathed frames carry no new through-plane information; on real data they would fill the 8–12 mm gaps (classical SVR super-resolution). The sim therefore *under*-rewards this design.
- **Cardiac motion is partly through-plane** (base descent): an in-plane warp of a far-phase frame cannot recreate the target cross-section — the same content-loss argument as breathing. So W_i is only trusted for near phases; far-phase frames must be down-weighted, and that down-weighting must come from data (residual), not from a phase label.

## 2. Architecture (feed-forward + 2 unrolled data-consistency iterations)

**Stage 0 — initial estimate V⁰.** The existing writer (selector anchors + top-16 softmax splat, 30.47 dB) or, cheaper, CardioStitch on selector anchors (25.98). Frozen.

**Stage 1 — per-frame motion estimator M (trainable, O(N), small).** Input per frame: the frame y_i, and a stack of predicted slices S_{z_p+δ}(V^k) for δ ∈ {−8,−4,0,+4,+8} mm (forward-model renderings), plus frozen per-frame DINO tokens (already computed for the selector). Output: r_i (1–3 rigid params, GaLA-style: dense per-patch through-plane coordinate + weighted plane fit, which GaLA shows beats direct regression, 3.79 vs 5.71 mm ED), a coarse B-spline cardiac warp u_i (grid ≈ 24–32; our B-spline capacity probe found coarser grids optimal, finer grids tear holes), and nothing else. A frame-level IISA-style attention among the plane's N frames (summary tokens, as in the writer) lets frames agree on the breathing cycle. Cost: N·D small 2D passes, linear in N, no (N·D)² attention.

**Stage 2 — physics gather (no trainable parameters).** For every output voxel x (backward query, GaLA §3.3 — no holes, unlike forward splat):
- map x into frame i: (q_i(x), d_i(x)) = (u_i⁻¹ applied in-plane, signed distance z_x − (z_p + r_i)); use the forward-model direction so no inversion is needed in practice (sample y_i at W_i(x)).
- weight w_i(x) = H_z(d_i) · exp(−ρ_i(x)² / 2σ²) · exp(−‖u_i‖² / 2τ²)
  - H_z: PSF (physics, GaLA Eq. 10).
  - ρ_i(x): **forward residual** of frame i at the patch containing x: |y_i − D B W_i(V^k)|, i.e. "does this frame, warped, agree with the current estimate?" This is robust-SVR outlier weighting (Kuklisova-Murgasova 2012 EM) and is the answer to "which information to splat": a wrong-phase frame contributes only where, after its estimated warp, it explains the data.
  - ‖u_i‖ prior: frames that need a big cardiac warp (far phase) are down-weighted — an *estimated* phase similarity from image content, never a phase label. The reference frame's mid plane fixes what "target phase" means.
- top-K (K = 8) frames per voxel by w → N-invariant cost after Stage 1 (GaLA's top-K per stack).
- V^{k+1}(x) = Σ_i w_i y_i(W_i(x)) / Σ_i w_i.

Iterate Stage 1–2 twice (k = 0, 1). σ, τ, K are scalars learned or fixed; nothing in Stage 2 can invent intensity.

**Stage 3 — masked generative residual.** A small 3D CNN R predicts ΔV only where trust is low: V_out = V² + (1 − T)·R(V², T), with trust T(x) = clamp(Σ_i w_i(x)/τ_c) · exp(−ρ̄(x)). Output both V_out and T. Report PSNR separately on T > 0.5 voxels (measured) and the rest (generated). This answers the reviewer: "these voxels are real acquired pixels, moved by this displacement field, and the field explains the data to residual ρ".

**Training.** Reconstruction L1 + heart-ROI L1 against the gated GT (as now), back-propagated through the differentiable gather into M. **Plus a GT-free forward loss** L_fwd = Σ_i w_i |y_i − D B W_i(V_out)| — no aux label losses (docs/134 §6.3: label aux losses hurt the writer). L_fwd is computable on REAL real-time data, so the same loss enables test-time adaptation / a label-free quality check (leave-one-frame-out prediction error) on OCMR/MIITT, which no generative decoder offers.

**Feature vs intensity.** Features for *estimation* (M uses DINO tokens and rendered slices), intensities for *output*. GaLA's +1.7 dB of feature aggregation over forward-lifting (29.47 vs 27.79, dHCP) is measured against a forward splat with holes and is tied to a Gaussian decoder (i.e. generative). Our own data say decoded latents lose to real-pixel splat on PSNR (writer 30.47 vs latent fusion 29.07–29.70) and are visibly blurrier. GaLA's transferable lesson is the **backward query + PSF top-K**, which I keep, applied to pixels.

## 3. Information contract
Inputs: frames + z_p + the slot-0 reference. r_i and u_i are model OUTPUTS estimated from image content (as the paper's Δ already is). The ‖u_i‖ prior and residual are image-derived phase similarity, the same status as the selector's ranking. No t, no r enters.

## 4. Expected numbers (hypotheses, not measured)
- Ceiling: oracle placement + phase-only gather ≈ 37.4 dB (no model, top-4, docs/134 §4); the physics gather sits under this ceiling, not under the decoder's gtae 34.6.
- Learned: ≥ writer 30.47 + 0.5–1.0 dB, i.e. ≈ the oracle one-frame pick 31.46. Main sources: explicit true-position placement of breathed frames (writer leaves them at identity: warps barely move), and residual weighting replacing a per-frame score (writer's per-patch score already gave +0.17 dB, p = 0.009).
- EF: writer-level or better (≤ 4 pp), *only if* the ‖u‖ / residual weights keep far-phase frames out; I do not expect latent fusion's 2.8–3.5 pp from this alone.
- Speed: Stage 1 ~1–2 s for 60×15 frames (small 2D nets, unmeasured); Stage 2 O(voxels·K).

## 5. Cheapest falsifying experiment (no training, no `evaluation/` edits)
On the 40 af60/hrv60 bundles with `tools/writer/eval_writer.py` / `oracle_probe.py` infrastructure (CPU-feasible gather, GPU only for the existing frozen writer forward):
1. V⁰ = saved writer output for the selector top-16.
2. r_i: per-frame through-plane shift = argmin over δ of |y_i − S_{z_p+δ}(V⁰)| (1-D search, 0.5 mm steps). Check its EPE vs `motion_epe` truth (the model's EPE is 0.90 mm).
3. Gather with w = H_z(d) · exp(−ρ²/2σ²), top-K = 8, ALL 60 frames, u_i = 0 (no cardiac warp).
4. Arm B: add u_i from an off-the-shelf 2D B-spline/demons registration of each frame to S(V⁰).
Decision: if arm 3 ≥ 30.0 dB (within 0.5 of the writer) with zero training, explicit physics weighting is a viable, inspectable replacement for the learned score → build Stage 1/3. If < 29.0 (below latent fusion), the position is falsified for this sim. If arm 4 − arm 3 < +0.1 dB, drop the cardiac-warp branch (wrong-phase frames add nothing; selection suffices).

## 6. Biggest risk
**Confirmation bias of residual weighting.** ρ is measured against V^k, which inherits CardioStitch's appearance wall (88% of its error, docs/44). If V⁰ has the wrong phase appearance, the right-phase frames get high residual and are rejected — EM locks onto V⁰. Mitigations: compute ρ against the reference frame for the mid plane, use a robust (not Gaussian) kernel, and start from the writer (30.47), not the one-frame model. Second risk: the sim's breathed content is a blend of gated planes, so the physics advantage (through-plane super-resolution from breathing) is invisible until real data, and gains in sim may be ≤ the writer's.
