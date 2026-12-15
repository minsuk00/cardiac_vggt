# Debater C: feedback signal and architecture

## Verdict: MAYBE, leaning worth one short training run
Build it only as a **pixel-level corrector of c** fed the SVoRT simulated frame. Train it on a frozen L, and run
it against a control that has the same pixel access but no feedback. Do not re-run the trunk.

## The architectural fact that decides where feedback goes
- **The vote head cannot see pixels.** `DPTHead._forward_impl` reads `images` only for `B, S, H, W`
  (MEASURED: `vggt/heads/dpt_head.py` l.176–178, no other use). So Δ and c are token decisions, upsampled. The
  trunk runs at 224 px, which gives 16×16 tokens (`latent/trunk_g.py` docstring). Over the 358.4 mm FOV that is
  **22.4 mm per token** (MEASURED, arithmetic). Wall motion between ED and ES is sub-token.
- **The gap is selection, not placement.** With oracle weights and Δ=0, N=60 reaches 38.45 dB. With true shift it
  reaches 39.52. The model reaches 30.3–30.5 (CITED docs/138 §3, §8). S (Δ=0) is within 0.5 dB of R (CITED §7). So
  the thing to correct is **c**.
- The softmax over a plane's K frames makes the vote invariant to a constant shift of c (CITED docs/138 §3, unit
  test). So any δc is a **relative ranking** among one plane's frames. That is the right shape for the question.

## Options, ranked
1. **Simulated frame ŷ_f = V_k sampled at f's current position (scanner + Δ_f), concatenated with y_f, into a
   light pixel corrector. CHOSEN.** It is cheap: a `grid_sample` of a (D,256,256) volume at points the vote already
   builds. It works at full pixel resolution, where the head is blind. It is natural because it is SVoRT's
   mechanism and A's measured signal (r_min AUROC 0.76 at N=60, CITED debate-1 A).
2. **Residual only.** Strictly less information than (y, ŷ). The pattern of the difference is what separates the
   causes: rigid in-plane shift means breathing, boundary-normal contraction means phase, diffuse blur or
   double edges means the estimate is wrong. Feed y, ŷ and |y−ŷ| together.
3. **V_k written into the 3-D latent** (as D extra maps, about +2 % tokens). This is the only option that lets the
   network reason about the estimate's 3-D consistency with the reference. But it enters at 22 mm tokens, needs a
   full trunk re-run per iteration, and the trunk with grad already OOMs at K=48 (22.4 s/step at K=36, CITED §3).
   So it cannot be trained at N=60. Defer it to a second stage, and only if (1) passes.
4. **Δ_k, c_k as embeddings alone.** These are the model's own outputs, so they add no new information. This is
   ENS's zero-field case. Keep them only as extra input channels to (1).
5. **Re-running the DPT head with feedback.** The DPT has no pixel input path, so adding one makes it the
   corrector anyway, at about 60 MB of activations per frame (CITED splat_v0 comment). A 3–4-layer CNN is enough.

**Separating "other phase or breath" from "estimate wrong".** Add per-plane pooled channels: min_K and mean_K of
|y−ŷ| per pixel. This is symmetric pooling, so it stays permutation-invariant.
- One frame disagrees while others agree: that frame is in another state. Lower its c.
- No frame agrees (min_K large): V_k is the problem. Do not sharpen there.

The within-plane softmax turns this into exactly the rank the oracle uses. I have no measurement that the trained
net will learn this split (UNVERIFIED).

## Volume step: keep the coverage-normalised splat
With Δ=0, argmin_V Σ w_i (V − y_i)² per voxel is Σ w y / Σ w, which is the vote (derivation). SVoRT needs CG
because thick, oblique slices need PSF deblurring and 3-D super-resolution. We have neither: z is native and
never resampled, and every frame lies on its plane. SVoRT's slice-weight network is our c. A CG solver would add
cost and a deconvolution that invents content, for no identified gain.

## Design and training recipe
- **State:** c_k only. Δ stays fixed from L, because free Δ diverged (V0/V1, CITED §4). Update: c_{k+1} = c_k + δc.
- **Corrector:** per-frame CNN on [y, ŷ, |y−ŷ|, min_K, mean_K, c_k, ‖Δ‖], running at splat_res. The last conv is
  zero-initialised, so **K=1 ≡ L exactly**. Weights are shared across iterations. Iteration k enters as a scalar
  embedding.
- **Unroll:** K=3. Detach between steps (ENS), with the loss (volume L1 + 0.5 heart L1) on every iterate. Detaching
  bounds memory to one step. SVoRT's full backprop is affordable here because the corrector is tiny, so try it
  only if detach fails.
- **Trunk:** frozen, run once per episode with no grad (about 5 s at N=60, CITED §8). This lets training run at the
  true N=60, D ≤ 21, which trunk training cannot reach.
- **Cost (UNVERIFIED estimate):** about 1260 frames × 256² pixels per iteration, chunked and checkpointed. Roughly
  10–15 s/step and under 30 GB. 4k steps ≈ 15 GPU-h per arm on L40S.

## Decisive experiment
Use a frozen L 30k checkpoint. Train two arms with the same corrector, the same K=3 and the same compute:
- **A:** feedback on.
- **B:** ŷ and pooled channels zeroed. This is the "pixel access only" control. It equals a deeper K=1 head, which
  is also SVoRT's "w/o Vol" ablation.

Free readouts: A at k=1 vs k=3, and A run for more steps at inference. Evaluate on the stratified val, then on the
180-subject af60/hrv60 test at N=60 and N=24 (eval_vote_full).
- **GO:** A − B ≥ +0.5 dB heart PSNR at N=60 (paired, ≥ 65 % of bundles). Also A's |dEF| ≤ B's and ≤ L's,
  slope within 0.95–1.05, holes still 0, and A(k=3) − A(k=1) ≥ +0.2 dB (the iteration itself pays).
- **NO-GO:** A − B < 0.2 dB, or any EF regression. If B alone beats L, the finding is that the head needs pixels,
  not that it needs iteration.
- **Total:** about 30 GPU-h training plus about 6 GPU-h eval (UNVERIFIED).

## Strongest argument against my position
ŷ is the model's own consensus. A low residual means "agrees with my guess", not "correct". At iteration 1 the
corrector may simply sharpen L's existing choice. That would lock in phase errors on planes where L blended
wrongly, and the reference anchors only one plane. Debate-1's hand loop gained only through a near-hard-min τ,
with n=3 (CITED; a weak prior).

Also, the frame-level oracle (35.7 dB, CITED §2) shows the gap is frame-state recognition, not resolution. A
second trunk pass with latent feedback (option 3) may be what is really needed, and my cheap design cannot test
that. If A ≈ B, the right conclusion is "feedback at the head adds nothing", not "iteration adds nothing".
