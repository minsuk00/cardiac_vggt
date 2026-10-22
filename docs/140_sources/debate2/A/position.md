# A — Advocate: SVoRT-style iterative vote ("CardioStitch-It")

**Verdict: WORTH BUILDING, behind one ~45 L40S-GPU-h paired run with a zero-feedback control.**

## Why iteration can add what one pass cannot
The one-pass vote picks c blind to its own output. Good weighting is a fixed point: a frame should get weight where it agrees with the consensus of the frames that get weight. IRLS and mean-shift solve that by iterating. One pass must approximate it in token space at 16² tokens per frame (224/14), and it never sees V, which is a nonlinear 256² function of every frame's (Δ, c). The gap is large. At N=60, oracle weights with Δ=0 reach 38.45 dB vs the model's 30.3–30.5 (CITED docs/138 §3, §8). Debate 1 found that frame-vs-estimate residuals localise error better than an edge control: AUC 0.73–0.85 vs 0.69–0.71 (CITED docs/139). So the feedback carries signal. Debate 1 only fed it to hand-set or pointwise correctors, never to the trunk that compares frames with each other. SVoRT's trained iteration was worth +0.75 dB and −1.6 mm (K=1 → K=3, Table 1, CITED). Its w/o-Vol ablation says the volume feedback carries part of that gain.

## Design (concrete, against `latent/splat_v0.py`)
State per frame f: (Δ_f, c_f). Volume: V = `vote(...)`, unchanged.

- **Iterate 0 = today's model.** `run_vote` (l.203) → Δ₀, c₀, V₀.
- **Feedback for iterate k ≥ 1.** All inputs are detached.
  - Simulated frame: ŷ_f = `sample_volume(V_{k−1}, scanner_f + Δ_{k−1,f}, z_scale)` (vggt/utils/splat.py:223). This re-slices the current volume at the frame's current position, exactly as in SVoRT. It is computed at 256² in chunks, then bilinearly resized to the 224 input.
  - Channels: fb_f = [ŷ_f, ŷ_f − y_f, c_{k−1,f}/C_MAX, Δ_{k−1,f} (3 ch, scaled to ~unit)], 6 channels.
- **Where it enters.** It goes into the trunk, so the latent self-attention can compare one frame's discrepancy with every other frame's. A new `fb_embed = Conv2d(6, C, 14, stride 14)`, **zero-initialised**, is added to the patch tokens right after the frozen `patch_embed` (`trunk_g.embed`, l.137: `pt = pt + fb_embed(fb)`). `SplatTrunk.forward` gets an optional `fb` argument. Nothing else changes: no top-K, no frame identity, permutation-invariant, gating-free (fb is a function of real pixels and the model's own outputs).
- **What is updated.** Δ and c, by **absolute re-prediction** from the same shared head. Intensities are never edited, so provenance is kept. The latent is not carried over, which keeps it to one variable.
- **K=1 ≡ the current model, exactly.** With fb_embed = 0, every iterate equals iterate 0 bit-for-bit. That gives a unit test at init. Weights are shared across iterates (no SVT^k copies). A per-iterate trunk copy of a ~1B-parameter model is not affordable.

## Training recipe
- **Init:** arm L best.pt, the best arm at N ≥ 12 (CITED docs/138 §8). Same param groups. fb_embed is in the 2e-4 group; head stays at 1e-5 (Δ runaway, CITED §3).
- **Frames:** K ~ U{12..36} per plane, as arm L. N=60 at test is inference-only, as it is today.
- **Unroll:** K_it = 3 iterations, ENS detach between them. Full SVoRT backprop is impossible: one pass already takes 37.9 GB at 36 frames/plane (CITED). Per step, draw j ~ U{0,1,2}. Run iterates < j under `no_grad` and iterate j with grad. Loss is today's `L.loss_fn` (vol L1 + 0.5 heart L1) on iterate j. That is a loss on every iterate in expectation.
- **Memory = one pass (unchanged).** Time ≈ (1 + 0.35·E[j]) ≈ 1.35× an L step. The no-grad forward ≈ 0.35 of a fwd+bwd step is UNVERIFIED.
- **Inference:** K_it = 3, and also try 5 (ENS runs more steps at inference). About 3–5 × 5 s per volume at N=60 (5 s CITED, brief).

## Decisive experiment
Fine-tune from L for 4k steps, two arms, same seed, data and steps:
- **I:** the feedback above.
- **Z:** identical K_it=3 unroll with fb ≡ 0. This is SVoRT's w/o-Vol / ENS's zero-field control. It has the same parameters, the same compute and the same extra training. It isolates the feedback, not the "more fine-tuning" effect.
- **Optional H:** the same feedback injected only into the DPT head on cached pass-0 tokens. It is cheap and answers "does it need the trunk's cross-frame attention?"

Pre-gates (< 2 GPU-h, MEASURED by the runner):
1. Unit test: iterate k = iterate 0 at init.
2. One-episode overfit at N=60. I must beat Z, or the feedback path is broken.

Cost: mean K=24 → 14.6 s/step at D=20 (CITED docs/138 §3) × 1.35 ≈ 20 s. 4k steps ≈ 22 h per arm. **≈ 45 L40S-h for I+Z**, run in parallel (~1 day wall). Eval is 30 stratified val subjects, then 40 af60/hrv60 test bundles at N=60 (and N=24).

- **GO** if all of these hold:
  - I − Z ≥ **+0.5 dB** heart PSNR at N=60, paired, in ≥ 70 % of subjects.
  - |dEF| no worse than +0.2 pp, slope 1 ± 0.05, VTC NMAE and holes not worse.
  - Iterates improve monotonically (it1 < it2 < it3).
- **NO-GO** if I − Z < +0.2 dB, or EF worsens.

+0.5 dB is SVoRT-sized and only ~6 % of the 8 dB oracle gap.

## Strongest argument against my position
A single pass already has the capacity to select. The Δ=0 vote overfit one N=60 episode to **42.7 dB vs oracle 45.2** (CITED docs/138 §3). The shortfall is therefore generalisation, not a missing fixed-point solver, and a second pass adds compute, not information.

Unlike SVoRT, ŷ ≠ y even at the truth. About 95 % of frames are legitimately at another cardiac or breathing state (CITED docs/139). If c is already near-hard, V₀ is roughly the winning frames, so ŷ − y mostly restates the c the network already has. The likely failure is that I learns to ignore fb and I ≈ Z. That is exactly what the Z control detects, which is why the run is worth ~45 GPU-h rather than more debate.
