# E (empiricist) — position, debate 2

## Verdict: MAYBE — worth ONE staged, frozen-trunk experiment (~45 GPU-h), not a full build.
Headroom exists at N=60: model 30.0 dB vs oracle real-pixel weights 38.45 (Δ=0) / 39.52 (true shift) on the
stratified 30 (CITED docs/138 §3). The gap is selection (c), not placement (~1 dB). Nothing in the repos tests a
TRAINED feedback loop, so the prior is weak either way.

## Existing evidence and how strong it is
- SVoRT Table 1 (CITED): K=1→3 volume PSNR 22.57→23.32 (+0.75), w/o Vol 22.89 (feedback worth +0.43 at K=3).
  Moderate: static object, and K=1 is NOT parameter-matched (separate weights per iteration).
- docs/134 2-pass −0.94 dB (19/20 worse) (CITED): untrained re-anchoring. Not evidence about a trained loop.
- docs/139 debate 1 (CITED): residuals localise error (AUC 0.73–0.85), pointwise ridge corrector −1.9 % MAE at
  N=60. Weak positive prior (untrained / pointwise).
- docs/138 §5.1 (CITED): at N=60 arms converge to ~29–30 dB whether Δ is free, rigid, fetched or zero; S−R
  gap ≤ 0.5 dB. Says the bottleneck is the c ranking. Learned c sharpening tracked +1.7–2.4 dB jumps. Mild
  support: better c is where gains are.
- Untested crux: does the trunk's single pass already know what the splat produced? It never observes the
  splat (softmax over frames + Δ). Feedback adds exactly that rendered consequence; nothing measured it.

## Iterative design tested (cheapest form)
Frozen arm L (trunk + DPT head) → Δ₀, c₀, V₀. Light corrector G (shared over frames, ~1–2 M params,
128² per frame): input per frame f = [I_f, ŷ_f = V_k(p+Δ_k,f), I_f−ŷ_f, c_k, Δ_k] + a per-plane DeepSets
pool (mean over the plane's frames of G's hidden map, re-broadcast) → δc, δΔ (last conv zero-init ⇒ T=0 ≡ L).
c_{k+1}=c_k+δc, Δ_{k+1}=Δ_k+0.1·δΔ, re-splat real pixels. Permutation-invariant, one path for every frame, no
top-K; ŷ carries the target phase (V_k is a target-phase volume), so G needs no trunk features to tell phase.
Trunk-level feedback (ŷ as an extra image channel through the trunk) only after this passes: 3 full passes at
K=36 is ~67 s/step (22.4 s/pass CITED §3) ⇒ ~560 GPU-h for 30k steps — not a first experiment.

## Training recipe
Init L/30k. N ~ U{24..60} consecutive windows per plane (reference plane = window at target), all 60 frames at
eval. Trunk + head under no_grad (eval cost ~5 s/volume at N=60, CITED §8); G trained end-to-end through T
iterations (G is small, full backprop affordable; SVoRT style), loss = vol L1 + 0.5 heart L1 on every iterate.
lr 1e-4, 4k steps, seed 0. Per step ≈ 5 s trunk + T × splat-with-grad of ~1200 frames (UNVERIFIED, 1–2 s) ⇒
~8–11 s/step ⇒ ~9–12 GPU-h per arm (UNVERIFIED). First run a 1-h mem/time probe (as `mem_vote.py`).

## Decisive experiment (arms differ only in T and feedback; same G, steps, data, seed)
| arm | T | feedback ŷ | purpose |
|---|---|---|---|
| Z1 | 1 | zeroed | extra training + capacity control (≡ "deeper head", K=1 matched params) |
| F1 | 1 | V₀ re-sliced | does feedback help at all |
| F3 | 3 (eval 3 and 5) | V_k re-sliced | does iterating help |
| Z3 | 3 | zeroed | matched compute, no feedback (SVoRT "w/o Vol", ENS zero-field) |
| O1 | 1 | V_gt re-sliced | DIAGNOSTIC ceiling, not deployable |

Stage 0 (O1 + Z1, 2k steps, ~10 GPU-h): if O1 − Z1 < +1.0 dB at N=60, G cannot use even perfect feedback ⇒
the light corrector is too weak; stop and report "inconclusive for trunk-level feedback" (not NO).
Stage 1 (F1, F3, Z3, 4k steps, ~30 GPU-h). Eval on the 40 af60/hrv60 test bundles, every frame a target,
N=60, EF/VTC via nnU-Net (~5 GPU-h). Unit = subject, paired Wilcoxon, n=20.

- **GO (build trunk-level iteration)** iff F3 − max(Z1, Z3) ≥ +0.3 dB heart PSNR (p<0.05, ≥14/20), F3 ≥ F1 +
  0.1 dB, |dEF| and VTC NMAE not worse than Z1 by > 0.2 pp / 0.2 %, heart holes 0. Then confirm on all 360
  bundles: |dEF| −0.3 pp, paired p<0.01 (L−R 0.17 pp was p=0.10, so 0.3 pp is resolvable there).
- **NO-GO** iff F3 − max(Z1,Z3) < +0.1 dB, or the gain appears only in Z3 too (it was capacity, not feedback).
- Between: feedback-only (F1) result reported; no iteration claim.
0.3 dB = 2× the val noise in docs/134 (~0.15 dB).

Total ≈ 1 (probe) + 10 + 30 + 5 ≈ 46 GPU-h on spgpu2 (UNVERIFIED until the probe).

## Strongest argument against my position
The trunk already runs 24 blocks of all-frame latent self-attention — an implicit iteration. A light
corrector reading ŷ is learned template matching against its own estimate; at N=60 it may simply re-learn c
(F1 ≈ Z1), and if V₀ is wrong where it matters (end-systole, basal edge plane z7, CITED §5.1) ŷ reinforces
the error rather than revealing it. And a NO from a frozen-trunk light corrector does not rule out
trunk-level feedback, so the cheap test can only say GO or "inconclusive" for the expensive design — O1
exists to tell those apart.

**TL;DR:** Maybe. Run a frozen-L, light-corrector test with matched zero-feedback controls and an oracle-feedback
ceiling (~46 GPU-h); build trunk-level iteration only if real feedback beats matched no-feedback by ≥ 0.3 dB at
N=60 with EF not worse.
