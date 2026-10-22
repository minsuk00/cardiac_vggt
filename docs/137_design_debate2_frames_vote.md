# 137 — Design debate 2 (gating-free): every frame votes with real pixels, the decode is one more voter

> **TL;DR & takeaway** (2026-10-16; 5 agents × 2 rounds; premises enforced; supersedes the void §4 of docs/136)
> - **Premises (binding):** gating-free (only image + z + the target-phase reference; no phase/breath/order, no
>   selection stage), any N (no K, permutation invariant), one uniform path for every frame, simple.
> - **Converged design (one sentence):** *the latent-fusion trunk reads all frames; one shared head gives every
>   frame's pixels a learned weight (and a small bounded displacement, zero at init); the target volume is the
>   weighted vote of all real pixels plus the latent-fusion decode as one extra voter; the per-voxel share of real
>   pixels is the provenance / "how much is generated" map.*
> - **How it differs from the writer (docs/134):** no selector, no top-16, no anchor-through-CardioStitch vs cheap
>   branch for the rest — every frame uses the same head; scores come from trunk tokens that have READ the shared
>   latent and the reference (the writer scored frozen frame-alone tokens and could not find good frames: −0.39 vs
>   +2.01 dB); generation is explicit (the decode voter) and measured per voxel instead of absent.
> - **Evidence (CPU probes by the debaters on saved af60/hrv60 / val volumes; NOT re-verified by me):**
>   - latent-fusion decode ≈ GT blurred at σ ≈ 2 px (29.12 vs 28.73 dB) — it lacks high-frequency detail;
>   - real frames hold that detail: oracle weighted splat of ALL 60 frames with sharp weights 36.86 dB (10
>     bundles, beats hard top-4 36.21 → no K needed; soft weights 33.27; noisy scores σ=4 → 32.2); with a perfect
>     low-pass guide, real high-frequencies chosen by agreement → 33.85 (N=60) / 30.73 (N=8);
>   - a HAND-SET agreement rule with the actual decode as guide LOSES (−0.3 to −2.3 dB, 37–40/40 subjects) → the
>     weights must be learned;
>   - short windows: oracle real pixels at 12 consecutive frames 24.88 dB < latent fusion 26.3–26.6 → the decode
>     voter is necessary there;
>   - CardioStitch's learned Δ costs ~5 dB on correct frames (36.17 placed directly vs 31.15 through the model) →
>     displacement must start at identity and stay small;
>   - writer outputs reproduce the acquired breathed frames better than GT does (residual 0.87× GT's) → real
>     pixels can import breathing; selection must reject breathed frames.
> - **The one untested crux (all five agree):** can the trunk's post-read frame tokens RANK frames (right phase,
>   at rest) for a given reference?
> - **Decisive experiment:** (0) no training, ~1 h: frozen seq-224 trunk, one forward pass on the 40 test bundles;
>   score each frame by token-to-plane-latent similarity (and a linear probe on frozen tokens vs the oracle frame
>   label); AUC for "right phase & at rest"; plug scores into the existing CPU splat → dB. **Kill all real-pixel
>   designs if AUC < 0.7 or the vote does not beat the decode (29.12 dB).** (1) If it passes: one head-only run
>   (trunk frozen) comparing real-pixels-only vs real-pixels + decode voter vs the trunk decode at N = 8 and 60.
>   Adopt if N=60 ≥ 30.0 dB and N=8 ≥ the decode (26.4).

## Positions and how they moved (papers: `docs/137_sources/r{1,2}_*.md`, probes `*.py` there)

| debater | round 1 | round 2 |
|---|---|---|
| A every frame votes | DPT head per frame → Δ + log-confidence, weighted splat of all frames | concedes short windows + Δ init; adds the decode as a voter |
| B latent fetches pixels | per output pixel softmax over real pixels of plane ±1, backward offset; oracle fetch ceiling 42.8 dB (N=60, leaky: patches chosen by GT distance; offset alone buys +2.7 dB even vs wrong anatomy) | concedes A≈B; adds decode G as one softmax option, weight on G = generated map |
| C decode honestly | keep decode + raw-pixel skip + gradient loss + trust maps; probe: writer imports breathing | concedes the decode is ~2 px-blurred GT; adopts decode-low + real-high with a "none" option |
| D canonical heart | precision-weighted fusion V = (π₀μ₀ + Σ λ y)/Π with decode prior; real share ρ, σ = 1/√Π | concedes weights must be peaked; Δ at identity |
| E red team | hand-set guide merge loses; proposes decode-then-explain (N2) | adopts D's formula + per-frame placement |

Residual disagreements: softmax-normalised weights (A/B) vs unnormalised precisions (D: total evidence grows with
N but wrong frames can swamp at N=190); whole-band real pixels (A/B/D, ceiling 36.9) vs real high-frequencies only
(C/E, ceiling 33.9, a hand-set cutoff); forward splat (A/D) vs backward fetch (B). These are settled by the head-only
run, not by argument.

## Status
Nothing run on GPU. Decisions for the user: run step (0)? (forward pass of an existing checkpoint, local GPU.)
