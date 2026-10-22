# Debater B (skeptic): iterative all-frames CardioStitch

**Verdict: MAYBE. Worth one cheap test with controls, ~20–25 L40S GPU-h. Do not build a trunk-in-the-loop version first.** I expect most of any gain to come from added compute, not from the feedback. But one information channel is real and untested, so the test is justified.

## Why skepticism is warranted (not the debate-1 arguments)

1. **SVoRT's evidence is weaker than "iteration = +0.75 dB".** In Table 1 (CITED), K=3 uses three separately weighted SVTs, so it has about 3× the parameters of K=1. Its "w/o Vol" row (still K=3, no volume fed back) scores 22.89 dB against 22.57 for K=1. So about 0.32 of the 0.75 dB is iteration/parameters without feedback; only about 0.43 dB and 0.74 mm come from the fed-back volume. K=2 gives +0.07 dB, within the 1.2–1.5 dB std. Also, SVoRT's K=1 sees no volume at all (x₀=0). Ours already builds a joint 3-D latent over all frames in one pass, so our K=1 is closer to SVoRT's middle iterations than to its K=1.
2. **Static object vs heart.** In SVoRT the simulated slice equals the real slice (ŷ≈y) at the true pose, so ŷ−y measures error. Here ~95 % of frames are legitimately at another state (CITED docs/139). The net must learn to separate "differs because of phase" from "differs because my estimate is wrong". It can only do that by comparing against the target state, which it already gets from the reference. If it reads that well, it could set c correctly in pass 1.
3. **The oracle gap is a per-frame scoring gap, not a missing-interaction gap.** The oracle weights e^s that reach 35.7–38.5 dB are scored per frame, each frame independently (CITED docs/138 §2/§3, docs/134 score). So closing the gap does not require cross-frame competition. It requires a better per-frame "is this frame at the target state" score. Feedback helps only insofar as V_k at plane z is a better template of the target state than reference + latent. That is plausible off the mid plane, but it is a template-propagation hypothesis to test, not a given.
4. **Self-confirmation is built in.** V_k is the e^c-weighted mean of the frames, so the frames that dominate V_k have the smallest residual mechanically. If c is near-hard (UNVERIFIED: c was never saved, docs/139), the residual mostly says "you were chosen". A phase error at plane z then attracts more frames from the same wrong phase. For EF: the bias is already negative (−1.4/−1.8 pp, CITED §8), consistent with an under-contracted ES. Frames near ES are few, so a self-confirming loop would pull ES toward the more numerous near-ES frames and could *worsen* the EF bias (hypothesis).
5. **What a second pass can add that a deeper single pass cannot.** Only the output of the non-learned splat: V_k at 1.4 mm with Δ applied. The latent is 16×16 tokens per plane at 224 px (MEASURED from the `latent/trunk_g.py` P/gs setup: 358.4 mm / 16 ≈ 22 mm per token). The trunk never sees the fine-scale result of its own Δ/c. This is the one real argument for iteration. It argues for a **light pixel-level corrector**, not for re-running the trunk.

## Design (if tested)

- **Feedback:** per frame f, the **leave-one-out** volume V_{k,−f} = (A_k − w_f I_f)/(W_k − w_f), sampled at the frame's current position p+Δ_f. This is cheap from the accumulators, and it removes the trivial self-match in point 4. It is concatenated with I_f, c_k, Δ_k, and the coverage of V_{k,−f}. It follows the docs/139 pool-don't-route rule: a continuous field, no ranking.
- **Updated:** δc first, δΔ second (c carries the result; Δ=0 is within 0.5 dB at N=60, CITED §7). Intensities are never edited, so provenance is kept.
- **Network:** frozen L trunk + head; a small shared 2-D CNN corrector at 256² with a zero-initialised last layer, so K=1 is exactly the current model. Same weights for every iteration (ENS); detach between steps; L1 + heart-L1 on every iterate; train K=3, evaluate K=3 and K=5.
- **Training data:** full planes at random N ∈ U{24..60}. The vote needs all of a plane's frames, but the trunk runs forward only, so memory is fine.
- **Cost (UNVERIFIED estimate):** frozen forward ≈5 s at N=60 (CITED §8 inference), corrector ×3 ≈1–2 s → ~7 s/step. 3k steps ≈ 6 GPU-h per arm.

## Decisive experiment: 3 arms + 1 diagnostic, same steps, same corrector parameter count

- **A:** K=3 with LOO feedback.
- **B:** K=3 with feedback zeroed (SVoRT "w/o Vol" / ENS zero-field): the same compute, isolating the feedback content.
- **C:** K=1 with the corrector stacked 3× deep and no feedback: the same parameters and FLOPs, isolating "deeper head".
- **D (diagnostic):** K=3 with *inclusive* (non-LOO) feedback, to measure self-confirmation directly.

Evaluation: the 40 af60/hrv60 bundles at N ∈ {24, 60}, paired per bundle.

**GO** requires all of:
- A − max(B, C) ≥ +0.3 dB heart PSNR, with A ahead in ≥ 70 % of bundles;
- |dEF| not worse by > 0.2 pp;
- slope within 0.95–1.05;
- EF bias not more negative;
- holes not up;
- K=5 at inference ≥ K=3 (no drift).

**NO-GO** if A − max(B, C) < +0.15 dB, or if A beats L but ties B or C. That pattern means "more compute", not iteration.

If D > A, the gain is self-confirmation and must be audited for EF. Total ≈ 4×6 GPU-h of training + ~2 GPU-h eval ≈ **20–26 GPU-h**.

## Strongest argument against my position

The gap to the oracle is 5–8 dB (CITED §2/§3), and the trunk structurally lacks pixel-level knowledge of its own splat at 22 mm per latent token. SVoRT's own control shows the fed-back content (not just depth) carries ~0.4 dB on a much easier problem. A frozen-trunk corrector may *underestimate* iteration: if the decisive information is "re-read the reference in light of V_k", only a trunk-in-the-loop pass can use it. A NO-GO here would therefore rule out the light corrector, not iteration in general. The trunk-in-the-loop arm (≈3× the 22 s/step, CITED §3) would remain open, at about 3–4× this experiment's cost.
