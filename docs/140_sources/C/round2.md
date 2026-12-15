# C — Round 2 (converged)

## 1. Contract rule
**Rule: a residual is admissible iff it is a symmetric, pointwise reduction over ALL frames of a plane (min, mean, weighted variance, softmin), computed identically for every frame. No step may output a frame identity that is reused beyond the voxel or pixel where it was computed.**

- **Per-voxel min_f |V − I_f| (A, C) is admissible.** It is a pointwise symmetric pool and the temperature→0 limit of the vote's own per-pixel softmax over c. The contract already accepts that softmax (docs/138). No frame is labelled with a phase and nothing propagates.
- **Plane-argmin |V − I_f*| (C's and E's "c-ish") is not admissible.** It picks one frame per plane by matching the target, which is template self-gating (docs/35/136). That holds even though it scores best: in my probe at N60, partial ρ given motion was 0.43 vs 0.31 for per-voxel min (MEASURED). E measured a partial ρ of 0.55, but E's control was edge magnitude, not motion.
- **Preferred form: the softmin weighted by the vote's own w,** i.e. Σw·r² with r_f = I_f − V(p+Δ_f). It is contract-clean and uses no argmin.

## 2. Order (cost → decisiveness)
| exp | cost | decisive for the real-pixel corrector? |
|---|---|---|
| D blend R/C2 | CPU, minutes | No. It sets a bar only for intensity or decode correctors, which premise 4 disfavours. |
| A untrained loop, 40 subjects | CPU, ~1 h | Weak. Δ=0 and no learned c, so it cannot answer "beyond c". |
| **B/C dump c/Δ/w + 2 tests** | **1 GPU eval, ~2 GPU-h** (40 bundles × 10 targets × N∈{24,60}; UNVERIFIED estimate from the m60 sec_wall ≈ 19 s, CITED in R's psnr_summary) | **Yes.** It tests the crux nobody could: does r add information over the learned c? |
| E trained corrector vs zero-residual control | Training, tens of GPU-h | Most decisive, but only worth paying for if the B/C dump passes. |

**Run B/C first, at N=24 and N=60 only.** All five of us agree N≤12 is information-limited.
- **(i) Information beyond c.** Use the oracle label "right phase & at rest" (docs/138 §2). Fit a CV logistic regression on [c] vs [c, r_f, Σw·r²].
  - **GO** if AUC rises by ≥ 0.05.
  - **NO-GO** if it rises by < 0.02.
- **(ii) Actionable.** Apply one step c' = c − λ·r_f², with λ fit on val only.
  - **GO** if heart PSNR improves by ≥ +0.3 dB, paired, in ≥ 70 % of subjects at N=60.
  - Also required: |dEF| and VTC NMAE are not worse, and holes do not increase.

If both pass, run E's zero-residual-controlled training with C-rw outputs (δc, then δΔ). If either fails, stop ENS. A's loop is then subsumed: it is (ii) with real c.

## 3. Verdict
**Not viable unless the B/C gate passes. My prior is now NO-GO; at most a narrow long-N (N≥24) reweighting corrector.**

Round 1 moved me down from "viable-with-changes":
- E's correctability probes give −1.9 % MAE at N60 and nothing at N12, and no residual predicts |dEF| (MEASURED by E).
- A's gain came from a near-hard-min τ on 3 subjects.
- B's point stands: c already performs this soft matching. Localization (ρ 0.4–0.6) is now established. Correctability beyond c is not.

**TL;DR:** Per-voxel min or softmin over frames is admissible; plane-argmin is not. Run the one-GPU-eval c/Δ/w dump first and gate on ΔAUC ≥ 0.05 over c plus a one-step reweight of ≥ +0.3 dB at N=60. My prior is now NO-GO.
