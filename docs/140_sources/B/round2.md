# B, round 2: converged answer

## 1. Contract rule
**Allowed:** a symmetric pooling over frames, such as min, mean, softmin or Σw·r², used as an INPUT FEATURE to the one learned confidence/Δ path. It returns a map and assigns no frame an identity, so it is the same kind of soft matching that c already performs.

**Forbidden:** any operation that outputs an index (argmin frame, best-matching phase, a hard snap to the nearest frame), or that sets frame weights by a hand-written rule outside the learned head.

Applied to the round-1 proposals:
- The per-voxel min_f |V − I_f| (A, C) is OK as a feature.
- C's plane-argmin and (c) are gating.
- A's untrained loop, w = exp(−e/τ), with τ sharp enough to approach a hard min, is a hand-written gate. It is admissible as a **diagnostic only**, never as the shipped method (premises 1 and 5).

## 2. Which experiment first

| exp | cost | decisive for the real-pixel corrector? |
|---|---|---|
| D: GT-free R/C2 blend | CPU, free | Low. It measures decode content, not reweighting. Run it as a side baseline. |
| A: untrained loop, 40+ subjects | CPU, cheap | Medium. It uses Δ=0 and no c, so it cannot tell whether c already holds the signal. |
| **B/C: dump c, Δ, w, then AUC-over-c + one-step c' = c − λr²** | **one GPU eval, no training** | **High. It answers the one open question.** |
| E: trained corrector vs zero-residual control | training ×2 | Definitive, but only worth paying after B/C passes. |

**Run B/C first.** Setup: arm L/R on the 40 test bundles (λ chosen on val subjects only) at N = 12/24/60, saving per-frame c, Δ, w and the pooled Σw·r².

GO requires both:
- (i) the residual adds ≥ 0.05 AUC over c for the oracle "right phase & rest" label (cross-validated logistic), and partial ρ(Σw·r², |V−GT| given c-weighted spread) ≥ 0.30;
- (ii) the one-step c' gains ≥ +0.3 dB heart PSNR in ≥ 70 % of subjects at N ≥ 24, with |dEF| and holes not worse.

NO-GO if either holds:
- ΔAUC < 0.02;
- the gain is < 0.1 dB.

If GO, run E's zero-residual-controlled training (E's thresholds: +0.5 dB and −0.5 pp |dEF|).

Why B/C beats the alternatives:
- D derived (unchecked) that the residual weighted by the vote's own w is a high-pass of V, ≈ 0 by construction. If true, that is the strongest a-priori reason to expect NO-GO.
- The dump tests it directly for the price of one inference job.

## 3. Final verdict
**Not viable as ENS. One test remains: a long-N (≥ 24) learned confidence reweighting that must first pass the B/C gate. Prior: NO-GO.**

Did round 1 change my view? Partly.
- **Changed:** I had called the residual dead on the strength of my reference-plane probe (r = −0.09). Others MEASURED that frame-consistency residuals do localize error beyond motion and edges: partial ρ 0.28–0.55, AUC 0.73–0.85 (CITED: C table; E probe 1). So "no error information" was too strong.
- **Unchanged, and reinforced:** every measured correction is small.
  - −1.6 to −1.9 % MAE at N=60 and none or harmful at N=12 (CITED E probe 2);
  - −4 % MAE on 3 subjects with τ/β tuned on the same volumes (CITED A);
  - 2–3 % L1 from the best blend at N=60 (CITED D).
- No one has shown the residual carries information that c lacks.

**TL;DR:** Pooled residuals are acceptable as learned-head inputs; argmin and hand-written weighting rules are gating. Run the one-GPU c/Δ/w dump first (GO needs ≥ +0.05 AUC over c and ≥ +0.3 dB at N ≥ 24); my verdict stays not viable as ENS, softened from "no error signal" to "error is visible but probably already in c".
