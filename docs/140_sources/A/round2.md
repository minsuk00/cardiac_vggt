# A, round 2 (converged)

## 1. Contract rule
**Admissible:** a residual feature that is a smooth, symmetric (permutation-invariant) function of the frames
{I_f, Δ_f, c_f} and the current estimate V_k. It must produce a value per frame-pixel or per voxel, it goes into the
same uniform path for every frame, and it never emits a frame identity, a phase/time estimate, or a frame subset.

**Not admissible:** any discrete choice of frames that routes what gets used, whether argmin or top-K, per plane
or per voxel. C's plane-argmin and the brief's (c) both fail.

Applied to my residual:
- The per-voxel min value `min_f |V−I_f|`, used only as an input feature, outputs no identity. It is the hard
  limit of the soft spread. It is borderline, so I replace it with the soft form `Σ w_f e_f / Σ w_f` (weights = the
  vote's own softmax(c)) plus a softmin at a fixed global temperature.
- Reweighting `c' = c − λ r_f²` is admissible. It is the same kind of soft match that the accepted c already does:
  S's log-c spread is 8 (CITED docs/138 §5), so c is already near-hard.
- Concession: my winning τ = 0.002 loop was close to hard snapping. Under this rule the temperature must be fixed
  globally on val, never per subject.

## 2. Order of experiments

| step | experiment | cost | decisive? |
|---|---|---|---|
| — | D: GT-free R/C2 blend | CPU, free | Only for intensity correctors. It measures decode content, so it is irrelevant to a c-update corrector. Run it in parallel, but it gates nothing. |
| — | A: untrained loop on 40+ subjects | CPU, hours | **Superseded by B/C.** It uses Δ=0 and cannot see c, so it cannot answer the open question. I withdraw it as the gate. |
| **1st** | **B/C: one eval job dumping c, Δ, w (N = 24, 60; 40 test bundles + val for λ)** | ≈ one vote_full task set (needs user approval for sbatch) | **Most decisive per cost.** It is the only test of whether the residual adds information *beyond c*. |
| 2nd, only if B/C passes | E: trained corrector vs a zero-residual control | dump + training | The definitive test. The zero-residual control is the right isolation (I adopt it), but the cost is wasted if B/C shows c already holds the information. |

B/C thresholds (N = 24 and 60; N = 12 excluded, since all five of us agree it is information-limited):
- **(i) Information beyond c:** adding −r_f to c for the oracle "right state" label must raise AUC by ≥ 0.05 →
  GO. Below 0.02 → NO-GO; stop.
- **(ii) Gain from a fixed rule:** one step of `c' = c − λ r_f²`, with λ fixed on val. Required: ≥ +0.3 dB heart
  PSNR, paired, in ≥ 70 % of subjects, and |dEF| not worse and heart holes not up. Otherwise NO-GO.
- Then E's go threshold, compared against the zero-residual control: ≥ +0.3 dB at N = 60 or 24, and |dEF| ≥ 0.3 pp
  lower.

## 3. Final verdict
**Viable with changes, low prior:** at most a confidence-only corrector for the long-N (≥ 24) vote, gated on B/C
first.

**What changed from round 1:**
- I narrowed it from (δc, δΔ) to δc only. A Δ update now enters only if the c-only version passes.
- I dropped ENS-proper claims and my own loop as evidence. The best of us measured −2 to −4 % MAE at N = 60 (A, E).
- E found that no residual predicts |dEF| (|ρ| ≤ 0.33, n = 25, CITED E). That lowers the prior on the primary metric.
- D's observation that a weighted re-splat of the frame residual collapses to a high-pass of u (derived, not
  checked) means the signal must be kept per frame, not pooled.
