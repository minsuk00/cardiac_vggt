# D — Round 2 (training/systems)

## 1. Contract rule
**Rule:**
- Allowed: frames may be *pooled* by any symmetric statistic — min, mean, softmax, Σw·r² — into a feature.
- Not allowed:
  - Any frame's contribution to V depending *discontinuously* on a ranking of frames (argmin, top-1, plane-best).
  - Any frame receiving a phase or breathing label.

**How the candidates fall:**
- Per-voxel min_f |V − I_f| used as an **input feature**: allowed. It is permutation-invariant, every frame takes one path, and nothing is selected.
- Plane-argmin (C's "(c-ish)", E's best-match) and the TTOP step u ← B_match: **not allowed**. They are a hard selection, i.e. top-1. That breaks premise 2 and acts as a de-facto self-gate (premise 1).
- A's loop, w = exp(−e/τ): allowed only if τ is fixed on val and kept away from 0. As τ → 0 it becomes argmin. A's best τ = 0.002 "snaps to the single closest frame" (CITED, A/position.md), so it sits on the wrong side.

**Preferred form:** C's soft Σw·r_f² with the model's own w. That is the same soft matching c already performs.

## 2. Which experiment first
Ordered by cost; decisiveness noted for each.

1. **D — best GT-free R/C2 blend.** CPU, minutes. *Low decisiveness*: it only bounds residual (e). (e) is generative, and E measured that it adds nothing correctable at N=12. Run it only as a side reference.
2. **A — untrained loop on 40+ subjects.** CPU, hours. Superseded by #3: it uses Δ=0 and no c, so it cannot answer the open question.
3. **B/C — run first.** This is one eval pass of frozen R/L with **no training**, about 40 test subjects × N ∈ {12, 60} × 10 targets. At ~6.4 s/volume at N=60 (CITED, docs/138 §6 idle-L40S probe), that is under 1 GPU-h. It is the *only* test of the crux everyone flagged: does the residual add information beyond the learned c?
   - **Compute the statistics in-process; do not dump c/Δ/w.** At N=60, D=21 they are about 1260 × 256² × 4 channels in fp16 ≈ 0.66 GB per volume (UNVERIFIED arithmetic).
   - The script goes in `tools/`, not `evaluation/`.
   - **GO requires both:**
     - Learned c plus the residual gains ≥ 0.05 AUC over c alone for the oracle "right phase & rest" label (CV logistic).
     - A one-step c' = c − λ·r_f², with λ fixed on val, gives ≥ +0.3 dB heart PSNR in ≥ 70 % of subjects at N=60, or |dEF| −0.5 pp, with holes not up.
   - **NO-GO:** ΔAUC < 0.02 **or** < +0.1 dB.
4. **E — trained corrector vs a zero-residual control.** This is the most decisive test of the spatial-CNN argument and also the most expensive.
   - Cost: the predictor's no_grad passes dominate. A banked version needs about 7–24 GPU-h. A per-frame (c, Δ) corrector needs online passes, about 80 h for 30k steps (UNVERIFIED, from my round 1).
   - Run it only if #3 passes. If #3 lands in the grey zone (0.02–0.05 AUC), run a 5k-step version.
   - **GO:** ≥ +0.3 dB over the control at N ≥ 24 with |dEF| not worse. Drop E's N=12 gate: all five debaters agree N≤12 is information-limited.

## 3. Verdict
**Viable-with-changes, low prior.**
- Scope: a per-frame confidence-reweighting corrector, for the long-N vote only.
- Gate: decided by the single B/C eval pass. Do not train before that pass.

**Did round 1 change it? Yes.** In round 1 I picked (e) |C2 − u|. A, C and E then measured frame residuals carrying information beyond edges and motion: partial ρ 0.28–0.55, AUC up to 0.83. E found that (e) is uncorrectable at N=12, and my own blend probe showed a fixed α already captures (e)'s value. So I now drop (e) and the intensity-update variant C-int, and keep only C-rw (δc, with δΔ capped).

E's ridge result tempers this: the residual buys only −1.9 % MAE at N=60 (CITED, E/position.md). That is why the prior stays low.
