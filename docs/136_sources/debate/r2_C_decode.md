# C, round 2: rebuttal and revision

## New measurement (CPU, saved volumes, `scratchpad/sharp2.py`)
I compared latent fusion (trunkall) with the writer on the same 479 volumes, per cohort.
- Δ is latent fusion minus writer. "low" = a Gaussian σ=2 px low band, which measures anatomy rather than texture.
- Overall, latent fusion wins 148 of 479 volumes.
- **CMRx2024:** Δ = −2.7 to −3.0 dB, low band −2.5 to −2.7.
- **CMRx2023:** Δ = −1.5 to −1.9 dB.
- **M&Ms:** Δ = −0.4 to −0.6 dB overall, but the **low band is +1.0 / +1.5 dB in latent fusion's favour**.
- **ACDC and CMRx2025:** the low band is about tied (−0.47 to +0.14).

Interpretation (hypothesis): the writer is best where gating works. Latent fusion places anatomy better where the selector or writer gating is weakest: M&Ms is the writer's documented weak cohort (docs/134), and is −4.1 dB from the oracle pick (from B's paper). CMRx2024 is a separate, unexplained failure of latent fusion. Note that its 30-subject val subset contains 0 CMRx2024 subjects, so val never showed it.

## 1. The strongest objection to each position
- **A (compress first).** Compression is irreversible, and A's own selector is the weak link.
  - The writer loses about 1.4 dB to anchor choice, oracle-anchored vs selector-anchored (E §1).
  - The selector's phase error is still 1.26–1.54 bins.
  - A's EF hedge (a cycle token) protects an effect that does not exist: latent fusion vs writer EF is p = 0.29 (my round-1 test).
- **B (GateSplat with entmax).** B needs a learned phase gate (p_f). docs/134 §6.5, which B cites, shows the writer could *use* good candidates but not *find* them (−0.39 vs +2.01 dB).
  - At realistic short windows, picking caps below synthesis. With consecutive windows, the best real frame in each plane's window is 22.29 dB (N=6) and 23.13 (N=12). Latent fusion reaches 25.42 and 26.36.
  - "Exact zeros" also give exact holes wherever the right frame is absent.
- **D (physics gather + residual EM).** D's main claimed gain is placing breathed frames at their true z. docs/134 §1 measured perfect placement at 25.84 dB, which is *below* the model's 26.53 (the model wins 30/40), and the model's breathing EPE is already 0.90 mm. So placement has nothing left to give. The remaining risk is the EM lock-in D itself names: the residual is computed against V⁰, which has the appearance wall built in.
- **E (supervised gater, then native splat).** This is the strongest position. But its headline premise, that "learned models lose 5–7 dB in writing", compares the *oracle* top-4 (37.38, true positions plus true breathing) with *learned* gating.
  - E's own arm A tests the realistic case.
  - E concedes that the sim makes a copy equal the GT, so the sim cannot rank pick against synthesise.
  - E's gater is trained with sim t and r labels. Its transfer to real AF and to breathing drift is untested.

## 2. What I concede, and how my design changes
- **Concession 1: default output = real pixels with provenance.** The writer's lead is 80% high-frequency (+2.2 vs +0.5 dB), and its sharpness is 0.85 vs 0.75. The 64² bottleneck and the L1 median make a free decoder blurry by construction.
- **Concession 2: the EF advantage of decoding is not established.** EF p = 0.29; VTC NMAE is 5.88 vs 5.51% in the writer's favour, also not significant.
- **Concession 3: compute target-independent per-frame encodings once per scan, and gather backward (query) rather than splat forward.** GaLA's backward query has no holes. The user's lead, arXiv 2604.02870 ("backward token warping beats forward pixel warping"), which I know from the coordinator's description and have not read, points the same way.

**Revised design.** The latent-fusion trunk is kept for two jobs, and it no longer paints the default output.
1. **Scorer/gater.** It produces per-frame, per-patch weights and a rigid offset from the shared per-plane latent, over all N frames, with no selector.
2. **Flagged filler.** Its decoded image is used only where real-pixel coverage or agreement is low. The output reports a "% synthesised" map.

The output is my round-1 decode-to-blend, Σ w·I(x+u) + bounded ρ, rendered at native 256 by backward gather.

## 3. Where all five converge
1. The default output is a convex blend of acquired pixels at native 256, with per-voxel provenance.
2. Gating (phase and breathing selection) is the bottleneck. Warps add little. Placement is solved (EPE 0.90 mm).
3. Encode once per scan; each of the 12 phases is a cheap readout.
4. Generated content is allowed only as a labelled fallback.
5. The sim flatters picking. MIITT paired RT/gated EF/VTC is the real arbiter.
6. No GAN or perceptual losses.

The remaining disagreement is about **who gates**:
- the selector (A, B, E's arm A);
- a supervised gater (E);
- physics residuals (D);
- an end-to-end set model over all N (latent fusion as gater, my position).

## 4. Revised recommendation and the decisive cheap experiment
**Recommendation.** Build a gate-then-splat output (shared by B and E). Pick the gater empirically. Keep latent fusion as the fallback filler, because the per-cohort complementarity above shows it is right where gating fails.

**Decisive experiment (no training, existing checkpoints, ~1–2 GPU-h).** Run E's arm A, which pairs the selector phase score with the writer's rest score and splats untrained at native 256, on the 40 af60/hrv60 bundles. Add two arms:
- **A-LF:** the same splat, with per-frame weights taken from the *latent-fusion trunk's* write-attention mass. This uses `trunk224seq_s10000` at N=60, attention averaged over heads and blocks per frame.
- **Oracle-fill:** per plane, the better of arm A and latent fusion by the provenance criterion max_f w_f < τ, with τ fixed on val.

Report all three arms at N=60 and at the N=8 consecutive window, with heart PSNR, the low/high split, and per-cohort results.

**Discrimination rules:**
- **Gating alone suffices:** A ≥ 30.0 at N=60. If A also stays above latent fusion's trunk8 (26.28 / 26.59) at N=8, my "synthesis matters at short windows" claim is falsified.
- **End-to-end gating is better:** A-LF > A. Then the latent-fusion trunk earns its place as the gater.
- **The hybrid is the design:** oracle-fill beats both on M&Ms without losing on CMRx2024.
