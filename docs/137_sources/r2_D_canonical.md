# D — round 2 ("frames are observations; the decode is one more")

## 1. Objections
- **A.** Its weighted splat, Σe^c·I/Σe^c, *is* my Σπy/Σπ. So A is D without the prior. A's own probe shows the cost of leaving the prior out: oracle weights on 12 consecutive frames give **24.88 dB**. That is below CardioStitch (25.1) and below latent fusion at N=8–12 (26.4). A also tested on only 10 bundles, without M&Ms or CMRx25.
- **B.** Its own control finds that offset search buys 2.7 dB even against the *wrong* anatomy, and its patches are picked by min-L2 to GT. So 42.8 dB is a leaky bound. The ±1-plane window is hand-set. At N=12 its ceiling (27–29) only ties latent fusion, and there is no fallback.
- **C.** E §0 measures latent fusion at 29.12 dB, which is about a σ2px-blurred GT (28.73). Real HF adds +5.1 dB when selection is right. C's skip fix (a) was validated only by gtae, where the inputs *are* GT. Granted to C: real-pixel blends import breathing (dc_probe: 0.87× residual, −0.52 Spearman with error).
- **E (N2).**
  - The LF/HF split caps the ceiling. With a *perfect* LP(GT) guide it reaches 33.85 dB, against **36.86** for whole-band oracle real pixels (A, τ=0.25).
  - The wall position that EF reads is low-frequency, so it would still be generated.
  - σ=2 px is an arbitrary knob.

## 2. Concessions and design changes
- **Bimodality (E) is right for a flat Gaussian mean.** The fix is a *peaked* weight. A measured what flatness costs: τ=4 gives 33.27, equal weights 26.6, τ=0.25 gives 36.86. Changes:
  - Main loss becomes plain L1 on V.
  - NLL is demoted to optional calibration.
  - The log-precision scale stays learned, with no hand-set temperature.
- **Closed-form comparison fails (E §0: loses on 37–40/40 subjects).** My cosine F0 may fail the same way, so λ must be a learned head.
- **Δ hurts good frames.** On right-phase frames, placing directly scores 36.17 and the model scores 31.15; oracle breathing placement is worth only 1.6 dB. So Δ starts at identity, is bounded, and is off in the first test.
- **"Canonical" means the target-phase volume only.** No template, no transport (transport measured ≤1.4 dB).
- **Data-consistency maps need a breathing-r search (C).**

## 3. Convergence
All five now share the same core:
- one shared per-frame head on the reference-aware post-READ trunk tokens;
- a set-sum over real pixels: no K, permutation-invariant, gating-free;
- weight sharpness as the lever.

The crux is identical for everyone: **do post-READ tokens rank frames?** A's, B's and E's probes and my F0 all test exactly this.

The one remaining split is the fill where no frame is right:
- A/B: none;
- C: decode everything;
- E: decode low frequencies;
- D: **the decode votes like a frame**, with its own learned weight π₀.

D contains the others as π₀=0, π₀→∞ and a band split. It is the only one that learns the real/generated boundary per voxel.

## 4. Revised design and decisive experiment
***"Every frame, and the decoded volume, votes for each voxel with a learned unnormalised weight from one shared head on the reference-aware trunk tokens; the real-share Σπ_f/(π₀+Σπ_f) is the provenance."***

**Gate (no training, eval only).** Fit a linear probe from frozen post-READ tokens to the oracle score. If the Spearman ≈ 0, every real-pixel design needs trunk fine-tuning, and C wins by default.

**One head-only run that discriminates A/C/D/E.**
- Setup:
  - frozen seq-224 trunk and decoder (G = 29.12);
  - a linear head producing log π_f and log π₀;
  - identity placement, L1 loss, N drawn log-uniform from 1…60;
  - V = (π₀G + Σπ_f I_f)/(π₀+Σπ_f).
- Arms, all from the same run, scored on 40 af60/hrv60 bundles at N=8 and 60:

| arm | stands for |
|---|---|
| full formula | D |
| π₀≡0 | A/B |
| HF-only | E |
| G | C |

- Rules, fixed in advance:
  - **D adopted** if full ≥ G+0.5 dB on ≥30/40 subjects at N=60, and ≥ G−0.2 at N=8.
  - **A/B refuted** if π₀≡0 loses >1 dB at N=8.
  - **E's split dropped** if full ≥ HF-only.
  - **C's claim holds** if mean real-share in dynamic voxels is <0.5.
