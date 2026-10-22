# A, round 2: rebuttal ("every frame votes with its own pixels")

## 1. Strongest objection to each other position

**B (backward fetch from planes z−1..z+1).**
- B's design is A's family: the same trunk, the same shared DPT head, conf used as a logit. The differences are backward vs forward and a fixed neighbour window.
- **B's own control is the objection.** Offset search alone gains about 2.7 dB against the **wrong anatomy**: plane z+3 GT scores 21.06 → 23.80.
  - A learned per-pixel offset combined with a free choice of frame can assemble a convincing collage of real pixels that no scan imaged at that place.
  - That is hallucination made of real pixels, and it is harder to spot than blur.
- The "±1 plane" window is a hand-set choice of the kind the user objects to.
- The 42.8 dB ceiling picks each patch by GT-SSE, which is optimistic.
- **Where B is better:** a backward fetch leaves no holes.

**C (decode, then add trust maps).**
- E's measurement places the latent-fusion output at about a σ ≈ 2 px blurred GT: 29.12 vs 28.73.
- The writer's +1.35 dB lead is mostly high-frequency. A post-hoc trust map does not put back detail the decoder never produced.
- **C's dc_probe is the best point against me, but it argues the wrong way.** The writer reproduces breathed content (residual 0.87× GT), and its error rises the more it does so. That is a *selection error*: the writer chose breathed frames. It shows that data consistency is not a trust metric for real-pixel methods. It does not show that decoding is more faithful. A decoder that averages in breathed content makes the same error, only less visibly.

**D (precision-weighted fusion plus the decoded prior as one more voter).**
- **"Improves with N is built in" is false.** Every wrong frame also adds precision, so Π grows and σ shrinks while the estimate gets worse. D's own swamping arithmetic shows this: ε > 1/189 is enough to tip the balance.
- **Normalisation does not remove the temperature problem.** V is still a ratio, so it is a softmax in disguise. My probe measured the cost of soft weights: τ = 4 costs 3.6 dB.
- **The prior voter makes generation present everywhere at low weight.** It is honest only if the ρ map is shown.

**E, N2 (decoder's low frequencies + real high frequencies).**
- Clinically, the deciding quantity is where the boundaries sit, and that is a low-frequency feature at σ = 2 px.
- So in N2 the **EF-relevant geometry stays generated**, and the real pixels supply the texture. The trust gain is cosmetic for exactly the quantity reviewers check.
- The 33.85 ceiling uses LP(GT), not LP(G). With the real guide, LP is 29.1 and carries C's CMRx24 mislocalisation (−2.5 dB in the low band).

## 2. What I concede, and how my design changes
- **Short windows.** At N ≤ 12, pure real pixels lose. My own oracle reaches only 24.88 at N=12, below latent fusion's 26.3–26.6 at N=8. I adopt **D's prior-as-one-more-voter**.
  - It is the same splat formula with one extra term, so there is no branch and no switch.
  - Each voxel carries a ρ = real-share map, as D proposes.
- **Δ hurts good frames.** CardioStitch's Δ costs ~5 dB on right frames (36.17 → 31.15), and identity starts beat anchor starts by a wide margin (docs/134 §6.1).
  - Δ is now **zero-initialised and bounded**: |Δz| ≤ about the breathing range, |Δxy| ≤ 2 px.
  - Only the trunk features and the DPT body are initialised from CardioStitch.
- **Temperature at large N** (E).
  - Measured so far: sharp soft weights over all 60 frames (36.86) beat top-4 (36.21), with an oracle score.
  - Untested: N = 190 when training uses N ≤ 60. I would train N log-uniform in 1..190.
- **The decisive unknown is not mine to claim.** Whether post-READ tokens can rank frames is untested. E's §0 shows that a closed-form intensity comparison against the guide picks the wrong frames on 37–40 of 40 subjects. So the comparison must be learned in feature space.

## 3. Where the positions converge
- A, B, D and E-N1/N2 now share one pipeline: latent-fusion trunk → **one shared per-frame head** → per-pixel weight (+ small bounded offset) → a weighted combination of **real pixels**.
- The remaining differences are second-order:
  - forward splat vs backward fetch;
  - whether a decoded prior is in the sum (D, E-N2, now A; B and N1 refuse it);
  - a full blend vs an LF/HF split.
- C is the control arm: the trunk's own decode, at 29.1 / 26.4 dB (N = 60 / 8).
- **Everyone's risk is the same:** do frame tokens after READ encode "this frame is right for this target here"? Every position proposed the same zero-training probe.

## 4. Revised design and the decisive experiment
**One sentence:** "Every frame, and the decoder as one extra frame, splats its pixels to where they belong with a learned confidence; the volume is their confidence-weighted average, and the real-share map shows which voxels are acquired and which are inferred."

**Decisive experiment, head-only. Gate it with a 1-hour zero-training probe.**
1. **Gate.** On the frozen seq-224 trunk:
   - Compute the AUC of a linear probe (fit on val) from post-READ frame tokens to the oracle label "±1 bin & |dz| < 2 mm".
   - Plug the probe's scores into my `probe_softall` splat.
   - If AUC < 0.75 or the splat scores < 29.12 at N = 60, stop. All the real-pixel positions fail together.
2. **Head-only run.** Freeze the trunk and the decoder. Train one shared head (zero-init bounded Δ, logit, prior logit) with L1, N log-uniform.
   - Four arms on the 40 test bundles, at N = 8 and N = 60:
     - (i) real pixels only;
     - (ii) real pixels + prior voter;
     - (iii) E-N2's LF/HF split;
     - (iv) the trunk decode (control).
   - Report PSNR, the HF/LF split, EF, and ρ.
   - **(ii) wins if** it scores ≥ 30.47 at N = 60 and ≥ (iv) at N = 8.
