# Debater B (skeptic): ENS transfer to CardioStitch

## Verdict: NOT VIABLE as ENS. One narrow version stays open and must pass a cheap gate first: residual-driven confidence reweighting for the vote at long N.

## Why ENS does not transfer
1. **No residual is zero at the truth.** ENS works because F(u*) = 0 exactly, so r_k measures error alone. Our only exact constraint is the reference slice (one plane). Every other acquired frame was taken at an unknown t and r. At the true target volume, its residual is NONZERO by design. In the vote's own label, only 4.2-4.9 % of frames are "right phase & at rest" (CITED docs/138 §2). So about 95 % of the residual is legitimate motion, not error.
2. **The dominant error is invisible to any residual.** In the 1-frame regime, about 7-9 dB of the oracle gap is subject-specific appearance that is not in the inputs (CITED docs/20). Oracle transport recovers only 0.09 of it at ES (CITED oracle-transport memory, `result/oracle_transport_check/`). EF under-contraction is an observation limit (CITED docs/24 k-ablation). Error in the measurement null space gives r = 0, so a corrector cannot see it. ENS gains on ill-conditioned problems where the error is *visible but hard to invert*. Our 1-frame error is *unobserved*. Iteration adds no information.
3. **Residual (a), the reference plane, is MEASURED dead as a spatial signal.** I used the paper model `final518_diff1000` val_volumes, n=180 (script `B/probe_refplane.py`, central 128² crop). Results (MEASURED):
   - Error at the ref plane is 0.67× the other planes.
   - Its error map correlates with the adjacent planes' error at r = −0.09, and with all other planes at −0.02.
   - Across subjects, ref-plane MAE vs other-plane MAE correlates at r = 0.34.

   So it gives at most a weak per-subject "how bad" scalar, and no spatial structure. Caveat: I compared against GT at z_mid, not the breathing-shifted reference input.
4. **(b), (c) and (d) hit premise 1 or confound motion.**
   - (c) Best-matching-phase comparison is template self-gating (docs/35). It violates premise 1.
   - (b) and (d) only become informative once you decide which frames *should* agree. That is the gating decision, done implicitly.
   - (e) Decode-vs-vote measures where C2 generates content. It flags hallucination candidates, not error. C2's hallucination is unmeasured (CITED docs/138).
5. **Prior evidence on refinement and iteration.**
   - Writer 2-pass self-re-anchoring: −0.94 dB, 19/20 worse (CITED docs/134 §9b).
   - Jointly trained post-hoc refiner: backbone delegates correction and breaks OOD (CITED docs/18).
   - A sim-trained corrector has no physics-exact residual to keep it honest on real RT data. ENS's residual is exact, so it transfers; ours would not.
   - In fairness, the 2-pass result is weak evidence: the writer was never trained to iterate, and another checkpoint gave +0.47 (CITED docs/134).

## The residual that survives (concession)
At **N ≥ 24 the vote is NOT information-limited.** The right pixels exist:
- frozen-trunk oracle weights reach 35.71 dB, vs probe weights 26.86 and matched decode 29.20 (CITED docs/138 §2);
- the writer on oracle anchors reaches 33.22, vs 30.47 for the 1-pass writer (CITED docs/134).

So the long-N gap is a *selection* problem. It is where the right frames are visible but underweighted, which is the ENS regime. Candidate residual:

r_f = |frame_f − reslice(V_k at frame f's splatted positions)|, per pixel.

This is "does this real pixel agree with the current consensus?" It is computable at test time, uses only image + z + the current estimate, and applies one uniform path to all frames. It is iterative robust reweighting, as in classical SVR EM outlier rejection. It is still not zero at truth: a breathed frame of the right phase disagrees for legitimate reasons. Contract risk: it is an implicit self-gate. I judge it admissible only because the vote's confidence c already performs exactly this soft weighting, which the user accepted (docs/138). The reviewer should rule on this explicitly.

## Training recipe (only if the gate passes)
- **Predictor:** frozen vote arm L (or R at short N), with trunk tokens cached.
- **Corrector:** the shared DPT head again, with r_f concatenated as an extra input channel. It outputs **only Δc** (confidence logit). No intensity or Δ updates, so provenance stays real pixels.
- **Update:** c_{k+1} = c_k + β·Δc, β = 0.1.
- **Unroll:** K = 3, input detached per step, heart L1 vs GT on every iterate.
- **Cost (UNVERIFIED):** one head pass plus one splat per step at N=60, D≤21. The trunk is not re-run, so on L40S it should cost less than one extra trunk pass.
- **Stopping:** stop when mean r plateaus.

## Decisive cheap experiment (no training; needs one GPU inference job, not run by me)
On 20 val subjects at N=60 and N=12, take the vote's V_0 and compute r_f for every frame. Report:
- (i) AUC of −r_f for the oracle label "right phase & rest", alone and added to the learned c (logistic, CV);
- (ii) untrained one-step reweight w = e^c·exp(−r_f/σ), with σ fixed from val and not tuned per subject.

**GO** only if all three hold:
- (i) adds ≥ 0.05 AUC over c;
- (ii) gives ≥ +0.3 dB heart PSNR, paired, ≥ 14/20 subjects;
- |dEF| is not worse and holes are not up.

**NO-GO** if (i) adds < 0.02 AUC: c already contains the residual's information, and ENS adds nothing. Residual (a) is already NO-GO (measured above).

## Strongest argument against my position
At N ≥ 24 the vote leaves 3-5 dB on the table with the right pixels present. Consistency-with-current-estimate reweighting is the one mechanism that every working classical SVR uses. The ENS ablation also shows that an explicit residual input beats letting the network infer it. If this is right, my "info-limited" objection only holds for N ≤ 12 and the 1-frame paper model, and ENS-style reweighting could be the cheapest win left at long N.

**TL;DR:** ENS does not transfer to the 1-frame or short-N problem: there is no zero-at-truth residual, the reference-plane residual has no spatial error signal (measured r ≈ −0.09), and the dominant error is unobserved. Only a residual-conditioned confidence reweighting of the long-N vote survives, and it must pass a no-training AUC/PSNR gate first.
