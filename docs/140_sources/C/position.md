# C — Forward-model / residual engineer

**Verdict: viable-with-changes, low prior.** There is no exact physics residual in our geometry. The usable F is the vote's own *consensus disagreement*, pulled back to each frame's pixels. It carries real error information beyond "where the heart moves", but only moderately. Run one training-free gate before building anything.

## 1. The operator in our geometry (read from code)
- **Grid.** V is (D, 256, 256). The D planes are the subject's acquired planes (native z, no z resampling). Re-slicing V at acquired plane d is just `V[d]`: `sample_volume` at z_d is an exact grid index. Slab thickness is not modeled. GT and inputs are both slab-integrated at the same planes (8 mm thick, 10–12 mm pitch). So A has **no through-plane null space**: every plane is observed. Our ill-posedness is not SVR's. It is *state ambiguity*: which of the K frames at a plane matches (t*, r_ref). That ambiguity is unknown by premise 1.
- **Vote** (`latent/splat_v0.py:vote`): V[d,p] = Σ_f w_f I_f K(p_f+Δ_f−p) / Σ w K, with w = softmax_K(c)·fov. V is a deterministic function of the **state (Δ, c)** given the frames.
- **Paper model** (one frame per slice): K=1, so V[d] ≈ the warped I_d. Residuals (b)/(d) are degenerate (one voter). ENS needs the multi-frame vote.

## 2. Candidate residuals
Probe: `probe.py` / `probe_partial.py` in this directory, run on vote arm R's saved volumes (`vote_eval/R/ef_in`, 40 test bundles × 10 targets = 400 volumes per N). Inputs are the bundles' `breath` stacks; I checked they are bit-identical to the model's frames (MEASURED, |diff| = 0). Scores use the heart ROI on non-reference planes. Spearman ρ is between |residual| and the true |V−GT|. M = per-pixel std over the plane's frames, a motion map that never looks at V (control).

| residual | GT-free on MIITT? | contract | ρ_vox N12 / N60 | partial ρ given M, N12 / N60 (n=100) | ρ_plane N12 / N60 |
|---|---|---|---|---|---|
| M (control) | yes | – | 0.45 / 0.41 | – | 0.45 / 0.26 |
| (a) V[ref] − I_ref | yes | ok | 0.54 / 0.47 (ref plane only) | – | – |
| (b) V − mean_f I_f | yes | ok | 0.41 / 0.27 | 0.14 / −0.09 | 0.65 / 0.05 |
| (b/d) min_f \|V − I_f\| per pixel | yes | ok (symmetric min) | 0.43 / 0.44 | 0.28 / 0.31 | 0.75 / 0.55 |
| (c) plane-best frame \|V − I_f*\| | yes | **argmin over frames = implicit matching** | 0.48 / 0.54 | 0.34 / 0.43 | 0.72 / 0.62 |
| (e) \|V_vote − V_C2\| | yes (needs the decode pass) | ok | 0.52 / 0.37 | 0.41 / 0.22 | 0.84 / 0.50 |

All values MEASURED. Partial ρ uses every other bundle (n=100).

- **(a) is not exact.** The reference frame is itself breathing-shifted. |I_ref − GT| = 0.035, which is *larger* than the model's own error on that plane (0.022 at N12, 0.011 at N60) (MEASURED). So r_a is dominated by the reference frame's own breathing. It predicts the error on the other planes only weakly (across-volume ρ 0.34 / 0.29). Use it as a stopping or diagnostic signal, not as the residual.
- **(b) raw mean** mixes legitimate motion with error. It carries no information beyond M at N60.
- **(c), true 4-D best-phase matching**, is gating and violates premise 1. My plane-argmin is the cheap proxy. It scores best at N60, but it is an explicit selection step, so I reject it as the corrector input.
- **(d), the contract-clean form:** the vote's **weighted voter disagreement** in frame space, r_f(p) = I_f(p) − V(p+Δ_f(p)). Gather it with `sample_volume` at each frame's landing point, and give the pooled per-plane-pixel statistics Σw·r² and Σw·|r| from one extra splat of I². It is permutation-invariant, uses one uniform path, and has no argmin. It is the soft version of (b/d) and (c), which scored partial ρ 0.28–0.43. Its exact score is UNVERIFIED: it needs the model's w, which was not saved.
- **(e)** is the most informative at N12 (partial ρ 0.41). But it costs a second head, and its reference (the decode) generates content.

## 3. Which state the corrector updates
Update **(Δ, c) per frame-pixel, not V's intensities.** Editing intensities destroys the real-pixel provenance that docs/138 sells. Updating c is re-weighting; updating Δ is transport.
- Hypothesis: the gain is mostly in c, because equal weights cost −4 dB (CITED, docs/138).
- Δ updates are capped in value: oracle transport buys ≤ 1.4 dB and collapses at ES (CITED, memory / oracle-transport probe).
- No residual can create a frame near the target state at N ≤ 6. There the failure is missing information, not the conditioning that ENS targets.

## 4. Training recipe (if the gate passes)
- **Predictor:** the trained vote arm L or R (frozen trunk). Cache its trunk tokens. Never re-run the trunk per iteration: it costs about 19 s per volume at N60 (CITED, `vote_eval/R/psnr_summary.json` m60 sec_wall).
- **Corrector:** a light per-frame conv net. Per-pixel inputs: I_f, r_f, Δ_f, c_f, plus the pooled plane-pixel Σw·r² and Σw·r, broadcast back to the frames. A DeepSets mean keeps it permutation-invariant. A zero-init last layer outputs (δΔ, δc).
- **Update:** c ← c + βδc, Δ ← Δ + βδΔ with β = 0.1; re-render with `vote`. Unroll K=5 with each step's input detached. Apply the existing volume L1 against GT on every iterate (the loss uses training labels only).
- **Memory:** at N60, D=21 there are n = 1260 frames × 256² pixels × about 8 channels fp32 ≈ 2.6 GB per iterate (UNVERIFIED estimate). Detached steps make this fit on an A40.
- **Inference:** iterate until the pooled Σw·r² plateaus, and use r_a as a held-out stopping check.

## 5. Decisive cheap experiment
1. **Done, no training:** GT-free residuals predict the error beyond motion (partial ρ 0.28–0.43). Necessary, not sufficient.
2. **Next, one GPU eval pass, no training:** re-run arm R at N12 and N60 on the 40 test bundles, saving w, Δ and the pooled Σw·r².
   - Gate A: partial ρ(Σw·r², E | M) ≥ 0.30 at both N.
   - Gate B, the stronger test: a fixed rule c' = c − λ·r_f² with λ swept on val. **GO if heart PSNR improves ≥ +0.3 dB or |dEF| improves ≥ 0.5 pp at N12.** If a hand-set one-step correction gives nothing, a learned corrector is unlikely to justify its cost.
3. **Real-data check:** the residual is GT-free on MIITT (docs/124). Report its plateau on the AF patient as the real-data check.

## 6. Strongest argument against my position
The vote's softmax over c already *is* a learned function of these same frames and tokens. r_f is computable from what the predictor saw, so a one-shot predictor could in principle learn it. ENS wins when the residual adds information the predictor cannot form internally, and here it may not.

Precedents point the same way:
- Iterating already hurt once: the 2-pass anchor choice cost −0.94 dB on 19/20 subjects (CITED, docs/134 §).
- ENS's own ablation shows that a residual tied to a free variable (here, motion) lowers the residual without lowering the error.

The partial ρ of 0.3–0.4 says the residual is informative, *not* that the predictor fails to use it already.
