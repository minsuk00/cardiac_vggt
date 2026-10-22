# 140 — Design debate 3: ENS-style iterative error correction for CardioStitch

> **⚠️ Debate 1 (TL;DR + §1–7 below) is SUPERSEDED by §8 "Debate 2" (user, 2026-10-21).** User objections: (1) only
> the ALL-FRAMES regime matters — the N ≤ 12 arguments are irrelevant; (2) the surviving "c' = c − λr²" proposal is
> just confidence weighting, not iteration; (3) untrained/pointwise probes cannot judge a TRAINED iterative network —
> see SVoRT. Debate 2 verdict: **worth one controlled training test (~35–45 GPU-h)** of a SVoRT-style iterative
> corrector at N=60; design + arms in §8.

> **TL;DR & takeaway** (2026-10-21; 5 agents × 2 rounds; premises of docs/137 enforced; nothing trained, CPU probes on saved outputs only)
> - **Question:** can we adopt ENS (Error-Conditioned Neural Solvers, arXiv 2606.27354) — a corrector that reads the
>   residual of its current estimate and updates it iteratively — and how would we train it?
> - **Verdict (unanimous after round 2): ENS proper is NOT viable here; one narrow variant stays open behind a
>   cheap gate.** ENS needs a residual F(u) that is computable without GT and is zero at the true answer. We have
>   none: ~95 % of frames are legitimately at another cardiac/breathing state (docs/138 §2), so every
>   frame-vs-estimate residual mixes error with motion; even the reference plane is breathing-shifted (its gap to GT
>   0.035 > the model's own error there). At N ≤ 12 the error is an information limit (no frame near the target
>   state), and iterating cannot add information — all five agree.
> - **Residuals do localise error (MEASURED, saved vote/C2 volumes):** voxel Spearman 0.4–0.6, AUC(top-10 % error)
>   0.73–0.85, above the edge control (0.32 / 0.69–0.71); partial ρ after removing motion 0.28–0.31 for the
>   contract-clean per-voxel min. **None predicts subject |dEF|** (|ρ| ≤ 0.33, n=25).
> - **But measured corrections are small:** naive step toward frames −1.6 % MAE at N=60 (22/25), +1 to +22 % at
>   N=12; leave-one-out learned pointwise corrector −1.9 % at N=60, +2.3 % at N=12 (E, n=25); untrained reweight
>   loop −4 % at N=60 on 3 subjects with τ tuned on them, N=12 up to +100 % (A); a fixed vote/decode blend already
>   captures most of the decode-vs-vote residual's value (D).
> - **Contract rule ("pool, don't route"):** a residual may be pooled over a plane's frames per pixel by a symmetric
>   operator (mean, Σw·r², soft-min at a FIXED global τ) and fed to the learned head as a continuous field. Banned:
>   anything that outputs a frame/phase identity or ranks frames (plane-argmin "best frame", top-K, τ→0 snapping,
>   hand-set weight rules outside the learned head). The best-scoring residual (plane-best frame, AUC 0.83) is
>   banned — it is template self-gating.
> - **The only surviving design:** a confidence-only corrector on the frozen docs/138 vote (arm L/R) for N ≥ 24:
>   per frame-pixel residual r_f = I_f − V_k(p + Δ_f) → small shared head → δc, c ← c + β·δc, re-splat; intensities
>   never edited (provenance kept); δΔ only if δc passes. Trained ENS-style: K=5 unroll, detach per step, β≈0.1,
>   L1 + heart-L1 on every iterate, random N ~ U{24..60}, trunk frozen with cached tokens.
> - **Unanswered crux:** does the residual carry information BEYOND the learned confidence c (which is itself a
>   soft matching of the same frames)? Nobody could test it — c/Δ/w were never saved.
> - **Decisive next step (no training, one GPU eval, < ~2 GPU-h, needs a go):** run frozen L/R on the 40 af60/hrv60
>   test bundles at N ∈ {24, 60}, compute in-process (i) CV-logistic AUC for the oracle "right phase & at rest"
>   label, [c] vs [c, r_f, Σw·r²], and (ii) one step c' = c − λ·r_f² with λ fixed on val. **GO** iff ΔAUC ≥ 0.05
>   AND ≥ +0.3 dB heart PSNR paired in ≥ 70 % of subjects with |dEF|, VTC NMAE, holes not worse. **NO-GO** iff
>   ΔAUC < 0.02 or < +0.1 dB. Only after GO: train the corrector against an identical zero-residual control
>   (the paper's own ablation); it must win by ≥ +0.3 dB at N ≥ 24 with |dEF| not worse. Consensus prior: NO-GO.

## 1. The paper (read from arxiv.org/html/2606.27354)

Predictor P → u⁰; corrector C(u_k, r_k, f, g) → δu; u_{k+1} = u_k + β δu (β 0.03–0.1). r_k = PDE residual,
recomputed each step, an INPUT not a target. Training: unroll K=5, detach each step's input, MSE vs GT on every
iterate; a residual loss did not help. Inference 5–120 steps, stop at residual plateau (reconstruction error can
rise after its minimum). Ablations: zero-field input stalls; conditioning on the residual gradient lowers the
residual but stalls reconstruction; residual minimisation (TTOP) reaches low residual / high error. Gains largest
when ill-conditioned. Key difference from us: their F is exact physics; ours has no exact operator under the
gating-free contract.

## 2. Setup

Brief (`140_sources/brief.md`) bound the docs/137 premises (gating-free; any N, permutation invariant, no top-K;
simulation labels only as training supervision; EF/VTC primary; simple). Roles: A advocate, B skeptic,
C forward model / residual engineer, D training & systems, E empiricist. Round 2: each read all five positions and
answered (1) contract rule, (2) which go/no-go first, (3) final verdict.

## 3. Candidate residuals

| residual | test-time computable | contract | error info (MEASURED) |
|---|---|---|---|
| (a) reference plane re-slice | yes | ok | weak: per-plane map vs other planes r ≈ −0.09 (B, paper model, n=180); per-target tracking 0.19 at N=60 (E); ref frame itself breathing-shifted (C) |
| (b) V − mean of frames | yes | ok | swamped by motion: partial ρ 0.14 / −0.09 (C); per-target tracking −0.51 at N=60 (E) |
| (b/d) per-voxel min / soft-min over frames | yes | ok (pooling) | Spearman 0.48–0.50, AUC 0.76–0.77, partial ρ\|motion 0.28–0.31 |
| (c) plane-best frame, 4-D best-phase match | yes | **banned** (self-gating) | best: AUC 0.83, partial 0.43–0.55 at N=60 |
| (e) decode C2 − vote | yes | ok, but points to generated content | best at N=12: AUC 0.84–0.85; fixed α-blend captures most of it (D: L1 0.815×R at N=12, 0.97–0.98× at N=60) |
| Σw·r² with the vote's own w | yes | ok (preferred) | **untested** — w not saved; D argues it may collapse to a high-pass of V |

The paper model (one frame per slice) has K=1 voter per plane, so (b)/(d) are degenerate for it; ENS only makes
sense on the multi-frame vote (C).

## 4. Measurements (all CPU, saved outputs; scripts + logs in `140_sources/<letter>/`)

- **E** (`E/agg_n25.txt`, n=25 test subjects, 5 sources × af60/hrv60, vote arm L, 60 targets each; frames
  bit-identical to model inputs). Correction: naive step toward best slice at β=0.25: N=12 +1.0 % MAE (12/25),
  N=60 −1.6 % (22/25); β=1: +22 % / +6.9 %. Leave-one-subject-out ridge corrector: N=12 +2.3–2.6 %, N=60 −1.3 to
  −1.9 % (18–21/25). C2 beats L at N=12 on 25/25, loses on 25/25 at N=60.
- **A** (`A/probe.log`, `A/reweight.log`, 30 subjects / 240 volumes for correlation; 3 subjects for the loop):
  r_min Spearman 0.45 / 0.44 at N=12 / 60; loop w=exp(−e/τ), V←(1−β)V+β·ΣwI/Σw: N=60 −2.1 → −4.2 % over 5
  steps at τ=0.002, β=0.3 (τ in the near-hard-min regime, tuned on the same volumes); N=12 every setting worse
  (e.g. ACDC_patient106 t0: 0.042 → 0.089 MAE).
- **C** (`C/probe_partial_R.log`, vote arm R, 40 bundles × 10 targets = 400 volumes/N): the table in §3.
- **D** (`D/blend.out`, 48 volumes/N): best fixed αC2 + (1−α)R: L1 0.815× R at N=12 (α=0.75), 0.97–0.98× at N=60.
- **B** (`B/probe_refplane.py`, paper ckpt val_volumes, n=180): reference-plane error map does not predict other
  planes' error.

## 5. Round-2 convergence

| | round 1 | round 2 |
|---|---|---|
| A | viable with changes (δc, δΔ) | viable with changes, low prior; δc only; own loop withdrawn (cannot test "beyond c") |
| B | not viable; one narrow reweighting gate | same; withdrew "residual has no error info" — "visible but probably already in c" |
| C | viable with changes, low prior | prior now NO-GO |
| D | viable, low priority (decode-vs-vote residual) | dropped (e) and intensity correctors; δc reweighting, low prior |
| E | not viable | not viable; one gate open because the N=60 oracle-weight headroom (38.45 vs ~30 dB, docs/138) is a selection gap |

All five ranked the one-GPU c/Δ/w eval first (only test of "information beyond c"); D's blend and A's loop as
side baselines; E's trained corrector + zero-residual control last and only after GO.

## 6. If it ever passes — training recipe

Predictor: frozen vote L (N ≥ 24; R if short N matters), trunk run once, tokens cached (trunk-in-the-loop is
infeasible: 22.4 s/step and 37.9 GB at K=36, OOM at K=48 on L40S — docs/138 §3). Corrector: small shared
per-frame conv head (or the DPT vote head with extra channels) on [I_f, r_f, c_f, Δ_f, pooled Σw·r², coverage],
zero-init output → δc (then capped δΔ, e.g. tanh × 3 mm, only if δc passes). Update c ← c + β δc, β ≈ 0.1,
re-splat with the existing `vote()`. Unroll K=5, detach each step, loss = volume L1 + 0.5 heart L1 on every
iterate, no residual loss (V1 diverged with a conf loss; paper: residual loss did not help). Episodes N ~ U{24..60}.
Inference: fixed step count chosen on val — NOT "stop at residual plateau": the residual falls by snapping to
the nearest frame (A) / copying the decode (D). Cost estimate (UNVERIFIED): live predictor passes ≈ 10 s/step ⇒
~80 GPU-h for 30k steps. Control: identical corrector with zero residual input.

## 7. Caveats

Agent numbers spot-checked by me only for E (`agg_n25.txt` matches the report) and A (`reweight.log`, N=12
divergence). C's Σw·r² estimate, D's collapse-to-high-pass derivation and all GPU-cost figures are unverified.
p-values in E are per subject with targets pooled.

## 8. Debate 2 (2026-10-21): SVoRT-style trained iteration, all-frames regime only

Brief `140_sources/debate2/brief.md`; positions `140_sources/debate2/<letter>/position.md`. One round (positions
converged). Verdicts: A worth building after a test; B, C, D, E maybe → one test.

**SVoRT (Xu et al. MICCAI 2022, read from the PDF):** iteration k re-slices the current volume at each slice's
current pose → "simulated slices", concatenated with the real slices into a transformer that regresses ΔT; a second
SVT predicts slice weights; volume by weighted least squares (CG). K=3, per-iteration weights, loss summed over
iterations. Table 1: K=1 22.57 dB / 5.99 mm → K=3 23.32 / 4.35; w/o volume feedback (K=3) 22.89 / 5.09. So ~0.43 dB
from the feedback itself, ~0.32 from extra iterations/parameters (B). Static object; ours beats and breathes.

**Agreed points:**
- Headroom at N=60 is selection: oracle weights Δ=0 38.45 dB vs model ~30.3 (CITED docs/138 §3); Δ=0 arm S within
  0.5 dB of R. What a second pass can add: the trunk/head never see what the splat produced. The DPT head reads
  `images` only for shape (MEASURED C, `vggt/heads/dpt_head.py` l.176–178); c and Δ come from 16² tokens/frame
  (~22 mm/token, MEASURED B from `latent/trunk_g.py`) — finer than one token the model is blind to its own output.
- Volume step: keep the coverage-normalised splat (with Δ=0 the per-voxel WLS solution IS Σwy/Σw; SVoRT's CG is
  for thick oblique slices). SVoRT's weight net = our c.
- Feedback = SVoRT simulated frame ŷ_f = V_k re-sliced at each frame's current position, with y_f, y−ŷ, c_k, Δ_k,
  and per-plane symmetric pools. **Leave-one-out** V_{k,−f} = (A_k − w_f I_f)/(W_k − w_f) so a winning frame
  doesn't see a trivial zero residual (B, D).
- Updates δc (and capped δΔ) only; raw pixels never edited (provenance kept). Zero-init last layer ⇒ iterate 0 ≡
  current L/R exactly. Shared weights; unroll 3, ENS-style detach per iterate (full backprop doesn't fit); loss
  L1 + heart-L1 on every iterate; test 3 and 5 iterations.
- Systems (D, MEASURED from `temp/owned1/vote/R_v2/log.jsonl`): R trained at mean 6.98 frames/plane, never > 12;
  2.45 s/step, 20.3 GB, 20.7 GPU-h for 30k; N=60 val plateaued 29.9→30.0 dB. A trunk pass WITH gradients at
  N=60, D=21 ≈ 58 GB (from docs/138 §3 per-frame cost) — cannot fit. ⇒ trunk frozen, run once per step without
  grad (token maps ~5.3 GB in memory), corrector trained at the true N=60 (forward all 60, gradient on a random
  16/plane). Estimated ~10 s/step, 25–35 GB (UNVERIFIED; 20-min probe first).

**Disagreement:** A feeds back into the TRUNK (zero-init conv added to patch tokens, latent attention compares
discrepancies, ~22 GPU-h/arm). B/C/D/E: frozen trunk + light pixel-level corrector first; trunk-level feedback
(~450 GPU-h with control, D) only if the light one shows the effect.

**Decisive experiment (merged; 4k steps/arm from L, eval 40 af60/hrv60 test bundles + all-90 val at N=60, EF/VTC via
nnU-Net):**

| arm | what | isolates |
|---|---|---|
| ITER | corrector, 3 iterations, leave-one-out feedback | the proposal |
| ZERO | same corrector/compute, feedback zeroed | does the feedback content matter (SVoRT w/o Vol, ENS zero-field) |
| FT60 | head fine-tuned at N=60 for the same GPU-h, no corrector | "just training at N=60" (L/R never saw 60) |
| ORACLE (diagnostic) | 1 iteration, feedback = GT volume re-sliced | can a corrector use even perfect feedback? |

GO iff ITER − max(ZERO, FT60) ≥ +0.3 dB heart PSNR (≥ 0.5 vs ZERO per C/D), ≥ 70 % of subjects, iterates improve
in order and 5 ≥ 3 iterations, |dEF| ≤ 0.2–0.3 pp worse, slope 0.95–1.05, VTC and holes not worse; then confirm
|dEF| on all 360 bundles. NO-GO iff margin < 0.2 dB or the gain also appears in ZERO/FT60 (= capacity / N=60
training, not iteration). If ORACLE − ZERO < 1 dB the light corrector can't use feedback ⇒ inconclusive for
trunk-level feedback, not "no". Cost ≈ 35–45 GPU-h (UNVERIFIED). Main risk (all): ŷ is the model's own consensus
— the loop may lock in its existing blends (EF already biased −1.4 pp at ES).
