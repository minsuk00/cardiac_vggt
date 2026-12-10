# 142 — Fixing the feedback anchor: confidence, consensus and iterative correction (arm R, N=60)

> **TL;DR & takeaway** (2026-11-02, branch `exp/iter-corrector`, worktree `../vggt-iter2`; follows docs/141)
> - **Why feedback failed (MEASURED, §1):** R's confidence fixes breathing (vote-weighted |dz| 0.77 mm vs 5.24 mm
>   uniform; 84 % of weight within 1 mm) but only partly phase (weighted |dφ| 2.02 bins vs 3.00 uniform and 0.08 for
>   the best frame available; 23 % of weight within ±0.5 bin). So the consensus is a breathing-aligned phase blend, and
>   any error measured against it rewards agreeing with the blend.
> - **Anchor probe, GATE 1 FAILED (MEASURED, §3):** with the anchor's confidence improved by an oracle phase label to
>   ρ 0.45 / 0.71 / 0.90 / 1.0 (anchor alone +1.32 / +2.70 / +4.08 / +6.56 dB over R), reweighting by the GT-free
>   feedback E_self adds −0.00 / −0.00 / −0.03 / −0.03 dB on top (0/30 subjects ≥ +0.3 at every level). The same
>   rule with the GT error adds +6.3 / +4.9 / +3.4 / +1.7 dB. **Consensus feedback cannot amplify even a perfect-phase
>   anchor; the confidence itself is the lever.**
> - **Direction ceiling (MEASURED, §3):** reweighting by cavity size |dLV| +1.96 dB; cavity size + direction of motion
>   on all planes +5.31; direction on the 3 basal planes only +3.33; true phase +6.56. Most of the phase headroom is
>   contraction state + direction.
> - Design choice (user): feedback E = frame − FULL vote (frame included). At R's anchor E_self and the leave-one-out
>   E are equally null (−0.01 / −0.02 dB).
> - **⚠ T1 RESULTS VOID (MEASURED, §9):** T1's XRef saturated at ~step 300 (pre-tanh logit ~2000, offset
>   constant over the K frames, gradient exactly 0 in fp32 and bf16), so softmax_K was unchanged and T1 ≡ CTRL; the
>   §5 / §8 T1 bullets below never tested reference cross-attention. Docs/141 feedback nulls stand (their modules stayed
>   live); §7's one-hop null is confounded (breathing, background crop). 5-agent audit + plan in §9. **E1 (§9):** re-run
>   breathing-controlled on CTRL, the same hand rule gains +0.22 dB GT-free / +0.46 GT seed (§7: +0.01 / +0.03) — a
>   cross-plane signal exists (narrow fail of its bar); fixed saturation-proof T1 (`xref2`) built, 51 tests pass.
> - **Fixed T1 (xref2) FAILS at 6500 steps (MEASURED, §11c):** live throughout, but phase ρ 0.343 / 0.346 vs CTRL 0.344,
>   weighted |dφ| 1.90 all three, heart PSNR +0.03 dB paired (2/30 ≥ +0.3); its offsets stay ≤ 0.05 logit std.
>   Step-5 eval (§11d, 90 val + 40 test): T1 − CTRL +0.02 / −0.01 dB test, ≤ 6 % of val ≥ +0.3; EF/VTC = CTRL. NO-GO.
> - **Multi-hop propagation probe FAILS (MEASURED, §13):** GT-free hop-by-hop seeding from the reference gains
>   +0.02 dB pooled (≤ 27 % of subjects ≥ +0.3); a perfect per-hop GT seed +0.36 dB (43 %). No arm or probe met
>   goal 5's gates (§12).
> - **Closed (§14, 3-agent debate + per-subject test-time fit):** self-feedback is a temperature on the current weights
>   (harm grows with strength and with anchor quality, up to −1.14 dB); the one reference slice does not transfer across
>   planes — even a rule fitted on its TRUE phase labels lifts the reference plane (mass 0.19 → 0.27) but transfers at
>   ρ 0.16 and gains ≤ 0 dB elsewhere; the GT-free test-time fit −0.03 dB. **Goal 5 closed, not achieved (2026-11-08).**
> - **Oracle confidence → EF / VTC (MEASURED, §11a–b, test 20 subj):** VTC NMAE 5.00 → 4.28 / 3.69 / 2.43 % at
>   ρ 0.45 / 0.71 / 1.0 (19–20/20 better); |dEF| median change ≤ 0.5 pp. Confidence work should be judged on VTC.
> - **ENS-style Δ (placement) correction, goal 6 (MEASURED, §15, `figs/142_headroom.png`):** 5-agent debate: don't
>   build the c+Δ corrector as proposed; test Δ alone. Stage A PASS: at the ρ 0.71 oracle anchor, 30 gradient passes
>   on a smooth per-frame Δ field against the GT residual give +2.48 dB val (83 % ≥ +1 dB) and VTC NMAE 3.69 → 1.74 %
>   on test (20/20 better; |dEF| −0.34 pp, CI spans 0). Stage B FAIL: the same update against R's own vote (GT-free)
>   loses −1.37 dB val and worsens test VTC +0.39 pp and |dEF| +1.15 pp vs ZERO (vs t_ft +0.51 / +0.81). The residual,
>   not the corrector, is the limit. Trained correctors (§15f, 335M copy of blocks 12–23 + head, β 0.05) FAIL too:
>   dres SELF = ZERO on test (VTC +0.03 pp [−0.06, +0.17], PSNR −0.00 dB); dcres SELF < ZERO on val. Goal 6 closed.
> - **Why the own error fails (§15g, 3-agent debate + toy):** it is ≈ 0 at the truth but equally ≈ 0 for ANY shape all
>   frames are warped to agree on (it measures agreement, not correctness); descent from R's soft c drifts to an
>   in-between-phase shape. Not "nonzero at truth". GT-in-training only (dres/dcres) is already tested.
> - **Goal 7 information probe FAILS (§16, MEASURED):** a 1.8M full-res CNN trained on the GT-optimal Δ fix explains
>   3.2 % of it from the own vote vs 3.7 % with no vote (EV gain −0.005 [−0.06, +0.05]); applied fix −0.59 dB vs R
>   (NOFB −0.36). The same probe with the GT vote explains 35 % and recovers +2.90 of +3.63 dB, so the probe is valid.
>   The own error carries no extractable fix information → the injector size is moot. Goal 7 closed at Stage 1.
> - **Own-error maps vs true-error maps (§16b, MEASURED, 30 val, `figs/142_error_frames.png`):** the own error ranks
>   frames like the true error (bad = basal, breathing-shifted, far-phase) but R's confidence already ignores those.
>   On the frames R trusts its size is 0.80 [0.76, 0.84] of the true error (0.92 on ignored frames), and what it
>   misses is the mistake all trusted frames share (same RV-wall streak in every trusted frame; it cancels out of
>   frame − volume). Size is not the issue (a network could rescale it; §16's probe could not use it). Maps saved.
> - **Scope of the self-feedback verdict (2026-12-03):** every GT-free feedback tested against R's own vote failed —
>   reweighting c (§3, §14), cross-plane hops (§7, §13), reference cross-attention (T1, §11c), Δ descent (§15d),
>   trained Δ / Δ+c correctors (§15f), and the information probe (§16). Not yet tested: a residual whose zero is unique
>   (e.g. reference held fixed + rigid/breathing-only Δ), or an external signal other than the one reference frame.
> - **T1 fails its pass bar (MEASURED, §5; VOID per §9):** a confidence head that cross-attends the reference slice ties the
>   t_ft-recipe control at steps 500 and 1000 (step 1000: phase ρ 0.335 vs 0.341, bar +0.1; weighted |dφ| 1.92 vs
>   1.93, bar −0.3; heart PSNR −0.20 dB, 12/30 better). Both arms improve phase only slightly over R (ρ +0.03).
>   **Full run + eval (§8): NO-GO.** At 6500 steps T1 − CTRL = +0.03 dB val / +0.04 test (CIs span 0; 12 % of
>   val subjects ≥ +0.3, gate 70 %); EF/VTC/holes tie (|dEF| 2.87 vs 2.92 pp, slope 1.03, NMAE 4.81 vs 4.87 %);
>   phase ρ 0.35 vs 0.36, weighted |dφ| 1.90 both. Fine-tuning fixes breathing (|dz| 0.77 → 0.17 mm), not phase.
> - **Research debate + per-plane probe (§6):** iterative refinement helps elsewhere only when each step brings new
>   information (raw-evidence lookup, exact operator, prior, new views; SOLV3R included). Per-plane (MEASURED): the
>   reference plane copies its anchor (70–75 % of weight, 42–46 dB); elsewhere phase enrichment is only ~2× uniform on
>   every plane; T1 = CTRL on every plane. Only live iterative path: one outward hop seeded by the sharp reference-plane
>   reconstruction (probe first); then an anchor-held-out training-only auxiliary loss.
> - **One-hop probe FAILS (MEASURED, §7):** reweighting the neighbouring planes by match to the reference-plane slice
>   gains +0.01 dB (R's seed) / +0.03 dB (perfect GT seed), 0/30 ≥ +1 dB; the own-plane oracle gains +8.9. No
>   cross-plane propagation path for iterative correction.

## 1. Confidence distribution of R and t_ft (MEASURED, `temp/owned1/iter2/conf_dist/`)

Frozen pass, stratified 30 val episodes (seed 777 + vi, N=60, seq; the docs/141 probe episodes), heart pixels on the
frame grid (the plane's heart mask, Δ ignored for the mask), vote weight w = softmax_K(c)·fov. Script: scratchpad
`probe_conf_dist.py` (throwaway; numbers reproduced here). t_ft = docs/141 §6 plain fine-tune of blocks 12–23 + head
at K=60.

| | uniform | R | t_ft | best frame available |
|---|---|---|---|---|
| effective frames per pixel 1/Σw² (of 60) | 60 | 17.0 | 9.4 | 1 |
| max weight | 0.017 | 0.18 | 0.24 | 1 |
| weighted \|dz\| (mm) | 5.24 | 0.77 | 0.16 | ~0 |
| weight within 1 mm of correct breathing | 43 % | 84 % | 98 % | — |
| weighted \|dφ\| (bins of 12) | 3.00 | 2.02 | 1.91 | 0.08 |
| weight within ±0.5 bin of the target phase | 8 % | 23 % | 24 % | — |
| within-plane ρ, heart frame-mean c vs −\|dφ\| / −\|dz\| | — | 0.30 / 0.66 | 0.35 / 0.57 | — |

The heart-pixel phase ρ (0.30) supersedes the whole-frame 0.15 quoted in docs/141 §3.7 (different pooling). The K=60
fine-tune sharpens the weights almost entirely along breathing.

## 2. Design change: frame-included feedback (step 0)

`latent/trunk_corrector.feedback` mode `self` (now the default): y = the full vote (frame included) sampled at the
frame's landing points; `iter` (leave-one-out) kept for docs/141 reproducibility. `train_trunk_iter.py --arm self`
(loop / inter), `eval_iter.py` accepts it. Tests: `latent/test_trunk_corrector.py` 37/37 (new: `check_self_full_vote`,
`check_permutation[loop|inter,self]`, each with a fault-injected copy that must fail). Job 65220641 (the docs/141
smooth-noise graded oracle, invalid: its noise was filterable) was cancelled.

## 3. Anchor and direction probes (MEASURED, `latent/scripts/probe_anchor.py`, `temp/owned1/iter2/anchor/`)

Frozen R, same 30 episodes and labels as docs/141 §5 (|dφ|; |dLV| from the nnU-Net per-phase LV curves).

(a) Anchor c_a = c0 − α_s·(|dφ| + s·std·noise) per frame, noise levels from docs/141 §5 step 2 (ρ 0.45 / 0.71 /
0.90 / 1.0, α at each level's best). Feedback on it: c_{k+1} = c_a − β·|E(c_k)|, β ∈ {2 … 80}, 1–3 passes; best
(β, pass) picked on these same 30 subjects (optimistic for feedback). Gain beyond the anchor, paired:

| anchor | anchor vs R | E_self on top | ≥ +0.3 | GT-error E on top |
|---|---|---|---|---|
| R | 0 | −0.01 | 1/30 | +8.63 |
| ρ 0.45 | +1.32 | −0.00 | 0/30 | +6.26 |
| ρ 0.71 | +2.70 | −0.00 | 0/30 | +4.93 |
| ρ 0.90 | +4.08 | −0.03 | 0/30 | +3.39 |
| ρ 1.0 | +6.56 | −0.03 | 0/30 | +1.66 |

E_self's best β is the smallest in the grid at every anchor (the rule prefers to ignore it). GATE 1 (≥ +0.3 dB beyond
the anchor at ρ ≤ 0.71 in ≥ 70 %): **fail**. Scope: a hand reweighting rule, not a trained loop; a trained loop on a
better anchor is UNVERIFIED, but a signal that adds nothing even at a perfect-phase anchor gives it little to learn.

(b) Direction ceiling: c0 − α·(6|dLV| + b·mismatch), mismatch = 1 when the frame's LV moves the other way than the
target's (sign of dLV/dφ). Best α / b:

| label | gain vs R | ≥ +0.3 |
|---|---|---|
| \|dLV\| (contraction state) | +1.96 | 22/30 |
| \|dLV\| + direction, basal 3 planes only | +3.33 | 29/30 |
| \|dLV\| + direction, all planes | +5.31 | 29/30 |
| \|dφ\| (true phase) | +6.56 | 30/30 |

(c) At R's anchor: E_self −0.01 dB, leave-one-out E −0.02 dB (both null, as docs/141 §2).

## 4. Status and open decision

Feedback is ruled out as an amplifier of a better anchor (§3a). The remaining lever is the confidence: contraction
state + direction of motion is worth up to +5.3 dB, +3.3 dB with basal-only direction (oracle labels; what a
gating-free model can read is UNVERIFIED). Next (user's call): T1, a confidence head whose frame heart patches
cross-attend the reference's (recon loss only, vs the t_ft-recipe control), without feedback arms; or stop.
User's choice (2026-11-03): T1, without feedback arms (step 4 dropped since GATE 1 failed).

## 5. T1: frame → reference cross-attention confidence (step 2–3)

`latent/trunk_corrector.py` kind `xref` (`XRef`): one pass, no feedback. After the trainable copy of blocks 12–23,
every frame's block-23 patch tokens (2048-d tap) cross-attend the reference frame's (the `is_ref` slot) → MLP on
[x, a, x − a] → per-patch logit offset (zero-init last layer, C_MAX·tanh bound), bilinear to 256², added to the head
copy's c. Δ untouched. Deviation from the goal text: the frame attends ALL reference patches, not only heart patches,
because the heart ROI comes from GT segmentation and is unavailable at inference. Recon loss only; lrs as the goal
(copies 1e-5, new 1e-3, 19.9 M new parameters).

Tests (MEASURED, `latent/test_trunk_corrector.py`, 44/44, 532 s): init == R exactly, permutation invariance (fp32),
the offset depends on the reference's tokens and is 0 at init, gradients reach the copies + every XRef part and
never R; each with a fault-injected copy that must fail. Memory at D=15, K=60 (L40S, `latent/scripts/mem_trunk.py
--mode ft`): T1 37.5 GB / 20.4 s/step, CTRL 35.6 GB / 19.8 s/step. 3-step real-data smoke: loss finite, zero-init
weights move off 0.

Runs: `latent/trunk_train.sh`, spgpu2, 6500 steps, seed 0, D ≤ 15, K = 60, snapshots at steps 500 / 1000:
T1 `temp/owned1/iter2/t1_xref` (`--kind xref --arm ft`), CTRL `temp/owned1/iter2/ctrl_ft` (`--kind loop --arm ft`,
= the t_ft recipe). Step-500 check: `latent/scripts/probe_conf_dist.py` (moved from the scratchpad; reproduces §1
exactly over all 30 subjects: R ρ_φ 0.305, t_ft 0.353). Pass bar: T1 ρ_φ ≥ CTRL + 0.1 and weighted |dφ| ≤ CTRL − 0.3.

Step-500 check (MEASURED, `temp/owned1/iter2/conf500/`, same 30 episodes, heart pixels):

| | R | CTRL @500 | T1 @500 | T1 − CTRL, paired |
|---|---|---|---|---|
| ρ_φ | 0.305 | 0.323 | 0.318 | −0.005 (T1 higher 10/30) |
| weighted \|dφ\| (bins) | 2.02 | 1.94 | 1.92 | −0.02 (T1 lower 20/30) |
| weight within ±0.5 bin | 23 % | 23 % | 24 % | |
| weighted \|dz\| (mm) | 0.77 | 0.17 | 0.16 | |
| n_eff | 17.0 | 10.3 | 10.3 | |
| heart PSNR (dB) | 30.00 | 30.20 | 29.78 | −0.43 (T1 higher 6/30) |

**Pass bar not met** at step 500: the confidence moves the same way in both arms (sharper, along breathing), and
the reference cross-attention adds no phase ordering (Δρ_φ −0.005 vs the +0.1 bar). Whether it emerges later is
UNVERIFIED; the step-1000 snapshot will be saved.

Step-1000 check (MEASURED, `temp/owned1/iter2/conf1000/`): ρ_φ CTRL 0.341 / T1 0.335 (paired −0.006, T1 higher
14/30); weighted |dφ| 1.93 / 1.92 (−0.003); n_eff 10.8 / 11.4; weighted |dz| 0.19 / 0.22 mm; heart PSNR 30.35 / 30.15
(−0.20, T1 higher 12/30). **Pass bar not met again**: the two arms are indistinguishable on phase.

## 6. Research debate (7 agents, 3 rounds) and the per-plane probe

User request (2026-11-03): independent research on making iterative correction / the confidence work, incl. SOLV3R
(https://ubc-vision.github.io/solv3r/), with related fields. Seven read-only researchers (SOLV3R; iterative-refinement
literature; robust multi-view fusion; dynamic/4D vision with unknown times; medical SVR / dynamic MRI; learnability of
the softmax confidence; skeptic), three rounds; round 3 saw the probe below. Briefs stated the premises and forbidden
list. Literature claims are CITED by the agents and not re-read here.

**Literature pattern (CITED by the agents, synthesis UNVERIFIED).** Iterative refinement gains when each step brings
information the previous pass could not use: a lookup into raw evidence indexed by the current estimate (RAFT,
DROID-SLAM), an exact measurement operator (MoDL / VarNet data consistency), a renderer (DeepIM), a learned prior, or new
views (SOLV3R: its "no-join" control shows extra loop calls without new views help less than new views; it has no
confidence and no feedback residual). Robust reweighting by the residual against the current consensus (SVRTK EM,
IRLS, RobustNeRF) needs an inlier majority; methods that pick the right observations against a wrong majority measure
the residual against a reference in shared geometry (COLMAP view selection, Vis-MVSNet, HDR+ merge, EDVR) or score each
observation separately. Our frames are a ~92 % off-phase majority and frame − vote is measured against their blend,
consistent with every feedback null in docs/141–142. 4D fetal cardiac methods obtain phase by self-gating + temporal
order (forbidden here). SOLV3R adds no phase information for us.

**Per-plane probe (MEASURED, frozen, same 30 episodes, anchor frame excluded from the reference-plane statistics;
`latent/scripts/probe_perplane.py`, output `temp/owned1/iter2/perplane/`).** mass-near = vote weight within ±0.5 bin.

| | ref plane (anchor excl.) | dist 1 | dist 2 | dist 3 | dist ≥ 4 |
|---|---|---|---|---|---|
| R: anchor's own weight | 0.75 | | | | |
| R: mass-near (uniform) | 0.14 (0.07) | 0.18 (0.08) | 0.19 (0.08) | 0.17 (0.08) | 0.13 (0.08) |
| R: ρ_φ | 0.34 | 0.39 | 0.38 | 0.31 | 0.19 |
| R: plane heart PSNR (dB) | 42.4 | 32.1 | 31.4 | 30.8 | 29.7 |
| CTRL@1000 / T1@1000 mass-near | 0.18 / 0.17 | 0.20 / 0.20 | 0.21 / 0.21 | 0.19 / 0.19 | 0.14 / 0.14 |

- The reference plane reconstructs at 42–46 dB because 69–75 % of its weight sits on the anchor (the target-phase frame
  itself). The skeptic's correction: that is the right answer at inference, not a defect; it only means the reference
  plane gives no training signal for ranking the other 59 frames.
- Off the anchor, phase enrichment over uniform is ~2× on every plane (ref plane 2.1×, dist 1 2.2×); no plane is
  phase-sharp apart from the copied anchor; ranking falls beyond 3 planes (possibly anatomy: small apical/basal hearts).
- T1 = CTRL at every distance, including the reference plane (the pooled tie hid no mid-plane win).
- GT-free NCC of reference-plane frames to the anchor (central 128² crop): top-5 within ±0.5 bin 0.27 vs R's c 0.19,
  but ρ_φ 0.21 vs 0.34 and breathing-confounded (ρ_dz 0.50); per the skeptic ~1.5 SE, not evidence of untapped
  information.

**Converged recommendation (UNVERIFIED until run).**
1. *Only live path for iterative correction: one outward hop from R's own sharp reference-plane reconstruction*
   (GT-free seed). Frozen R: for each frame on the distance-1 planes, compare it with the reference-plane volume at its
   landing points (heart crop, breathing on), hand-reweight that plane; GT-seeded variant as the ceiling. Pass:
   distance-1 plane PSNR ≥ +1 dB over R in ≥ 70 % of subjects and top-5 near ≥ 0.40. Fail ⇒ iterative correction has no
   live path (every other loop feeds back the blend). Shipping a hand rule would be template self-gating; only a learned
   soft comparison could ship (user's call).
2. *Anchor held out as a training-only auxiliary loss* (inference unchanged): an extra reference-plane L1 whose vote
   excludes the anchor, so the one plane with an exact target trains sibling ranking. Clean (recon loss, one reference,
   no selection). Pass vs CTRL at 1000 steps: reference-plane mass-near (anchor excluded) ≥ 0.28, top-5 ≥ 0.30,
   distance 1–2 mass-near ≥ CTRL + 0.03, EF not worse.
3. Diagnostic only, needs the user's OK (phase labels in a loss): label-supervised fine-tune of blocks 12–23 to separate
   an information limit from a learnability limit (off-plane gain ≤ +0.5 dB ⇒ stop confidence work).

Retracted in the debate: plane-normalised descriptors (= the docs/141 set-probe, +0.05 dB), GT-free neighbour-vote
feedback (+0.002 dB), PageRank / graph diffusion (borderline consensus, cannot fix mirrored phases), learned 3D prior,
deeper SOLV3R-style loops without a seed, and the per-frame / mixture loss as a first step (its Kendall form ran as V1
in docs/138 and diverged; direct phase supervision on frozen tokens gave +0.05 dB; mixture posterior is borderline
oracle distillation — user's call).

## 7. One-hop probe from the reference plane (MEASURED, `latent/scripts/probe_onehop.py`, `temp/owned1/iter2/onehop/`)

Frozen R, same 30 episodes. Each frame on the two distance-1 planes scored against a seed slice at its in-plane landing
points (GT-free central 128² crop, in FOV), z-scored over K, added as α·score to c on those planes only; one α per seed
over all subjects (picked on the same 30). Baseline mass-near 0.18 (uniform 0.08).

| seed | top-5 near | best α | Δ plane heart PSNR | ≥ +1 dB | mass-near at best α | at α 8 (ΔPSNR) |
|---|---|---|---|---|---|---|
| R's own reference-plane vote (GT-free hop) | 0.15 | 0.25 | +0.01 | 0/30 | 0.19 | 0.32 (−4.7 dB) |
| GT target slice of the reference plane (perfect seed) | 0.17 | 0.5 | +0.03 | 0/30 | 0.19 | 0.36 (−4.6 dB) |
| GT slice of the frame's own plane (oracle, not a hop) | 0.46 | 8 | +8.9 | 30/30 | 0.74 | |

**Fail** against the pass bar (≥ +1 dB in ≥ 70 %), even with a perfect seed: one hop across the slice gap carries no
usable reweighting signal. Strong reweighting does move weight toward the target phase (mass-near 0.18 → 0.32–0.36) yet
costs ~4.6 dB, while the same concentration on the own-plane oracle gains +8.9 dB — so the seed match picks frames for
something other than phase as well. Hypothesis (UNVERIFIED, |dz| not recorded): through-plane breathing makes a
plane-p frame displaced toward the reference plane look like the seed, so the match selects wrong-z frames.
Consequence: with the docs/141–142 nulls, iterative correction by cross-plane propagation has no live path here.

## 8. Step 5: T1 vs CTRL to 6500 steps, full eval (MEASURED)

Jobs 65286932 (T1) / 65286933 (CTRL) COMPLETED (24.4 / 23.8 h). best.pt = best training-val step: T1 5500 (30.68 dB),
CTRL 4000 (30.65). Eval `latent/iter_eval.sh` (PASSES=1; mode 'ft' runs one pass), jobs 65346006–07, outputs
`temp/owned1/iter_eval3/{t1_xref,ctrl_ft}`; R and t_ft rows from docs/141 (`temp/owned1/iter_eval{,2}/`). Gates
`latent/scripts/t1_gates.py` (same stats as `latent/scripts/trunk_gates.py`) → `temp/owned1/iter_eval3/gates.json`.
Test: 20 subjects, af60 and hrv60 averaged per subject; EF on 40 bundles. m60 heart PSNR, dB:

| arm | val 90 | test 20 | \|dEF\| pp | slope | VTC NMAE % | holes |
|---|---|---|---|---|---|---|
| R | 29.01 | 31.09 | 2.59 | 1.00 | 5.00 | 0 |
| t_ft (docs/141 §6) | 29.52 | 31.70 | 2.93 | 1.02 | 4.88 | 0 |
| CTRL | 29.53 | 31.68 | 2.92 | 1.03 | 4.87 | 0 |
| **T1** | **29.56** | **31.72** | 2.87 | 1.03 | **4.81** | 0 |

Paired per subject (mean, bootstrap 95 % CI, fraction > 0, fraction ≥ +0.3 dB):

| contrast | val 90 | test 20 |
|---|---|---|
| T1 − CTRL | +0.03 [−0.03, +0.08], 57 %, 12 % | +0.04 [−0.01, +0.09], 60 %, 0 % |
| CTRL − t_ft (seed/recipe repeat) | +0.01 [−0.04, +0.06], 50 %, 8 % | −0.02 [−0.05, +0.01], 45 %, 0 % |
| T1 − R | +0.55 [+0.36, +0.74], 72 %, 57 % | +0.64 [+0.51, +0.78], 100 %, 95 % |
| CTRL − R | +0.52 [+0.32, +0.73], 71 %, 52 % | +0.59 [+0.46, +0.75], 100 %, 80 % |

Gates T1 vs CTRL: margin **FAIL** (12 % ≥ +0.3 dB, need 70 %); |dEF| 2.87 ≤ R + 0.3 = 2.89 pass (barely); slope 1.03
pass; VTC NMAE 4.81 ≤ 5.00 pass; holes pass. **Verdict: NO-GO.** T1 ties its control within the CTRL − t_ft
repeat noise; every gain over R is the blocks-12–23 fine-tune, as in docs/141 §6.

Confidence at best.pt (MEASURED, `probe_conf_dist`, same 30 episodes, `temp/owned1/iter2/conf_best/`):

| arm | phase ρ | weighted \|dφ\| bins | mass ±0.5 bin | n_eff | weighted \|dz\| mm | ρ_dz |
|---|---|---|---|---|---|---|
| R | 0.305 | 2.02 | 0.23 | 17.0 | 0.77 | 0.66 |
| CTRL | 0.360 | 1.90 | 0.24 | 9.5 | 0.17 | 0.54 |
| T1 | 0.347 | 1.90 | 0.25 | 9.8 | 0.18 | 0.58 |

(uniform: |dφ| 3.00, mass 0.08; best available |dφ| 0.08.) The confidence pass bar (ρ ≥ CTRL + 0.1, |dφ| ≤ CTRL − 0.3)
fails at the end too: T1 − CTRL ρ −0.013, |dφ| −0.006. What fine-tuning bought is breathing (weighted |dz| 0.77 → 0.17
mm, n_eff 17 → 10), not phase (|dφ| 2.02 → 1.90 against 0.08 available). ~~Cross-attending the reference with a
reconstruction loss does not teach phase ranking.~~ VOID: T1's XRef was dead (§9); the CTRL statements stand.

## 9. Audit (5 agents, 2 rounds): T1 never trained; what survives

Reports: scratchpad `a1_impl … a5_stats.md`, `r2_A … r2_E.md` (session-local). Brief stated the gating-free premises.

**T1 was dead (MEASURED).** `latent/scripts/probe_xref_dead.py` on t1_xref step500 / step1000, 2 val episodes: XRef
pre-tanh logit |o| 1976–2432 on every patch of every frame, 100 % beyond the tanh's saturation point; offset std across
the K frames = 0.000, so softmax_K(c + const) = softmax_K(c) and T1 computes exactly CTRL; XRef gradient norm 0.0 in
both bf16 autocast and fp32 (not a precision bug); GELU pre-activation std ~900. Adam exp_avg of all 12 XRef tensors
at last.pt = 4.2e-45 (denormal floor) while the rest of the model's moments are live; the logged XRef weight rises to
0.00654 at step 310 then follows pure weight decay (A, replayed to 5 significant figures). The matched-step
T1 − CTRL +0.04…+0.13 dB is therefore trajectory noise from the first ~300 steps — a measured noise floor (E).
Root cause (UNVERIFIED, B): the frame-constant component of the offset has zero loss gradient (softmax shift
invariance), so nothing restrains it; with lr 1e-3 Adam on an unscaled 3·2048-d LayerNorm concat it drifted to
saturation at the end of warmup (step ~325).

**Docs/141 feedback modules were live (MEASURED):** last.pt Adam exp_avg max of the new parts: t_iter 7.6e-7–9.6e-6,
t_inter 3.6e-13–2.2e-6, t_conf 5.4e-6 (vs 4.2e-45 for T1). Their ties with ZERO stand.

| claim | status |
|---|---|
| docs/141 GT-free feedback = ZERO (learned, live), set-probe residual null | **stands** (feedback vs the model's own vote) |
| GATE 1 (§3) | stands, scoped to a consensus-\|E\| hand rule; near-guaranteed by construction (B) |
| CTRL fixes breathing, not phase; §1 / §3b / §6 descriptives | stands |
| §5 / §8 T1 results, "reference cross-attention can't teach phase", "T1 = CTRL on every plane" | **VOID** |
| §7 "no cross-plane propagation path" | over-stated: raw L1 on a 179 mm mostly-background crop, \|dz\| unlogged, Δz ignored, run on R not CTRL |
| §4 "feedback ruled out as an amplifier", "information limit" wording | over-stated: only consensus E tested; measured ρ are lower bounds (D) |
| 70 % / +0.3 dB gate | unfit as evidence: needs ~+0.44 dB uniform effect, would fail CTRL − R's real +0.52 dB (E) |

**Converged plan (all five agents):**
1. **E1, breathing-controlled one-hop, frozen (~1 GPU-h).** CTRL as base; log |dz|; GT-free heart-centred crop;
   score residualised on c within plane; GT seed = ceiling. Pass (GT seed): partial ρ_φ|dz ≥ 0.4, distance-1 ΔPSNR ≥
   +0.5 dB, ≥ 60 % of subjects ≥ +0.3 dB.
2. **E2, fixed T1 vs CTRL to step 1000 (~6 h/arm).** Changes: offset centred over the K frames before any bound (kills
   the dead direction by construction); bounded cosine score with zero-init gain instead of MLP→C_MAX·tanh; fp32 XRef,
   LayerNorm + projection before attention; local attention (each patch to a 5×5 reference window, no GT); new-part lr
   1e-4, 1000-step warmup, no weight decay on the gain; liveness log every 10 steps (grad norm, across-frame offset
   std, saturated fraction) with auto-abort; fault-injected test (the old tanh path must fail it). Pass: offset-only
   ρ_φ ≥ 0.1, within-checkpoint full − XRef-off ≥ +0.1 dB (CI > 0), and the probe_conf_dist bar. Optional second arm:
   + anchor-held-out reference-plane loss (D).
3. **E3 only if E1 or E2 passes:** reference-anchored iteration — pass k cross-attends the current reconstruction of
   the reference / neighbouring planes (lightweight T2), BPTT with loss on the final pass, vs a ZERO control.
   Pass: final − pass 1 ≥ +0.3 dB, CI > 0.

**E1 result (MEASURED, `latent/scripts/probe_onehop2.py`, `temp/owned1/iter2/onehop2/`, CTRL best.pt, same 30
episodes, distance-1 planes, baseline heart PSNR 32.81 dB, mass-near 0.21, weighted |dz| 0.09 mm):**

| seed | partial ρ_φ\|dz (residualised / raw score) | best α | ΔPSNR | ≥ +0.3 / ≥ +1 dB | weighted \|dz\| mm at best α / at α 4 |
|---|---|---|---|---|---|
| CTRL's own reference-plane vote (GT-free) | 0.26 / 0.40 | 1 | **+0.22** | 37 % / 23 % | 0.15 / 3.03 |
| GT reference slice (ceiling) | 0.29 / 0.44 | 2 | **+0.46** | 47 % / 33 % | 0.47 / 3.06 |
| GT own-plane slice (oracle) | 0.23 / 0.56 | 4 | +8.89 | 87 % / 83 % | 0.42 / — |

Pre-registered bar (residualised partial ρ ≥ 0.4, ≥ +0.5 dB, ≥ 60 %): **narrow FAIL** (GT seed +0.46 dB, 47 %). But
the §7 null (+0.01 / +0.03 dB) was the confound: with CTRL's breathing-corrected base and a heart-centred crop the
same crude hand rule gains +0.22 dB GT-free (7 of 30 subjects ≥ +1 dB) and +0.46 with a perfect seed. The raw match
score carries phase beyond breathing (partial ρ 0.40–0.44); residualising on c removes part of it (c already carries
some phase), so that bar was mis-specified. The failure mode is visible: at α ≥ 4 weighted |dz| jumps 0.1 → 3 mm and
PSNR falls — strong matching selects breathing-displaced frames (confirms §7's hypothesis). So a cross-plane
reference signal EXISTS but a fixed rule cannot separate it from breathing; a learned comparison (E2) can use both.

## 10. Gather loss was never in the vote model (found 2026-11-05)

MEASURED: the CardioStitch 224 init (`scratch/logs/210823345_burst1noreg224dmax15_curatedv2`) trained with
`gather_weight` 0.5; R (`temp/owned1/vote/R_v2`, `latent/train_splat.py`) and every arm built on it (docs/141 §3–6, T1,
CTRL, xref2) use L1 + 0.5·heart L1 only — the latent-fusion loss (docs/135 "Loss"), with no recorded decision to drop
gather. Gather (docs/37) restores the through-plane placement gradient that the splat's ÷coverage flattens, i.e. it
supervises Δ for breathing, not the confidence. Added `--gather-w` to `latent/train_splat.py` (`gather_loss`: training/
loss.py's formula on every frame, unweighted by c; verified equal to the reference formula on random inputs, gradient
reaches Δ) and arm `RG` to `latent/vote_train.sh`. User-requested paired arms, same recipe / seed / tree, 30k steps:
`R_rerun` (job 65473007, the control) and `R_gather` (job 65473008). Smoke (10 steps): gather ≈ 0.06, 16.6 GB.

Per-frame weight figure (`latent/scripts/fig_conf_vs_phase.py` → `figs/142_conf_vs_phase.png`, 30 val, non-reference
planes): share of vote weight within ±0.5 frame of the target phase — uniform 8 %, R 16 %, fine-tuned R 18 %; on an
example plane both concentrate on one contiguous ~30-frame window (UNVERIFIED: the low-breathing part of the breath),
not on the ~6 target-phase frames (one per beat).

Per-plane figures `figs/142_conf_planes_s{6,10,20,32,50,70}.png` (`latent/scripts/fig_conf_planes.py`): strongly
subject-dependent. s20 / s70 (and s50's middle planes): tight clusters centred on the target-phase frames about once per
beat, some beats skipped (on-phase 23–58 % per plane); s32: beat-locked clusters starting at the target and trailing
5–8 frames; s6 / s10: one broad block — MEASURED on s6 plane 3 as the low-breathing frames (top-30 weight |dz| 0.41 mm vs
11.97 for the rest). The pooled ±0.5-bin "on-phase" share undercounts centred-but-2–3-frame-wide clusters.

Does Δ warp off-phase frames toward the target (MEASURED, `latent/scripts/probe_delta_phase.py`,
`temp/owned1/iter2/delta_phase/`, frozen R, same 30 episodes, non-reference planes, only frames with |dz| < 1 mm,
n = 7123): per frame, heart error vs the target GT without the warp (e_raw) and at its Δ landing points (e_warp):

| \|dφ\| (frames) | 0–0.5 | 1–1.5 | 2–2.5 | 3–3.5 | 4–4.5 | 5.5–6 |
|---|---|---|---|---|---|---|
| error reduction by Δ | −6.5 % | +4.9 % | +8.6 % | +10.8 % | +12.0 % | +13.2 % |
| frames improved | 42 % | 79 % | 87 % | 90 % | 91 % | 89 % |
| mean \|Δ_xy\| (mm) | 0.23 | 0.39 | 0.66 | 0.91 | 1.13 | 1.43 |

So Δ does transport off-phase frames toward the target phase — the warp grows with phase distance and helps ~90 % of
far frames — but closes only ~13 % of their error (far frames after the warp still ~6× the on-phase error, 0.055 vs
0.009). Partial phase correction by Δ + phase-locked weights on some subjects; neither alone explains R's EF.

### 10b. R + gather vs its R rerun (MEASURED, jobs 65473007/8, 30k steps, test 20 subj, af60/hrv60 averaged, `temp/owned1/iter_eval3/R_{rerun,gather}`)

| arm | heart PSNR af60 / hrv60 | \|dEF\| | bias | VTC NMAE | Dice LV ES | EF slope af60 / hrv60 |
|---|---|---|---|---|---|---|
| R (R_v2) | — | 2.59 | −1.81 | 5.00 | 0.941 | 1.00 / 0.99 |
| R_rerun (same recipe) | 30.68 / 30.74 | 2.41 | −0.53 | 5.65 | 0.939 | 1.06 / 1.04 |
| R_gather (+ gather 0.5) | 31.00 / 31.02 | 2.93 | −1.96 | 5.34 | 0.937 | 1.02 / 1.01 |

Paired R_gather − R_rerun: |dEF| +0.52 pp (median +0.16, 8/20 better, 95 % bootstrap CI −0.28…+1.61), VTC NMAE
−0.31 pp (median −0.15, 12/20 better, CI −0.79…+0.15), heart PSNR +0.3 dB. **Gather is a tie on EF/VTC** (both CIs
span 0). Seed-level noise is as large: R vs its rerun differ by 0.65 pp NMAE and 1.3 pp bias with the same recipe.
Dropping gather from R did not cost EF/VTC measurably; it is not the missing lever.

## 11. Fixed T1 (xref2) at step 1000 (MEASURED, `probe_conf_dist`, `temp/owned1/iter2/conf1000_fix/`, same 30 episodes)

Jobs 65460470 (new-part lr 1e-4) / 65460471 (lr 1e-3), vs the existing ctrl_ft (same seed / recipe). Live throughout
(new-part gradient > 0 at every logged step; across-frame offset std 0.008 / 0.09 at step ~1000, rising).

| arm @1000 | phase ρ | weighted \|dφ\| | mass ±0.5 | n_eff | weighted \|dz\| mm | train-val heart PSNR |
|---|---|---|---|---|---|---|
| R | 0.305 | 2.02 | 0.226 | 17.0 | 0.77 | 30.00 |
| CTRL | 0.341 | 1.93 | 0.236 | 10.8 | 0.19 | 30.35 |
| xref2 lr 1e-4 | 0.315 | 1.95 | 0.233 | 11.3 | 0.19 | 30.49 |
| xref2 lr 1e-3 | 0.335 | 1.95 | 0.232 | 11.6 | 0.21 | 30.28 |

Bar (ρ ≥ CTRL + 0.1 AND |dφ| ≤ CTRL − 0.3): **FAIL at step 1000** for both — a live reference comparison, trained with
the reconstruction loss for 1000 steps, has not improved phase ranking. Unlike T1, this one is a real test (offset varies
across frames, gradient alive); the offsets are still small (≤ 0.09 logit std), so a later-step effect is not excluded.

Oracle confidence → EF / VTC (`latent/eval_oracle_ef.py`, `latent/oracle_ef.sh`; noise 0 / 1 / 2 → ρ 1.0 / 0.71 / 0.45),
outputs `temp/owned1/iter_eval3/oracle_n*`.

### 11a. Exact-phase oracle (noise 0, α 4) vs R, test 20 subjects, af60/hrv60 averaged per subject (MEASURED)

| | R | oracle n0 | paired Δ (mean / median) | oracle better |
|---|---|---|---|---|
| \|dEF\| pp | 2.59 | 2.11 | −0.48 / +0.28 | 9/20 |
| EF bias pp | −1.81 | +1.59 | sign flips (under- → over-contraction) | — |
| VTC NMAE % | 5.00 | 2.43 | −2.57 / −2.53 | **20/20** |
| EF slope (af60 / hrv60) | 1.00 / 0.99 | 0.99 / 0.95 | | |
| Dice LV ES (af60 / hrv60) | 0.940 / 0.941 | 0.959 / 0.967 | | |

Perfect phase confidence halves VTC error in every subject. It does NOT improve |dEF| for the typical subject: the mean
gain comes from the two outliers (P028 8.7 → 1.9, A5Q1W8 8.8 → 2.0); the median subject gets worse (+0.28 pp) and the
bias flips to over-contraction. So **EF headroom from confidence ≈ the two outliers; VTC is where confidence pays**.

### 11b. Graded oracle (MEASURED, same protocol; paired vs R)

| arm (ρ) | \|dEF\| | median Δ\|dEF\| | better | bias | VTC NMAE | Δ NMAE | better |
|---|---|---|---|---|---|---|---|
| R | 2.59 | — | — | −1.81 | 5.00 | — | — |
| noise 2 (0.45) | 1.91 | −0.47 | 11/20 | +0.05 | 4.28 | −0.72 | 19/20 |
| noise 1 (0.71) | 1.83 | −0.37 | 12/20 | +0.67 | 3.69 | −1.32 | 19/20 |
| noise 0 (1.0) | 2.11 | +0.28 | 9/20 | +1.59 | 2.43 | −2.57 | 20/20 |

VTC NMAE falls monotonically with ρ (in nearly every subject), so any real improvement in phase ranking should show up
in VTC. |dEF| moves by < 0.5 pp at the median and is non-monotonic: an EF that tracks the GT within ~2 pp is already
near this pipeline's noise floor (UNVERIFIED: ~1.4 pp oracle-1-frame floor, from the lever debate). Target for a confidence model: VTC, with ρ 0.45 →
−0.7 pp NMAE as the first measurable bar.

### 11c. Fixed T1 at step 6500 (final; MEASURED, `temp/owned1/iter2/conf6500_fix/`, same 30 episodes, `last.pt`)

| arm @6500 | phase ρ | weighted \|dφ\| | mass ±0.5 | n_eff | weighted \|dz\| mm | heart PSNR | paired vs CTRL (≥ +0.3) |
|---|---|---|---|---|---|---|---|
| R | 0.305 | 2.02 | 0.226 | 17.0 | 0.77 | 30.00 | |
| CTRL | 0.344 | 1.90 | 0.244 | 9.6 | 0.16 | 30.52 | |
| xref2 lr 1e-4 | 0.343 | 1.90 | 0.244 | 9.6 | 0.17 | 30.55 | +0.035 dB (2/30) |
| xref2 lr 1e-3 | 0.346 | 1.90 | 0.244 | 9.6 | 0.16 | 30.55 | +0.032 dB (2/30) |

**Step-3 bar FAILS at the end of training** (Δρ ≤ +0.002 vs the +0.1 bar; Δ|dφ| 0.00 vs −0.3). The module stayed live
(gradient > 0 throughout) but the reconstruction loss drove its across-frame offset to only 0.02 / 0.05 logit std,
i.e. it learned to stay out of the way. With a live, non-saturated frame↔reference comparison, the recon loss does not
teach phase ranking at this scale. Per the goal's gating, the step-5 eval is not run (no arm passed the confidence
bar; val PSNR already ties).

### 11d. Step 5 eval of the fixed T1 (MEASURED, 90 val + 40 test, `temp/owned1/iter_eval3/{t1fix_lr1e-3,t1fix_lr1e-4,ctrl_ft}`, `gates_t1fix_*.json`)

| arm | val PSNR | test PSNR | T1 − CTRL val (CI; ≥ +0.3) | T1 − CTRL test (CI) | \|dEF\| | slope | VTC NMAE | holes |
|---|---|---|---|---|---|---|---|---|
| R | 29.01 | 31.09 | | | 2.59 | 1.00 | 5.00 | 0 |
| CTRL | 29.53 | 31.68 | | | 2.92 | 1.03 | 4.87 | 0 |
| xref2 lr 1e-3 | 29.55 | 31.69 | +0.024 (−0.005…+0.055; 3 %) | +0.016 (−0.007…+0.036) | 2.89 | 1.03 | 4.86 | 0 |
| xref2 lr 1e-4 | 29.55 | 31.67 | +0.016 (−0.015…+0.050; 6 %) | −0.011 (−0.030…+0.008) | 2.96 | 1.02 | 4.91 | 0 |

Gates (both arms): margin ≥ +0.3 dB in ≥ 70 % **FAIL**; |dEF| ≤ R + 0.3 (2.89) **FAIL** for both (2.89 / 2.96, the
same as CTRL's 2.92 — a fine-tuning effect, not T1); slope, NMAE, holes pass. **Fixed T1: NO-GO**, identical to CTRL.

## 12. Status of goal 5 (2026-11-07)

Every gate on the path to a step-5 eval has failed: GATE 1 (§3, feedback beyond an anchor −0.03…0.00 dB), T1 (§5/§8,
void per §9), E1 one-hop (§9, narrow fail: +0.22 dB GT-free, +0.46 GT seed vs the +0.5 bar), fixed T1 / E2 (§11c, ties
CTRL at 6500 steps; step-5 eval §11d NO-GO: T1 − CTRL +0.02 / −0.01 dB test, |dEF| = CTRL). The §9 plan makes E3 (reference-anchored plane-by-plane iteration: pass k cross-attends the
current reconstruction of the reference / neighbouring planes, BPTT, loss on the final pass, vs ZERO) conditional on
E1 or E2 passing; neither did. The gather loss (§10b) is not a lever either. What the measurements leave standing:
(a) a cross-plane signal exists but is small (E1 ceiling +0.46 dB per hop with a perfect seed); (b) the reconstruction
loss does not teach a live reference comparison to rank phase (§11c), which E3 would also rely on; (c) phase-correct
confidence is worth −2.6 pp VTC NMAE (§11a). Running E3 anyway is a user decision against its own pre-registered gate.
User's choice (2026-11-08): run a frozen multi-hop probe first (§13).

## 13. Multi-hop propagation probe (MEASURED, `latent/scripts/probe_multihop.py`, `temp/owned1/iter2/multihop/`, base CTRL, same 30 val episodes)

The E1 hand rule applied hop by hop outward from the reference: each frame on a plane at distance h is scored by its
match to the inward neighbour (h − 1), c += α · score, whole volume re-voted, next hop. Seed `own` = the current
(already re-voted) reconstruction of the neighbour — GT-free propagation; `GT` = that neighbour's GT slice (per-hop
ceiling). Heart PSNR pooled over all non-reference planes, paired vs CTRL per subject.

| seed | best α | gain mean / median dB | ≥ +0.3 dB | > 0 | by distance 1 / 2 / 3 / 4 / 5 / 6 |
|---|---|---|---|---|---|---|
| own (GT-free) | 0.25 | +0.02 / +0.03 | 3 % | 57 % | +0.12 / +0.02 / +0.04 / −0.03 / −0.01 / −0.07 |
| own, α 0.5 | | +0.02 / +0.06 | 23 % | 53 % | +0.19 / +0.04 / +0.06 / −0.11 / −0.04 / −0.26 |
| GT (ceiling) | 1 | +0.36 / +0.26 | 43 % | 77 % | +0.45 / +0.63 / +0.43 / −0.03 / −0.03 / −0.76 |

**Pass bar (own: ≥ +0.3 dB in ≥ 50 %): FAIL** (best 23–27 % at any α, mean ≤ +0.02 dB). The GT-free signal decays to
≈ 0 after the first hop: each re-voted plane is still a phase blend, so seeding the next hop from it carries almost no
phase information outward. Even a perfect per-hop seed gains only +0.36 dB pooled (43 % of subjects ≥ +0.3) and
hurts beyond distance 3, where the neighbour slice no longer resembles the frame's anatomy. Propagation as a hand rule
has no headroom a learned version could plausibly scale to the step-5 bar (+0.3 dB in 70 %).

## 14. Is the direction closed? 3-agent debate + per-subject test-time fit (2026-11-08)

User asked for a debate and, before closing, a simple reason why it cannot work. Prosecutor / defender / auditor
(read-only; brief in the session scratchpad). Numbers below re-checked against the JSON.

- **Feedback against the model's own vote is closed — structural (MEASURED, `anchor/summary.json`).** E = frame − vote
  only measures agreement with the current weighting, so reweighting by it acts as a temperature: it can sharpen but
  never reorder. Signature: the harm grows with feedback strength AND with anchor quality (β 2 → 80: R −0.01 → −0.20 dB;
  ρ 1.0 anchor −0.03 → −1.14 dB). A signal with new ranking information would do the opposite. Auditor: no wiring bug
  (`probe_anchor.py:110-111` recomputes E every pass; the GT-error source through the same `feedback()` gains +8.6 dB).
- **The only target information is one still slice that pass 1 already reads**, and it does not travel: different anatomy
  8–12 mm away caps cross-plane matching at +0.46 dB (one hop, perfect seed) and it is gone after hop 1 GT-free (§9, §13).
  The remaining error is structured (whole-frame systole / filling confusions): tokens rank phase at ρ 0.42 for +0.08 dB,
  whereas ρ 0.45 from random noise is worth +1.05 dB (docs/141 §5).
- Auditor caveats that narrow (not overturn) the cross-plane nulls: fixed central crop, in-plane-only matching (Δz
  ignored), leave-one-out E only at R's own anchor. A label-supervised fine-tune would separate an information limit
  from a learning limit but puts labels in a loss (FORBIDDEN) and is not iterative — not run.
- **Defender's untested path: per-subject test-time fit** (`latent/scripts/probe_ttt.py`, `temp/owned1/iter2/ttt/`,
  base CTRL, same 30 episodes). c' = c + z·w, z = R's frame tokens PCA'd per subject (8 dims), one w per subject shared
  by all planes; w by 60 Adam steps on the anchor-held-out reference-plane reconstruction error (GT-free). Ceiling arm:
  w by ridge on the reference plane's true |dφ| (labels, measurement only). Heart PSNR pooled over non-reference planes:

  | arm | gain mean / median dB | ≥ +0.3 dB | > 0 | ref-plane mass ±0.5 (base 0.190) |
  |---|---|---|---|---|
  | test-time fit (GT-free) | −0.03 / +0.01 | 20 % | 57 % | 0.198 |
  | random w (same norm) | −0.17 / −0.09 | 3 % | 40 % | 0.186 |
  | label-fit ceiling, best α 0.25 | −0.03 / −0.02 | 0 % | — | 0.197 |
  | label-fit ceiling, α 4 | −1.37 / −1.19 | 17 % | — | 0.268 |

  **FAIL, dead at its own ceiling:** a rule fitted with the TRUE phase on the reference plane raises that plane's
  on-phase mass (0.19 → 0.27) but transfers to the other planes at ρ 0.16 and only hurts them. GT-free fit loss drops
  by 0.002 (≈ 7 %) and the gain is noise. Caveat: the rule lives in 8 per-subject PCA dims of frozen tokens.

**Verdict: closed, for one reason.** The target phase is shown in one slice; what "this phase" looks like in a frame
depends on the plane's anatomy, so knowledge learned or matched on the reference plane does not carry to the others,
and re-comparing frames to the model's own blend only reinforces the blend. Iteration has no new information to use.

**Goal 5 CLOSED — not achieved (user decision, 2026-11-08).** No arm met the step-5 gates; iterative correction of the
vote model is dropped. Open lever (not iterative): phase-correct confidence is worth up to −2.6 pp VTC NMAE (§11a), but
no learned confidence under the premises has captured any of it.

## 15. ENS-style corrector on Δ (placement): debate + Stage A/B probes (goal 6, 2026-11-12 → 11-14)

Figure: `figs/142_headroom.png` — the same in-trunk corrector (loop / inter, docs/141 §6) given the GT error reaches
+14.6 / +14.5 dB over its ZERO, given its own error −0.03 / −0.04 dB (MEASURED, end-of-training val).

### 15a. Debate (5 agents, 2 rounds; ENS = arXiv 2606.27354)

The user's proposal: keep R frozen, add an ENS-style corrector that reads [frames, error vs current reconstruction]
and outputs updated c and Δ, iterated. Unanimous verdict: do not build it as proposed (the advocate ended at ~5 %).
- CITED: ENS's residual (the PDE residual) is computable without the solution and is zero only at the truth; ENS
  never ablates a learned / approximate residual, and its zero-field ablation stalls (Fig 7) — the analogue of our
  ITER = ZERO. Prop 1 / Remark 2: error along the residual's null directions stays at the predictor's value.
- MEASURED (docs/141–142): our GT-free error (frame − own vote) is the same whatever the target is, so it acts as a
  temperature on the current weights (§14); the reference residual r_ref has zero Jacobian off the reference plane.
- The one lever no probe had touched: correcting **Δ** (placement) once c is good — every anchor probe (§3) changed
  only c. Adopted as goal 6: a frozen Δ-ceiling probe first (Stage A), then its GT-free version (Stage B), training
  only on an explicit go.

### 15b. Method (`latent/scripts/probe_delta.py` val; `latent/eval_delta_ef.py` + `latent/delta_ef.sh` test)

Frozen R. Δ' = Δ_R + CAP·tanh(up(φ)/CAP), φ a per-frame 3-channel 32×32 control grid (mm, init 0, bicubic up to 256),
CAP 6 mm. 30 passes; each re-votes with c fixed (no grad), then one Adam step on φ of the vote-weighted, heart-masked
mean |I_f − Y(landing_f(Δ'))|. Arms: ZERO (no passes), ORACLE-Δ (Y = GT volume), SELF-Δ (Y = current vote, GT-free),
SHUF (SELF with frames permuted within plane), ORACLE_V (direct |V − GT|, sanity). lr tuned once on 5 subjects at
ρ 0.71 over {0.05, 0.2, 0.8} (a first grid 0.05–0.2 had ORACLE's best at its top edge): ORACLE 0.2, SELF / SHUF 0.05.
Confidence: the ρ 0.71 oracle anchor (c0 − 1.0·(|dφ| + std·noise), measurement only) or R's own c. Val: the 30
stratified episodes (seed 777+vi, N=60). Test: the eval_oracle_ef protocol (20 subjects × af60 / hrv60, every frame
a target; c identical to `iter_eval3/oracle_n1` by crc32 seed); ZERO recomputed by the same script for pairing (the
old oracle_n1 run differs by 0.1 dB; today's script is deterministic). nnU-Net segs kept under each arm's `ef_seg/`.

### 15c. Stage A — placement ceiling at a good confidence: PASS (MEASURED)

Val, 30 subjects, paired vs ZERO (`temp/owned1/iter2/delta_probe/summary.json`), dB [95 % CI]:

| anchor (ZERO) | ORACLE-Δ | SELF-Δ | SHUF | ORACLE_V |
|---|---|---|---|---|
| ρ 0.71 (32.7 dB) | **+2.48** [2.00, 2.95], 83 % ≥ +1 dB | −2.46 [−3.05, −1.94], 0 % ≥ +0.3 | −5.31 | +2.93 |
| R's c (30.0 dB) | +3.63 [3.21, 4.09], 97 % ≥ +1 dB | −1.37 [−1.79, −0.98], 0 % ≥ +0.3 | −2.94 | +4.23 |

Sanity: ORACLE's GT residual falls 0.0186 → 0.0100 (ρ 0.71); shifts 0.6 / 0.6 / 1.0 mm (x / y / z, weighted);
holes 0 in every arm; ORACLE still rising at pass 30 (+0.47 / +2.06 / +2.48 dB at passes 1 / 10 / 30); SELF negative
from pass 1 and steadily worse (−0.10 / −1.02 / −2.46), its GT residual flat (0.0202 → 0.0197).
GATE A (PSNR, ≥ +1 dB in ≥ 60 %): **PASS** (83 %).

Test, ρ 0.71, 20 subjects (af60 / hrv60 averaged per subject), ORACLE-Δ vs ZERO
(`temp/owned1/iter2/delta_ef/{zero_n1,oracleD_n1}`):

| | ZERO | ORACLE-Δ | paired Δ [95 % CI] |
|---|---|---|---|
| VTC NMAE | 3.69 % | 1.74 % | **−1.95 pp** [−2.23, −1.67], 20/20 ≤ −0.3 |
| \|dEF\| | | | −0.34 pp [−0.94, +0.28] |
| EF slope af60 / hrv60 | 0.98 / 0.96 | 1.03 / 1.02 | |
| m60 heart PSNR af60 / hrv60 | 33.22 / 33.41 | 35.27 / 35.38 | ≈ +2.0 dB |
| LV Dice ED / ES (af60) | 0.966 / 0.947 | 0.980 / 0.962 | |

GATE A (VTC, ≤ ZERO − 0.3 pp in ≥ 14/20): **PASS** (20/20). Placement headroom is real: with a good confidence and a
residual that is zero only at the truth, correcting Δ halves the VTC error.

### 15d. Stage B — GT-free SELF-Δ at R's c: FAIL (MEASURED)

Test, 20 subjects, rhythms averaged (`temp/owned1/iter2/delta_ef/{zero_R,selfD_R}`; t_ft = `temp/owned1/iter_eval2/t_ft`).
zero_R reproduces R (VTC 5.00 %, |dEF| 2.60 pp, m60 31.07 / 31.10 dB; docs/141 §6: 5.00 / 2.59 / 31.09).

| | zero_R | t_ft | SELF-Δ | GATE B bar | |
|---|---|---|---|---|---|
| VTC NMAE % | 5.00 | 4.88 | 5.39 | ≤ 4.58 | ✗ |
| \|dEF\| pp | 2.60 | 2.93 | 3.74 | ≤ 2.89 | ✗ |
| EF slope af60 / hrv60 | 1.00 / 0.99 | 1.02 | 0.99 / 0.97 | 0.95–1.05 | ✓ |
| m60 PSNR af60 / hrv60 | 31.07 / 31.10 | 31.74 / 31.65 | 29.39 / 29.42 | ≥ +0.3 dB val | ✗ (val −1.37) |
| holes | 0 | 0 | 0 | not worse | ✓ |
| SELF > SHUF (val) | | | −1.37 vs −2.94 | | ✓ (both harmful) |

Paired SELF − zero_R: VTC +0.39 pp [0.20, 0.63] (4/20 better), |dEF| +1.15 pp [0.56, 1.76]. SELF − t_ft: VTC +0.51
[0.23, 0.84] (3/20), |dEF| +0.81 [0.15, 1.47]. **GATE B FAILS:** GT-free Δ correction worsens every lead metric.
Ops note: SELF-Δ shard 0 died with an empty log (cause unknown); its 20 bundles were rerun as nshard-4 shards 0 / 2
(same code, deterministic, finished bundles skipped).

### 15e. Reading (HYPOTHESIS unless marked)

The residual decides, not the parametrisation: the same φ field, optimiser and passes gain +2.5 dB / −1.95 pp VTC
against the GT and lose −1.4 to −2.5 dB against the vote (MEASURED). Against its own vote, each frame is pulled to
agree with the phase blend — SELF's GT residual does not fall (MEASURED) — so Δ moves frames toward the blend,
blurring the target phase: §14's temperature effect acting on placement instead of confidence. SHUF (wrong frames)
is worse still, so the self signal is not pure noise; it points at the wrong target. A trained δΔ corrector (blocks
12–23 + head, β 0.05) would read the same residual; nothing here suggests it can learn a GT-like signal from it
(UNVERIFIED — not trained, per goal 6's ask-before-training rule).

**Goal 6 status (2026-11-14):** Stage A PASS (placement headroom −1.95 pp VTC at ρ 0.71), Stage B FAIL. The
single-volume ENS-style corrector with a GT-free self residual is closed on frozen R; training a δΔ corrector awaits
the user's decision. Open: a GT-free residual that is zero only at the truth (e.g. the whole-cine multi-slot error,
which needs a premise change — user's call).

### 15f. Trained ENS correctors dres / dcres: FAIL (MEASURED, user-approved training 2026-11-14 → 11-17)

**Method.** `latent/trunk_corrector.py` kinds `dres` (Δ only) and `dcres` (Δ and c): a trainable copy of R's blocks
12–23 + head (335.3M trainable, 0.31M new) reads the self error injected at block 11 and updates
Δ ← Δ + β(Δ_copy − Δ_R) (dcres also c ← c + β(c_copy − c_R)), β = 0.05, sums in fp32; zero update at init.
`latent/train_trunk_iter.py --kind {dres,dcres} --n-iter 5 --n-iter-rand 1,5`, 4000 steps, `latent/trunk_train.sh`
(spgpu2), arms SELF (own error) and ZERO (error input zeroed = same capacity, no feedback). Outputs
`temp/owned1/iter2/t_{dres,dcres}_{self,zero}`. Test: `latent/trunk_test_ef.sh` (`latent.eval_iter test`, 5 passes =
the trained count, fixed before test; β read from `args.json`) → nnU-Net (masks kept in `test_ef/<run>/ef_seg`).

**Val (30 subjects, training-val m60 PSNR, R = 30.00 dB, step 4000):**

| arm | pass 2 | pass 5 | pass 8 |
|---|---|---|---|
| dres SELF | 30.18 | 30.29 | 30.23 |
| dres ZERO | 30.11 | 30.22 | 30.16 |
| dcres SELF | 30.19 | 30.01 | 29.73 |
| dcres ZERO | 30.24 | 30.36 | 30.40 |

dres SELF − ZERO stayed +0.05 to +0.13 dB over steps 1000–2500 with ≤ 4/30 subjects ≥ +0.3 dB. dcres SELF peaks
at pass 2, then falls below R; dcres ZERO > SELF at every val step 500–4000. Holes 0 everywhere.

**Test dres (20 subjects, rhythms averaged per subject; 95 % bootstrap CI; `test_ef/t_dres_{self,zero}`):**

| arm | VTC NMAE % | \|dEF\| pp | m60 PSNR |
|---|---|---|---|
| dres SELF | 4.91 | 2.69 | 31.22 |
| dres ZERO | 4.88 | 2.79 | 31.22 |
| t_ft | 4.88 | 2.93 | 31.70 |
| zero_R (R) | 5.00 | 2.60 | 31.09 |

SELF − ZERO: VTC +0.03 [−0.06, +0.17] (10/20 better), |dEF| −0.10 [−0.50, +0.20], PSNR −0.00 [−0.03, +0.03].
SELF − t_ft: VTC +0.03 [−0.14, +0.21], PSNR −0.48 [−0.60, −0.37] (0/20). Both dres arms beat R by +0.13 dB PSNR
(16/20) with no EF/VTC change. Gate B fails on VTC (needs ≤ t_ft − 0.3) and on SELF > control. dcres was not
test-evaluated: its val SELF < ZERO already fails the SELF > control criterion.

**Reading.** The self error carries no usable information for the trained corrector either (MEASURED: SELF = ZERO on
test; dcres SELF < ZERO on val). The small PSNR gain over R is extra capacity, identical without feedback, and below
t_ft. This matches §15e: the self residual is minimised near the blend, not the truth.

**Goal 6 status (2026-11-17):** closed. Stage A PASS; Stage B FAIL; trained dres / dcres FAIL. Remaining open idea:
the whole-cine multi-slot error (premise change, user's call).

### 15g. Clarifications for future agents (2026-11-18 → 11-19; MEASURED unless marked)

These came out of explaining §15 to the user; several earlier phrasings were wrong or misleading — use these.

**Two different kinds of result in §15 — do not conflate.**
- Stage A / B (§15c–d) are NOT learned models: per-episode gradient descent on a smooth Δ field at inference time
  (32×32 control grid, CAP 6 mm, Adam, 30 passes, c fixed). Only the error target Y differs (GT volume vs R's own
  vote, rebuilt each pass). Per-pass mean val gain vs R (R's c, 30 subjects, `temp/owned1/iter2/delta_probe/rows.json`):

  | pass | 1 | 2 | 3 | 5 | 10 | 20 | 30 |
  |---|---|---|---|---|---|---|---|
  | Y = GT | +0.51 | +1.00 | +1.44 | +1.98 | +2.74 | +3.39 | +3.63 |
  | Y = own vote | −0.01 | −0.08 | −0.13 | −0.24 | −0.45 | −0.91 | −1.37 |

  The own-error descent never beats R at any pass (1/30 subjects end above R).
- §15f dres / dcres ARE learned (335M copy + 0.31M injector, 4000 steps). Training loss is against the GT volume;
  inference uses only the own error. So "GT during training, own error at inference" is already what was tested.

**Baselines differ between Stage A test and Stage B test.** Stage A's test VTC (3.69 → 1.74 %) is at the ρ 0.71
ORACLE confidence anchor; Stage B's (5.00 → 5.39 %) is at R's own c. 3.69 ≠ 5.00 because the confidence differs. At R's
own c the GT-error Δ fix was run on val only (+3.63 dB, 30/30); no test VTC exists for that combination.

**What the ZERO ("zeroed") control is.** A separately trained model, identical architecture / data / steps, with the
error map E ≡ 0 in BOTH training and inference (`feedback(mode="zero")`). Its injector still exists (conv bias → a
learned constant token offset; both arms have it). Its copy of blocks 12–23 + head is a deep copy, separate from frozen
R (`trunk_corrector.py:149–150, 341`). With E ≡ 0 the copy's output is the same every pass, so pass k gives
Δ_R + 0.05·k·(Δ_ft − Δ_R): the pass count is only a step-size knob on a fine-tuned answer, NOT inference compute (an
untrained copy gives exactly 0 at any pass count, bit-exact tests). Its gain over R is extra fine-tuning of R's second
half (cf. t_ft, +0.6 dB test). SELF − ZERO isolates what seeing the error adds.

**Training length.** Val pass-5 gap SELF − ZERO per 500 steps: dres +0.00, +0.13, +0.05, +0.12, +0.07, +0.08, +0.08,
+0.08; dcres −0.06, −0.33, −0.33, −0.40, −0.28, −0.34, −0.32, −0.35. ZERO's own gain plateaus by step 1000 (dcres) /
2500 (dres). No trend toward SELF > ZERO; much longer training / higher lr_net (1e-5) untested.

**dcres has val only.** dcres (Δ + c) was never test-evaluated (no EF/VTC); ckpts `temp/owned1/iter2/t_dcres_{self,zero}`
exist, `latent/trunk_test_ef.sh` would run it (~15 h inline at ≤ 2 processes per L40S).

**Why the own error fails — 3-agent debate (2026-11-19; advocates A "not zero at truth", B "non-uniqueness",
auditor C with a CPU toy `latent/scripts/toy_own_error_gauge.py`, 1D ring whose radius varies with phase).** All three
converged:
- DERIVED: with motion-compensating (perfect) Δ, every landed frame matches the target-phase anatomy, so V = GT and the
  own error ≈ 0 for any c, weighted or unweighted. My earlier claim "the own error is not zero at the truth" was wrong
  as a root cause; it holds only for soft c combined with real appearance change across phases (secondary).
- DERIVED: the own error (frame − vote of the frames) only measures whether frames agree with EACH OTHER. For any common
  warp φ applied to all frames, V → V∘φ⁻¹ and the residual is unchanged: a whole family (gauge orbit) of near-zero
  configurations ("all frames registered to any common shape"). The truth is one member. Only a GT term pins which
  shape. The reference frame is 1 of D·K frames, also free to move, so it barely pins it.
- Stage B = alternating groupwise registration to the c-weighted template (V rebuilt under no_grad each pass; frame
  inclusion adds only a ~1/K "stay" bias, not a gradient collapse). With R's soft c the nearest agreement is an
  in-between-phase shape. Full convergence would give a SHARP heart at the wrong (in-between) phase, not blur; the real
  model only gets partway (smooth 6 mm Δ, appearance change), so residual blur is possible — UNVERIFIED which dominates.
- TOY (measured on the toy, not R): target radius 0.50; warp-all-to-0.35 own error 0.0004–0.0006 vs truth 0.0002 while
  |V − GT| 0.20; descent from a soft-c start: own error 0.12 → 0.0005 while |V − GT| 0.14 → 0.21, converging to radius
  0.345 (below the c-weighted mean 0.393). Reproduces Stage B's signature (own error ↓, GT error ↑).
- Analogy used with the user: grading each student against the class average — everyone writing the same wrong answer
  scores perfectly; the GT error is grading with the answer key.
- Why E_GT works although it is also nonzero for off-phase frames: it pins the target geometry (tells each pixel whether
  its frame matches the target phase = oracle frame weighting, docs/141 §3.6).
- Implication: a fix needs a GT-free signal that names the target. In-premise the only one is the single reference slice,
  and its propagation (§7 one-hop, §13 multi-hop) and confidence learning from it (T1, §8/§11) already failed. A 4D cine
  target (match each frame to the cine at its own phase) removes the gauge but needs per-frame phase (premise change).
- Proposed, NOT run: common-warp invariance curve on frozen R (dilate/contract all landings about the LV centroid by
  −4…+4 mm on the 30 val episodes; record weighted own error and GT error; gauge explanation predicts flat own error,
  V-shaped GT error). Also proposed, NOT run: evaluate the docs/141 GT-error-trained loop corrector (`t_oracle`) with
  the own error swapped in at inference (expected worse: it learned to trust an error that points at the target).

**Artifacts.** Diagrams `figs/142_ens_corrector.png` (loop overview; `latent/scripts/fig_142_ens_corrector.py`) and
`figs/142_corrector_detail.png` (inside one pass; `latent/scripts/fig_142_corrector_detail.py`). Weekly deck
`temp/slides/2026-11-18_weekly_ens.pptx` (generator in the session scratchpad; not rendered-checked — no LibreOffice on
the cluster). Test runner `latent/trunk_test_ef.sh`; `latent/eval_iter.py` reads β from the run's args.json.

## 16. Goal 7: is the own error informative, and is the injector the bottleneck? (2026-11-19, Stage 1 GATE 1 FAIL → STOP)

Question: the §15f correctors tie their E ≡ 0 control — is that because the own error carries no fix information, or
because the 0.31M injector (one 14×14 patch conv on E only) cannot pass it on? Evidence before goal 7: the same
injector learns from E_GT (+14.6 dB, docs/141) — but E_GT is a strong signal; Stage B having no injector does NOT rule
the injector out (Stage B uses E as an objective, the corrector uses it as an input feature).

**Stage 1 — information probe (inline, no training approval needed).**
- Data (`latent/scripts/infoprobe_data.py` → `temp/owned1/iter3/infoprobe/train.pt`): 160 train episodes (subject
  7i mod n, rng 9000+i, N=60 seq), R's base pass, then the GT-optimal Δ fix T at R's c by the probe_delta ORACLE
  procedure (= the +3.63 dB val arm). 48 frames per episode (∝ heart vote weight), cropped 128² around the plane's
  heart centre; channels [frame, y_self, y_gt, Δ_R (mm, 3), c_R, fov], target T (mm, 3), weight m (vote-weighted
  heart). 7680 frames; mean |T| ≈ 2 mm; ~10 s / episode.
- Probe (`latent/scripts/infoprobe.py`): residual U-Net 48/96/192 ch, 1.79M params, output 6·tanh(·/6) mm, weighted MSE
  on T, AdamW 2e-3 one-cycle, 6000 steps, bs 32, x-flip aug; 4 arms × seeds 0, 1 with an identical 8-channel layout:
  SELF [frame, y_self, E_self, Δ_R, c_R, fov]; NOFB = y and E channels zeroed; SHUF = y from a frame of a different
  episode; GT = y_gt / E_gt.
- Eval: the 30 stratified val episodes (rng 777+vi), all frames at full 256²; per subject EV = 1 − Σm|T − T̂|² / Σm|T|²
  and the applied-fix heart PSNR (vote with Δ_R + T̂ at R's c) minus R; TRUE = apply T itself.

**Results (MEASURED, `temp/owned1/iter3/infoprobe/{eval_rows,gate1}.json`, `latent/scripts/infoprobe_gate.py`; seeds
0, 1 averaged per subject; n = 30, SHUF n = 29 — its partner is the previous val episode, so subject 1 has none;
95 % bootstrap CI over subjects).**

| arm | EV of T | applied-fix PSNR vs R (dB) | subjects > R |
|---|---|---|---|
| TRUE (apply T itself) | 1 | **+3.63** | 30/30 |
| GT (y_gt, E_gt) | **0.345** | **+2.90** [2.50, 3.31] | 29/30 |
| NOFB (no vote) | 0.037 | −0.36 [−0.54, −0.20] | 4/30 |
| SELF (own vote) | 0.032 | −0.59 [−0.76, −0.43] | 2/30 |
| SHUF (other episode's vote) | 0.027 | −0.29 [−0.47, −0.15] | 5/29 |

Paired: SELF − NOFB EV −0.005 [−0.063, +0.047], PSNR −0.23 [−0.40, −0.06] (≥ +0.3 dB in 4/30); SELF − SHUF EV
+0.004 [−0.056, +0.059], PSNR −0.29 [−0.42, −0.15]; GT − NOFB EV +0.31 [0.27, 0.34], PSNR +3.26 [2.89, 3.65] (30/30).

**GATE 1: FAIL** on all three criteria (EV gain CI spans 0; 4/30 not ≥ 50 %; SELF < SHUF). **Probe valid:** the same
architecture / data / budget with the GT vote explains 35 % of the fix and recovers +2.90 of the +3.63 dB ceiling
(80 %), so a 1.8M full-res CNN can extract a fix from a vote channel when the vote carries it. With the own vote it
explains ~3 %, no more than with no vote at all, and its applied fix is worse than R (and worse than NOFB).
Note: SELF's final train loss (3.31) is below NOFB's (3.81), so the own vote is fitted on train episodes but does not
generalise — HYPOTHESIS: episode-specific memorisation, not a transferable signal.

**Reading.** The own vote carries no extractable information about the correct Δ fix beyond frame + R's outputs, even
for an unconstrained CNN supervised with the GT-optimal fix. This is the information-level counterpart of §15g's
non-uniqueness (the own error does not distinguish the truth from other agreed shapes). The injector question is moot:
a larger injector cannot pass on information that is not in E. Per goal 7, Stages 2–3 are NOT started.

**Goal 7 status (2026-11-19): closed at Stage 1.** Own-error feedback on Δ is closed at the information level. Open
(user's call, outside goal 7): (i) constraining the residual so its zero is unique in-premise (reference frame held
fixed + rigid/breathing-only Δ; frozen-R probe, ~1 GPU-h); (ii) a cine-slot residual (needs a premise decision —
soft slot assignment is close to image-based self-gating); (iii) one-pass cine (shared trunk + per-target confidence),
an efficiency direction, first check: per-block feature similarity of R across reference frames.

### 16b. What the own-error maps look like (2026-12-01; MEASURED, frozen R, the §16 30 stratified val episodes)

Question (user): does the own error light up where it should? 2 reasoning agents predicted first, then measured.
- **Identities (exact):** `E_gt = E_self + (V − GT)` at the frame's landing, and `E_self ≈ (1 − s)·E_loo` with s the
  frame's own vote share at that voxel. So E_self is shrunk on the frames R trusts and blind to `V − GT`, the error
  all trusted frames share — which is what the fix T must remove.
- **Per frame it ranks well:** per-frame |E_self| vs |E_gt| Spearman 0.85 (6-subject pilot). Both are largest at basal
  planes (~1.6×), at breathing shift > 6 mm (~1.5×) and far from the target phase; near-target frames have
  |E_self| > |E_gt| (blend false alarm). But R's c already downweights exactly those frames (weight vs |E_self|
  ρ −0.51; breathing > 6 mm frames get 0.07× uniform weight), so the ranking is information R has already used.
- **Trusted vs ignored frames (30 subjects, non-reference planes, per-subject ratio mean|E_self| / mean|E_gt|):**
  trusted (weight > 2× uniform) **0.80 [0.76, 0.84]**, ignored (< 0.2×) **0.92 [0.89, 0.94]**; paired difference
  −0.12 [−0.16, −0.07], lower in 23/30. Pixel level (vote-weighted, mean over 30): corr(|E_gt|, |T|) 0.46,
  corr(|E_self|, |T|) 0.25, corr(|V−GT|, |T|) 0.23, corr(|E_loo|, |T|) 0.17; corr(E_self, E_gt) 0.72.
- **Example (val subject 8, plane 7, `figs/142_error_frames.png`):** the 4 most-trusted frames (weight 6.8–10.4×
  uniform) sit 27–83° from the target phase, not at it, and all 4 show the SAME true-error streak at the RV wall
  (true error 0.033–0.054) that their own error mostly misses (0.021–0.027). The wrong-phase frame (168°, systolic,
  weight 0.02×) has own = true error = 0.093. Weighted over the plane's frames, the own error averages to 0.003 vs
  0.035 for the true error (`figs/142_error_average.png`; the vote is that weighted average, so own errors cancel).
- **Across weight ranks (same plane, `figs/142_error_frames_ranks.png`, ranks 1/5/10/20/30/45/60):** the frame at
  the target phase (1° off, no breathing; rank 5, 6.7×) has true error 0.003 — it IS the answer — but own error 0.037:
  the own error flags the one correct frame as wrong, and following it would pull that frame toward the blend. R's
  ranking is not by phase: rank 10 is 110° off (2.5×), rank 20 is 35° off with 1.1 mm breathing (0.07×). From rank
  ~20 down (weight ≤ 0.07×) own ≈ true error (0.07–0.09).
- **Why this blocks correction (reasoning on the measured facts):** only trusted frames' Δ / c changes move V (it is
  ~99 % made of them), and only they get training signal; the corrector (`latent/trunk_corrector.py`: per-frame
  1-channel own-error map → `Inject` at block 11 → copy of blocks 12–23 + head → Δ (dres) or Δ + c (dcres), β 0.05,
  5 passes) therefore depends on exactly the maps that lack the shared error. Ignored frames' maps are accurate but
  only restate their phase difference, which c already encodes; up-weighting them (dcres) adds a wrong-phase shape.
  "The vote is a blurred average so the own error is small" is only half the reason: a small but correct signal could
  be rescaled, and the shared error would cancel even if V were sharp. Smoothness of the own error was not measured.
- **Reading:** the own error is accurate on frames R ignores and incomplete on frames R trusts, where the fix lives;
  leave-one-out removes the shrink but not the shared `V − GT`, and correlates with T even less. Consistent with §16.
- Figures: **`figs/142_error_frames.png`** (main: input / predicted / GT / own error / true error for 4 trusted + 1
  wrong-phase frame), `figs/142_error_breakdown.png` (trusted vs ignored bar chart, 30 subjects),
  `figs/142_error_average.png` (weighted-average view), `figs/142_error_examples.png` (earlier 2-row version),
  `figs/142_error_maps.png` / `142_error_stats.png` (detailed, 6-subject pilot). Scripts:
  `latent/scripts/fig_142_error_maps.py` (`--save` stores per-subject maps; needs the GPU),
  `fig_142_error_frames.py`, `fig_142_error_breakdown.py`, `fig_142_error_average.py` (CPU, from the saved maps).
- **Saved maps (no rerun needed):** `temp/owned1/iter3/errmaps30/subj_<vi>.pt` (32 GB total; per frame at 256²
  fp16: frame, y_self, y_gt, y_loo, w_loo, T_mm, c_R, dR_mm, fov, m; plus gt, heart, z_frame, z_scale, true phase
  positions, breathing displacement, per-frame stats in `meta`) and `stats.json`.
