# 134 — Multi-frame writer: use every real-time frame of each slice

> **TL;DR & takeaway** (2026-10-04, updated 2026-10-05 with the verdict; branch `exp/multiframe-writer`, worktree `../vggt-writer`)
> - **VERDICT (2026-10-05, §9b): YES.** Writing real pixels from many frames per slice beats one-frame
>   reconstruction, and the gain comes from the NEW frames, not from hole-filling tricks or extra
>   training. Val-chosen writer (`w_d4_selcand_recon`, step 6000, per-frame score, 1-pass) on the 40
>   af60/hrv60 test bundles, n=20 subjects (both rhythms averaged), heart PSNR: **30.47 dB vs 25.98 for
>   the current one-frame selector (+4.49, 20/20 subjects), +4.28 over the duplicate-anchor control
>   (same model trained on copies of its anchor), +2.20 over the best no-learning multi-frame
>   baseline (frozen model × 4 passes on the selector's top-4 frames, 28.26)** — all Holm p < 1e-4;
>   SSIM 0.78 → 0.91, sharpness 0.73 → 0.87 of GT, holes 0.21 → 0.001. Only **−0.99 dB from the
>   oracle one-frame pick that knows the true breathing** (31.46; p = 0.13, not significant). Split
>   of the +4.49: hole FILLING +2.63, out-weighing anchor pixels +1.86. Writer with copies instead of
>   real frames: 26.08 (= anchors). 2-pass anchor choice HURTS (−0.94). Per-patch score +0.17 over
>   per-frame (p = 0.009; below the 0.3 dB bar). Mechanism (val): the score is a breathing detector
>   (Spearman 0.72 vs true |dz|; 92% of weight on rest frames); the warp heads barely move.
> - **EF / volume-time curves (§9c, nnU-Net 3d_fullres on the same volumes): the image gain does
>   NOT carry to LV EF.** |EF err| 3.97 vs 5.87 points (selector), p = 0.10; curve NMAE 5.5 vs 6.1 %,
>   n.s.; the no-learning 4-pass arm is equal (3.70 / 4.96). What does improve: Dice LV at ED
>   (0.919 → 0.957, p = 6e-6), RV EF error (10.1 → 3.9, p = 1e-3), RV Dice at ES. The selector's
>   EF bias +5.1 becomes −2.1 (slope 0.92 → 0.85: the writer under-shoots the cycle extremes the
>   selector over-shoots). Oracle pick: curve NMAE 3.6 %, clearly best.
> - **Goal.** CardioStitch (ckpt `final518_diff1000`) gets ONE frame per slice. Real-time scans have ~60–190 frames per slice spanning ~1 breath. With the right cardiac phase, breathing costs ~5.6 dB because a breathed frame images the heart at the wrong level (a CONTENT loss, not placement). Only other frames of the same slice, taken near rest, contain the right content. A "writer" on top of frozen CardioStitch reads all frames and writes the best real pixels from several frames per slice.
> - **New test arms af60/hrv60** (5 beats ≈ 1 breath per slice), 40 bundles under `scratch/interp/eval60/`, built without editing `evaluation/`.
> - **Oracle gate passed (no training).** Writing several frames beats the best single frame: +1.21 dB with frames at true positions, +0.67 dB through the frozen model; holes ~5× lower. The bigger lever is picking a rest-breathing frame (+4.56 dB through the frozen model).
> - **Learned writer, test result (40 af60/hrv60 bundles).** Reconstruction-only writer (step 2000), candidates = the docs/130 selector's top-16 (images only): **+3.27 / +3.53 dB over the current selector** (40/40 bundles, p=2e-6 per arm), holes 0.21 → 0.003, sharper (0.73 → 0.82 of GT). Still **−2.15 / −2.02 dB below an oracle one-frame pick that knows the true breathing** (recovers ~60% of the selector→oracle gap). Weakest on M&Ms.
> - **Key lessons** (each measured, §6): candidates must start at their OWN position (not the anchor's Δ: −2.7 vs +15.3 dB with oracle scores); same-slice DINO tokens must be centred per slice (else identical outputs); my auxiliary label losses hurt; validation that picks candidates with the true phase is LEAKY (+4.0 leaky vs −0.67 honest); the writer learns to USE good candidates but not to FIND them, so candidates come from the phase selector.
> - **Not done:** VTC/EF, n=180 test, MIITT, the fair duplicate-frame control and the selector-trained runs (training as of writing, §8).

## 1. Why: breathing is a content loss once the phase is right

Probe (40 af12/hrv12 test subjects, oracle-phase frame per slice, heart PSNR; `vggt-frameselector/temp/framesel/render_floor_probe.py` → `temp/framesel/render_floor/`, corrected arms `tools/writer/render_floor_recheck.py` → `temp/writer/render_floor_recheck/`):

| | heart PSNR |
|---|---|
| breathing-free frames, no model (old 518-pt splat / native 256 splat) | 36.1 / 39.2 |
| frozen model on breathing-free frames | 32.1 |
| frozen model on real breathed frames (today) | 26.5 |
| breathed frames placed at their TRUE breathing position, no model (corrected, §6.6) | 25.84 |
| breathed frames at their own plane, no model | 23.6 |

- Breathing costs 32.1 − 26.5 = 5.6 dB with the right phase.
- It is not placement: the model's through-plane breathing EPE is 0.90 mm (paper; `evaluation/metric_results/test/_motion_epe/<arm>/rows.json`), and perfect placement (25.84) is below the model (26.53, beats it in 30/40). A breathed frame shows the 55 mm cross-section instead of 50 mm; moving it cannot create the 50 mm image.
- ⚠️ The per-cohort eval JSONs' `resp_*` fields are STALE for rhythm arms (~2.7 mm, single frozen shift per plane); use `_motion_epe` only.
- Sim caveat: off-level content is a linear blend of neighbouring acquired planes (`respiratory.py` trilinear `grid_sample`).
- af12/hrv12 span only ~0.2 breath per slice (12 frames/beat, `T_BREATH = 5` beats), so they cannot show the effect → af60/hrv60.

## 2. Design (agreed with the user, then changed where measurements forced it)

Agreed (multi-agent debates 2026-10-03/04; literature: ZPressor, VGGT-Ω, FlashVGGT, softmax splatting, SVoRT; classical SVR = register → weight → reconstruct):
- **Anchors:** the docs/130 selector picks one frame per slice; the frozen CardioStitch trunk + DPT predicts their Δ as today; anchor pixels always written.
- **All frames** enter cheaply as frozen DINO tokens (37×37); only anchors go through the 24 blocks (all frames through the trunk would need ~850 GB, measured per-slot cost 0.87 GB).
- **Writer:** per frame [summary token + 1369 patch tokens]; each layer = self-attention within the frame → attention among the slice's frames (summary tokens) → cross-attention to ALL anchors' tokens (docs/126: breathing correction uses many slices, not neighbours) → MLP. Outputs a per-token warp and a score.
- **Write:** softmax splat, weight e^score through `splat_to_volume(..., weight=)`, so the best real pixel wins each voxel; a per-frame score first, per-patch only if justified.
- **Loss:** existing L1 (+ heart-ROI L1 ×0.5 + smoothness). Trunk frozen.

Changes (all measured, §6): candidates start at identity + a learned per-frame rigid (breathing) offset + per-token residual; per-slice token centring; candidates chosen by the selector; reconstruction-only loss.

## 3. Test arms af60 / hrv60

- `tools/writer/build_eval60.py` registers `ARMS["af60"] = ("af", False, 5*T)`, `ARMS["hrv60"] = ("hrv", False, 5*T)` at RUNTIME and runs `evaluation/src/engine/build_af_bundle.py`'s own `main()` (no edit to `evaluation/`). Output only under `scratch/interp/eval60/`; source cohorts are read-only symlinks to `scratch/eval/<source>` (af48 precedent, docs/126).
- 20 probe subjects (4 per source: ACDC, CMRx23/24/25, M&Ms; the composite-probe set) × 2 rhythms = 40 bundles, 8.6 GB, ~5 min with one process per source.
- `tools/writer/check_eval60.py`: frames 0–47 and `pos_per_plane[:, :48]` bit-identical to the existing af48 bundle (`mnms_af60/MNMs_A1K2P5`); every plane reaches |dz| = 0 within its 60 frames.

## 4. No-training oracles (gate)

`tools/writer/oracle_probe.py` (job 63186540 via `sbatch/writer_oracle_probe.sh`, 4 shards; results `temp/writer/oracle_probe_v2/`; `tools/writer/oracle_summary.py`). 12 targets per bundle (every 5th reference frame). True phase from `rhythm.pos_per_plane`/`ref_pos`, true breathing from `motion_epe/common.applied`. Frame score s = −(dphi/0.5)² − (|dz|/2 mm)²; phase+rest pick = min |dz| among frames within 0.5 phase. Metric: heart PSNR on `mask_heart_pad10 ∩ mask` (unit peak), hole fraction = mean(plain coverage < 0.5) in that mask, sharpness = heart gradient energy / GT's. One-pass model path = `run_vggt.reconstruct` (max |diff| 3.6e-7); true-shift placement beats negated shift 40/40.

| arm (40 bundles; af60 ≈ hrv60) | heart PSNR | hole | sharp |
|---|---|---|---|
| no model, best phase-only frame, true position | 25.84 | 0.209 | 0.74 |
| no model, best phase+rest frame, true position | 36.17 | 0.046 | 0.96 |
| no model, top-4 frames, softmax splat | **37.38** (+1.21, p=2.5e-7) | 0.031 | 0.88 |
| no model, all 60 frames averaged | 26.62 | 0.000 | 0.60 |
| frozen model, phase-only pick | 26.59 | 0.072 | 0.66 |
| frozen model, phase+rest pick | 31.15 | 0.043 | 0.76 |
| frozen model, 4 passes, softmax splat | **31.82** (+0.67, p=5e-8) | 0.009 | 0.73 |
| frozen model, 4 passes, equal weights | 31.46 | 0.009 | 0.71 |

- The frozen model loses ~5 dB on good frames (36.17 placed directly vs 31.15 through the model).
- The per-pixel GT-weighted oracle scored below whole-frame top-4 (−0.69 dB); it is NOT a valid upper bound (rewards matching GT at a pixel's own off-plane position, not at the voxels it writes) → parts-of-frames inconclusive.

## 5. The writer: how it works

Code: `writer/data.py` (episodes), `writer/model.py` (Writer), `writer/train.py` (training, `run_writer`, `selector_candidates`, losses), `sbatch/writer_train.sh`.

**Training episode** (`make_episode`, on the GPU per step): one training subject's gated cine → an in-memory 60-frame bundle (same contract as the eval bundles): each plane shows phase `(start_z + f) % 12` (REGULAR rhythm, integer phases: no AF/HRV simulation in training, a user constraint) with frame-wise breathing (`frame_selector.data.sample_breathing`, = `build_af_bundle.simulate`'s rule). Target = a random frame f_ref of the reference plane; GT = the unbreathed gated volume at its phase.

**Candidates per slice (K = 16):**
- `--cand-source phase` (first runs): anchor = a random right-phase frame (true phase); candidates = anchor + 8 nearest-phase frames (TRUE phase) + 7 random. Leaks the true phase if used at validation (§7).
- `--cand-source selector` (current): anchor + candidates = the docs/130 selector's top-16 for the reference frame (images only); the reference plane keeps f_ref + 15 random. The same rule at train, validation and test.

**Forward (`run_writer`):**
1. Anchors through the frozen trunk exactly like `run_vggt` (`_extract`, aggregator, DPT) → Δ per anchor pixel, and the final-layer anchor tokens (memory for cross-attention).
2. Candidate frames → frozen DINO tokens (per-slice centred + RMS-scaled copy added, docs/130 trick).
3. Writer (default dim 192, 6 heads, 4 layers) → per frame: rigid offset (3 numbers, from the summary token) + per-token residual (37×37×3), both zero-init; frame score (from the summary token, 5·tanh); optional per-patch score map (`--patch-score`). The anchor (candidate 0) keeps its Δ and gets a learned +5 score bias at init.
4. Positions: anchor pixels at scanner + Δ; other frames at scanner (identity) + upsampled warp.
5. Softmax splat at native 256²: weight = gate · (e^(s − per-slice max) + 1e-4).
6. Loss = L1(V, GT) + 0.5·heart-ROI L1 + 100·smoothness of the residual (+ optional aux, §6.3).

**What the UNTRAINED writer does** (all heads zero): other frames sit at their own acquired planes with weight e⁻⁵ ≈ 0.007 vs the anchor's 1 → wherever the anchor writes, it dominates; wherever the anchor leaves a hole, other frames' real pixels fill it (the splat divides by total weight). I.e. hole filling: +1.08 to +1.15 dB on honest val.

Cost: ~2.9 s/step (phase candidates), ~7.2 s/step (selector candidates: DINO + selector on all 60 frames of every slice each step), peak ~22 GB; 6000 steps ≈ 5–12.5 h on one L40S.

## 6. Problems found and fixed (each measured)

1. **Candidate base position.** Starting non-anchor frames from the anchor's Δ inherits the anchor's breathing correction. With ORACLE frame scores (18 val episodes): anchor base −2.73 dB; anchor Δ minus its rigid part +3.51; that + true shift +5.57; **identity + true shift +15.31** → candidates start at identity, the writer predicts their offset.
2. **Identical per-frame outputs.** Same-slice DINO tokens are nearly identical, so the writer's per-frame outputs were identical across a slice's frames (debug on a fixed episode). Fix: add the per-slice centred, RMS-scaled tokens (docs/130's selector fix). After it, a fixed episode is memorised (+4.8 to +5.3 dB, offset error 0.08 mm).
3. **Auxiliary label losses (my addition, NOT in the agreed design; the user was told and chose a reconstruction-only run).** Supervising the offset with the true breathing shift and the score with the oracle quality (`--aux-score-w`, `--aux-rigid-w`) made them ~93% of the loss at step 500; the writer moved weight to "rest" frames (72–86% share) it could not yet place, and fell below anchors-only. Reconstruction-only beat every aux variant. Defaults now 0 in the honest runs (flags still exist; default value in code is 0.1/1.0, so pass 0 explicitly).
4. **Leaky validation (§7).**
5. **Writer cannot find candidates itself.** Trained on true-phase candidates, it uses good candidates well but ranks all 60 frames poorly (honest val −0.39 dB with its own top-16 vs +2.01 dB with the selector's) → candidates from the selector.
6. **Probe bugs:** (a) exponential weights with a global shift underflow the splat's 1e-6 epsilon and zero a plane → shift per plane (and per pixel), weight floor; (b) the splat DROPS points beyond the outermost plane, so a 0.03 mm outward breathing shift emptied the last plane (ACDC_patient106 af60: last-plane MSE 0.207 vs 0.00007) → clamp placement z in the no-model probes. (b) also biased the earlier render-floor "perfect placement" (25.28 → 25.84 corrected).
7. **OOM with two eval processes on one GPU** (M&Ms bundles) → rerun alone with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## 7. Validation: leaky vs honest

- In-training val of `--cand-source phase` runs builds candidates with the TRUE phase → leaky (annealed run: +4.00 dB leaky, −0.67 honest). Do not trust those runs' logged `gain` or their `best.pt`.
- Honest val = candidates chosen without the true phase: `tools/writer/val_testselect.py --cand writer|selector` (30 val subjects, seeded episodes rng 777+i, anchors = a random right-phase frame = phase-only proxy).
- `--cand-source selector` runs log honest val directly.

| writer (30 val subjects; gain over anchors-only) | own top-16 | selector top-16 |
|---|---|---|
| untrained (hole filling) | +1.15 | +1.08 |
| phase-trained, reconstruction-only, step 1000/1500 | −0.39 | **+2.01** |
| phase-trained, aux annealed, step 1000/1500 | −0.67 | +1.53 |
| phase-trained, per-patch + aux, step 1500/2000 | −0.83 | +1.16 |
| phase-trained, 4L / 2L aux, step 500 | −1.19 / −0.85 | — |
| selector-trained, reconstruction-only (job 63200467), step 500 | — | +2.22 |

## 8. Runs (`scratch/writer/runs/<name>/`, logs `slurm_logs/writer_train_writer_<name>_<job>.log`; spgpu2 / `jjparkcv_owned1`, max 4 jobs)

| name | job | setup | status / note |
|---|---|---|---|
| w_d4 | 63195299 | phase cand, aux full | cancelled (aux dominated; replaced by reconstruction-only at user's OK) |
| w_d2 | 63195301 | 2 layers, phase cand, aux | cancelled for a GPU slot |
| ctrl_dup_d4 | 63195300 | duplicate control, phase cand, aux | cancelled (−5.1 leaky; not a fair control) |
| w_d4_anneal | 63197155 | phase cand, aux annealed over 1500 | cancelled (honest −0.67 / +1.53) |
| w_d4_patch | 63195715 | phase cand, per-patch score, aux | cancelled (honest −0.83 / +1.16) |
| w_d4_recon_only | 63197227 | phase cand, reconstruction-only | done (6000); step-2000 copy `temp/writer/snap_recon_only/last.pt` = the §9 result; step 6000 = §14 report arm (honest val fell to +1.18) |
| w_d4_selcand_recon | 63200467 | **selector cand**, reconstruction-only | **done (6000, 12.9 h); honest val +3.33; THE verdict model (§9b)** — `temp/writer/snap_w_d4_selcand_recon_s{3000,6000}/` |
| selcand_dup_ctrl | 63204946 | selector cand, extra frames = copies of the anchor | done (6000); honest val +0.29 (fair control, §9b) — `temp/writer/snap_selcand_dup_ctrl_s{0500,3000,6000}/` |
| selcand_patch_recon | 63204947 | selector cand, per-patch score, reconstruction-only | done (6000); honest val +3.19; test 30.64 (§9b) — `temp/writer/snap_selcand_patch_recon_s{3000,6000}/` |

Sanity runs (temp/writer/): `fixed_episode_v2` (memorisation +4.8 dB), `overfit_one_v*` (one-subject, before fixes), smoke dirs.

## 9. Test on af60/hrv60 (40 bundles, 12 targets each)

`tools/writer/eval_writer.py --run temp/writer/snap_recon_only --out temp/writer/eval_recon_only_s2000` (default `--cand selector`, `last.pt`), summary `tools/writer/eval_summary.py`.

| method | af60 | hrv60 | hole | sharp |
|---|---|---|---|---|
| current selector, one frame | 25.95 | 26.01 | 0.211 | 0.73 |
| **writer (selector anchors + candidates)** | **29.21** | **29.54** | **0.003** | **0.82** |
| oracle phase+rest, one frame (true breathing) | 31.37 | 31.56 | 0.081 | 0.90 |
| writer with oracle anchors | 31.45 | 32.30 | 0.001 | 0.89 |

writer − selector: +3.27 / +3.53 dB (100% of bundles, p=1.9e-6 each); writer − oracle pick: −2.15 / −2.02 dB (p=4e-3 / 8.5e-4). Per source (writer − selector / − oracle pick): ACDC +3.4/−1.0, CMRx23 +3.4/−2.4, CMRx24 +4.3/−1.0, CMRx25 +3.9/−0.8, M&Ms +2.1/−5.4.

Against the goal's success criteria: ✅ ≥ +1 dB vs the current selector on both arms; ✅ holes ↓, sharpness ↑; ❌ vs the oracle phase+rest one-frame pick; not yet measured: VTC/EF (needs segmentation, `evaluation/` → user OK), SSIM, breathing EPE, fair control, n=180, MIITT.

## 9b. FINAL test and verdict (2026-10-05; evaluation v2 of §14; the one test run of the val-chosen writer)

`tools/writer/eval_writer2.py --run temp/writer/snap_w_d4_selcand_recon_s6000 --control-run
temp/writer/snap_selcand_dup_ctrl_s6000 --out temp/writer/eval2_final_main` (this node, L40S);
per-patch writer: job 63270727 → `temp/writer/eval2_final_patch`. Summaries:
`temp/writer/eval2_final_main/summary_with_patch.txt`, `temp/writer/eval2_final_patch/summary.txt`.
Volumes (float16, 9.1 GB): `scratch/writer/eval_vols/eval2_final_{main,patch}/`. Unit = subject
(af60 + hrv60 averaged, n = 20); heart PSNR; paired Wilcoxon; Holm over the 5 primary comparisons.

| arm (same selector top-16 per plane, same trunk, same splat) | PSNR | SSIM | sharp | hole | PSNR on anchor holes |
|---|---|---|---|---|---|
| current selector, one frame (`sel_anchor`) | 25.98 | 0.778 | 0.73 | 0.211 | 21.6 |
| **writer, val-chosen (`sel_writer`)** | **30.47** | **0.911** | **0.87** | **0.001** | **29.6** |
| writer with copies of the anchor instead of real frames | 26.08 | 0.776 | 0.69 | 0.000 | 21.9 |
| duplicate-anchor control (trained AND evaluated on copies) | 26.19 | 0.782 | 0.72 | 0.000 | 22.0 |
| untrained writer (pure hole filling) | 27.10 | 0.811 | 0.68 | 0.001 | 23.7 |
| all 16 frames, equal weight, no warp | 25.39 | 0.771 | 0.62 | 0.001 | 23.5 |
| frozen model × 4 passes (selector top-1..4), equal weights — best naive | 28.26 | 0.848 | 0.70 | 0.018 | 25.5 |
| fill-only composite `where(C0 ≥ 0.5, anchors, writer)` | 28.61 | 0.859 | 0.78 | 0.001 | 29.6 |
| 2-pass (writer picks the anchor), same writer | 29.53 | 0.896 | 0.89 | 0.001 | 25.9 |
| per-patch-score writer (`selcand_patch_recon`, not val-chosen) | 30.64 | 0.914 | 0.88 | 0.001 | 30.0 |
| oracle phase+rest one-frame pick (true breathing; reference) | 31.46 | 0.931 | 0.90 | 0.081 | 21.9 |
| writer on oracle anchors | 33.22 | 0.956 | 0.90 | 0.001 | 26.9 |

**Primary comparisons (per-subject deltas, Holm-adjusted p):**

| comparison | Δ dB | median | subjects > 0 | Holm p |
|---|---|---|---|---|
| writer − current selector | **+4.49** | +4.45 | 20/20 | 9.5e-6 |
| writer − duplicate control | **+4.28** | +4.18 | 20/20 | 9.5e-6 |
| writer − best naive (4-pass frozen model) | **+2.20** | +1.89 | 20/20 | 9.5e-6 |
| 2-pass − 1-pass | −0.94 | −1.07 | 1/20 | 7.2e-5 |
| per-patch − per-frame | +0.17 | +0.10 | 14/20 | 9.4e-3 |

SSIM and sharpness are higher than the selector, the control and the 4-pass baseline in 20/20
subjects (p = 2e-6 each). af60 / hrv60 separately: writer 30.37 / 30.57 vs selector 25.95 / 26.01
(+4.42 / +4.56), vs control +4.20 / +4.35, vs 4-pass +2.18 / +2.23 — same picture in both rhythms.
Per source (n = 4 each, descriptive): writer − selector ACDC +4.3, CMRx23 +4.5, CMRx24 +5.2,
CMRx25 +5.2, M&Ms +3.4; writer − oracle pick −0.1 / −1.3 / −0.1 / +0.5 / −4.1 (M&Ms is the one
source still far from the oracle).

**VERDICT: YES.** All three YES conditions hold with margin: ≥ +1 dB over the selector (+4.49),
≥ +0.5 dB over BOTH the control (+4.28) and the best naive baseline (+2.20), Holm p < 1e-4, SSIM
and sharpness better, holes not worse. The gain is caused by the new frames: the same writer fed
copies of its anchor scores 26.08 (= anchors-only + 0.1), and the control trained on copies learns
nothing (+0.21). It is not just hole filling: filling accounts for +2.63 of the +4.49
(fill-only 28.61 vs anchors 25.98) and out-weighing worse anchor pixels for the other +1.86
(30.47 vs 28.61, 20/20, p = 2e-6); the untrained hole filler gets only +1.12.

**Report-only findings.**
- *Gap to the oracle phase+rest pick:* −0.99 dB (35% of subjects above it, p = 0.13 — not
  significant). The writer with oracle anchors reaches 33.22 (+1.76 over the oracle pick, 19/20),
  so the writer and a better anchor stack; it no longer harms good anchors (the §14 true-phase
  writer did, −3.4).
- *2-pass anchor choice does NOT close the gap:* −0.94 dB vs 1-pass (19/20 subjects worse). The
  writer does find rest frames (2-pass anchors |dz| 0.44 mm vs the selector's 5.53 mm) but at a
  phase cost (phase error 1.43 vs 1.22), the re-anchored anchors-only volume is 28.59, and on top
  of its own rest anchors the writer adds little (share 0.12): the writer's score is tuned to
  "my anchor is breathed", not to "which frame should be the anchor". The honest-val selection
  predicted this (27.37 vs 28.43). Per-patch 2-pass = per-patch 1-pass exactly (its frame score
  never out-ranks the anchor; the selectivity sits in the patch map).
- *Per-patch vs per-frame score:* +0.17 dB (p = 0.009, 14/20) — real but under the 0.3 dB bar
  set in the goal; the per-patch writer was NOT the val-chosen one (val 28.29 vs 28.43), a
  reminder that val differences of ~0.15 dB are within noise.
- *Fill vs replace at other coverage cuts:* fill-only 28.08 / 28.61 / 29.01 at C0 ≥ 0.3 / 0.5 / 0.7.
- *Mechanism (val, §14):* the score tracks breathing (Spearman 0.72 vs true |dz|; 0.07 vs phase);
  the rigid and non-rigid warp heads move < 1 mm — the writer selects rest frames and fills; it
  does not correct motion.
- *Compute:* the 4-pass baseline costs 4 trunk passes; the writer costs 1 trunk pass + DINO on
  the 60 frames (already paid by the selector) + a 4-layer dim-192 writer.

### 9c. EF / volume-time curves / Dice on the same volumes (2026-10-05, after the verdict; user request)

Chain (no `evaluation/` edits): `tools/writer/ef_dump.py` writes nnU-Net inputs from the saved
volumes (ROI = `mask_heart_pad10`, exactly ef_dice.py's crop; GT at the same 12 targets),
the untouched `evaluation/src/engine/run_seg.sh` segments them (Task114 **3d_fullres**,
`nnUNetTrainerV2_MMS`; 4320 volumes, 4 shards: this node + jobs 63301541–3, ~30 min each),
`tools/writer/ef_score.py` scores with ef_dice.py's own `curve/ef_of/vols_of/dice/hd95`.
Inputs `scratch/writer/ef_final/in/shard*/`, segs KEPT at `scratch/writer/ef_final/seg/shard*/`,
scores + figures `temp/writer/ef_final/` (`summary.txt`, `ef_rows.json`, `figs/vtc_all_bundles.png`,
`figs/ef_scatter.png`). EF = (max − min)/max of the LV voxel count over the 12 targets (targets are
every 5th reference frame, phases scattered; GT at the true phase of each target); curve NMAE =
mean |LV(target) − LV_gt(target)| / GT EDV; Dice/HD95 at the GT's ED/ES targets. n = 20 subjects
(af60 + hrv60 averaged), paired Wilcoxon (Holm over the 5 primary comparisons).

| arm | LV EF (GT 58.9) | \|EF err\| | EF bias | RV \|EF err\| | curve NMAE % | EDV (GT 137) | Dice LV ED | Dice LV ES | Dice MYO ES | Dice RV ES | HD95 LV ES mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| selector one-frame | 64.1 | 5.87 | +5.1 | 10.1 | 6.13 | 146 | 0.919 | 0.888 | 0.877 | 0.859 | 5.5 |
| control (copies) | 63.9 | 5.69 | +5.0 | 11.2 | 6.21 | 147 | 0.919 | 0.888 | 0.880 | 0.858 | 5.5 |
| untrained (hole fill) | 62.6 | 4.40 | +3.6 | 9.0 | 5.73 | 144 | 0.926 | 0.897 | 0.892 | 0.890 | 5.6 |
| frozen model × 4 passes | 61.4 | 3.70 | +2.5 | 7.2 | 4.96 | 140 | 0.941 | 0.911 | 0.910 | 0.915 | 4.1 |
| **writer** | 56.9 | 3.97 | −2.1 | 3.9 | 5.52 | 136 | 0.957 | 0.896 | 0.891 | 0.918 | 5.1 |
| 2-pass | 58.2 | 3.52 | −0.7 | 4.4 | 5.36 | 137 | 0.946 | 0.889 | 0.889 | 0.903 | 5.8 |
| per-patch writer | 56.9 | 4.21 | −2.0 | 3.7 | 5.60 | 136 | 0.958 | 0.896 | 0.893 | 0.920 | 5.1 |
| oracle pick | 61.1 | 3.27 | +2.2 | 4.9 | 3.63 | 139 | 0.961 | 0.935 | 0.937 | 0.918 | 3.3 |

Paired tests, writer vs selector / control / 4-pass:
- **Significant wins:** Dice LV at ED +0.037 / +0.038 / +0.016 (p = 6e-6 / 6e-6 / 5e-3); Dice RV at ES
  +0.059 / +0.060 / n.s.; RV |EF err| −6.4 / −7.3 / −3.3 points (p = 1e-3 / 9e-4 / 6e-3).
- **Not significant:** LV |EF err| −1.9 / −1.7 / +0.3 (p = 0.10 / 0.13 / 0.78); curve NMAE −0.6 / −0.7 /
  +0.6 (p = 0.6 / 0.45 / 0.08); Dice LV at ES +0.008 / +0.007 / −0.015; HD95 LV ES n.s. everywhere.
- vs the oracle pick: writer curve NMAE +1.9 points worse (p = 1e-5), Dice LV/MYO ES −0.04 / −0.05
  (p = 3e-3 / 1e-5); EF error n.s.
- EF agreement (per subject, pred vs GT EF): selector slope 0.92, r 0.92, bias +5.1; writer slope
  0.85, r 0.96, bias −2.1; 4-pass 0.94 / 0.95 / +2.5; oracle 1.04 / 0.98 / +2.2.

**Reading.** The +4.5 dB image gain translates into better *shapes* (LV at ED, RV at ES: Dice and
RV EF clearly better than the one-frame selector) but NOT into a significantly better LV EF or
volume-time curve. The selector over-estimates EF (+5 points: EDV 146 vs 137, too much blood pool
from breathed frames); the writer removes that bias (EDV 136) but lands slightly low (EF −2,
ESV 62.5 vs 60) with a flatter EF slope (0.85) — in the curves (`figs/vtc_all_bundles.png`) the
writer under-shoots the peaks that the selector over-shoots. Hypothesis, not measured: weight
spread over several frames (some off-phase, §14 mechanism) smooths the extremes of the cycle.
The no-learning 4-pass arm is as good as the writer on every LV volume metric (all n.s.) and
closer to the oracle on curve NMAE; the oracle pick is clearly best on the curve (3.6%) and on
ES Dice. So for VTC/EF the ranking is: oracle pick > 4-pass ≈ writer > selector — the writer's
advantage is image fidelity and chamber shape, not the LV volume curve.

Caveats (not part of the verdict): 20 test subjects (4 per source); the simulation returns every
slice exactly to the GT breathing level (rest frames always exist, ~43% of frames) and has no
real-time noise or resolution loss; training used a regular rhythm while the test uses AF/HRV;
the OneCycle schedule finished (6000/6000 steps) but each run is one seed.

## 10. How to reproduce (from `/home/minsukc/vggt-writer`, python `/home/minsukc/micromamba/envs/svr/bin/python`)

```bash
python tools/writer/build_eval60.py --sources acdc          # one process per source in parallel
python tools/writer/check_eval60.py
python tools/writer/oracle_probe.py --shard 0 --nshard 1    # or sbatch sbatch/writer_oracle_probe.sh
python tools/writer/oracle_summary.py --dir temp/writer/oracle_probe_v2
unset ${!SLURM_@}; NAME=<name> ARGS="--depth 4 --cand-source selector --aux-score-w 0 --aux-rigid-w 0 --steps 6000 --val-every 500" \
  sbatch --account=jjparkcv_owned1 --partition=spgpu2 --job-name=writer_<name> sbatch/writer_train.sh
python tools/writer/val_testselect.py --cand selector --runs scratch/writer/runs/<name> --ckpt last.pt
python tools/writer/eval_writer.py --run scratch/writer/runs/<name> --out temp/writer/eval_<name>   # snapshot last.pt first if still training
python tools/writer/eval_summary.py temp/writer/eval_<name>
# --- evaluation v2 (§9b, §14): val selection, one test run, EF/VTC ---
python tools/writer/test_eval_writer2.py                                   # 7 invariant / fault-injection checks (one bundle, GPU)
python tools/writer/val_testselect.py --cand selector [--two-pass|--dup] --runs temp/writer/snap_<run>_s6000 --ckpt last.pt
python tools/writer/eval_writer2.py --run temp/writer/snap_w_d4_selcand_recon_s6000 \
    --control-run temp/writer/snap_selcand_dup_ctrl_s6000 --out temp/writer/eval2_final_main   # or sbatch/writer_eval2.sh
python tools/writer/eval_summary2.py temp/writer/eval2_final_main --patch-dir temp/writer/eval2_final_patch
python tools/writer/mech_dump.py --run temp/writer/snap_<run> --out temp/writer/mech_<tag>      # val only
python tools/writer/ef_dump.py --eval-dir temp/writer/eval2_final_main --vols scratch/writer/eval_vols/eval2_final_main \
    --patch-vols scratch/writer/eval_vols/eval2_final_patch --out scratch/writer/ef_final/in --nshard 4
bash evaluation/src/engine/run_seg.sh scratch/writer/ef_final/in/shard0 scratch/writer/ef_final/seg/shard0   # or sbatch/writer_ef_seg.sh per shard
python tools/writer/ef_score.py --in scratch/writer/ef_final/in --seg scratch/writer/ef_final/seg --out temp/writer/ef_final
```

## 11. Gotchas

- Run scripts from the worktree ROOT: the editable install points at `vggt-frameselector`; only cwd-first `sys.path` makes `training`/`writer`/`frame_selector` import from `vggt-writer`.
- New worktrees need `scratch`, `data`, `evaluation/{volumes,checkpoints,comparison_figures}` symlinks recreated (done here).
- `--cand-source phase` runs: their in-training `gain` and `best.pt` come from LEAKY val; evaluate `last.pt` with `val_testselect.py` / `eval_writer.py`.
- Aux loss flags default to 0.1 / 1.0 in code; pass 0 for reconstruction-only.
- Two eval processes on one 48 GB GPU can OOM on M&Ms; use one, or `expandable_segments`.
- The interactive GPU counts toward the user's 4-GPU budget; spgpu2 caps at 4 concurrent jobs (`AssocGrpGRES` when exceeded).
- `splat_to_volume` drops points beyond the outermost plane: clamp z in any no-model placement probe.

## 12. User decisions this session

- Selector is only a baseline; the goal is all frames, model-internal choice, real pixels only.
- af60/hrv60 test arms (≈ real 4.8 s per slice); no `evaluation/` edits without asking (arms registered at runtime instead).
- Up to 4 L40S on spgpu2 / `jjparkcv_owned1`; CPU jobs on `standard` / `jjparkcv98`.
- Per-patch-score variant as a 4th run (requested).
- Reconstruction-only run instead of my auxiliary losses (approved after I disclosed them).
- Test against BOTH the current selector and the oracle phase+rest one-frame pick; no retraining of the selector unless the writer lands between them.
- 2026-10-04/05 goal: definitive YES/NO/PARTIAL on the core question only; MIITT / real data, drift-noise stress rebuild, n=180 and ZPressor-style anchor improvement explicitly OUT of scope; 2-pass anchor choice IN; EF/VTC requested after the verdict (§9c).

## 13. Open / next

- ~~Evaluate the selector-trained run, the fair control and the per-patch run on the 40 test bundles~~ → done, §9b (verdict YES).
- ~~VTC/EF~~ → done, §9c: shapes (Dice LV ED, RV) better, LV EF/curve NOT significantly better than
  the selector and equal to the 4-pass no-learning arm; the writer flattens the EF slope (0.85).
  Breathing EPE for the writer not measured.
- The remaining −1 dB to the oracle pick is the anchor (writer on oracle anchors 33.22): a learned
  phase+rest anchor picker (the writer's own 2-pass choice is NOT it, §9b) is the next lever; M&Ms
  (−4.1 to the oracle) is where it matters most.
- Realism checks (out of scope here): end-expiration drift + GT level offset, RT noise/resolution,
  real MIITT data.
- Full n=180 af60/hrv60 (build 360 bundles via a CPU array) and MIITT (13 subjects, real data; needs an input adapter).
- The ~5 dB the frozen model loses on good frames (36.17 → 31.15) is a separate lever; the gap to the oracle pick is mostly frame choice + this.
- Parts of frames needs a valid oracle (weight by agreement at the voxels a pixel writes).

## 14. Evaluation v2 (2026-10-04 evening; goal: a definitive YES/NO/PARTIAL)

A 3-critic debate on the §9 plan found it could not give a definitive answer: (1) the §9 control
evaluation was broken — `eval_writer.py:146` ran the duplicate control through the 2-pass
own-top-k path, so at test it got real distinct frames, not the copies it was trained on;
(2) no honest naive multi-frame baseline (untrained hole filling alone is +1.1 dB on val);
(3) the hole metric cannot fail (the control has holes 0.0 at step 0); (4) af60 and hrv60 are the
same 20 subjects, so the pooled n=40 test is pseudo-replicated, and picking the "best writer" on
test is selection bias. New evaluator `tools/writer/eval_writer2.py` (the §9 `eval_writer.py` is kept
unchanged as provenance), summary `eval_summary2.py`, mechanism dump `mech_dump.py`, checks
`test_eval_writer2.py`.

**Arms** (all on the SAME selector top-16 per plane, same frozen trunk, same native-256 splat):
`sel_anchor` (selector one-frame), `sel_writer`, `sel_writer_dup` (writer, cands = copies of the
anchor), `sel_control` (control writer trained AND evaluated on copies), `sel_untrained` (zero
heads: pure hole filling), `sel_equal16` (all 16 at equal weight, no warp), `sel_pass4` (frozen
model run 4× with selector top-1..4 as anchors, equal weights; no writer), `sel_2pass` (the writer's
top-scored candidate per plane becomes the anchor; trunk + writer rerun), `sel_fill{03,05,07}`
(composite `where(C0 >= th, V0, V)`: hole FILLING only), `orc_anchor`/`orc_writer` (true-breathing
oracle anchors; reference only). The selector cannot rank its own plane, so the reference plane's
candidates are seeded random frames; the trained writer sees exactly that in training, but the two
naive arms (`untrained`, `equal16`) keep the reference plane at frame t only (prove-it finding).
**Metrics**: heart PSNR, per-slice 2D SSIM over the heart bbox, sharpness ratio, hole fraction,
`psnr_holes` = PSNR on the anchor-only holes (C0 < 0.5) of that anchor set, non-anchor weight
share, and each anchor set's true phase error / |dz|. Every volume is saved as float16 under
`scratch/writer/eval_vols/<tag>/`. **Statistics**: af60+hrv60 averaged per subject → n=20, paired
Wilcoxon, Holm over the primary list (vs selector, vs control, vs best naive, 2-pass vs 1-pass,
per-patch vs per-frame); per-source numbers descriptive only. Verdict thresholds in the goal:
YES = ≥ +1 dB vs selector AND ≥ +0.5 dB vs both the control and the best naive (Holm p < 0.05),
SSIM/sharpness not worse; NO = < +0.3 dB vs both; else PARTIAL. The writer (run + 1-/2-pass) is
chosen on honest val before the single test run.

**Verification before freezing the code** (`temp/writer/eval2_smoke_v2/`, `temp/writer/val_checks.jsonl`,
`temp/writer/test_eval_writer2.log`): (i) reproduces the §9 step-2000 numbers on ACDC_patient102
af60 to 3 decimals (sel_anchor 19.844, sel_writer 25.029, orc_anchor 25.039, orc_writer 26.217);
(ii) untrained writer on val +1.077 dB = the step-0 log; (iii) control fed copies on val +0.334 dB =
its own step-500 in-training val; (iv) 7 invariant checks each with a fault that fires
(`model_passes` single pass == anchors-only V0 to 2e-7; dup cands all == anchor; 2-pass with
argmax=anchor == 1-pass to 5e-7; naive arms' reference plane == t; SSIM identity/blur;
`psnr_holes` restricted; fill composite limits — coverage can exceed 1, so the "writer" limit is
th > max C0); (v) prove-it review, 3 reviewers: no number-changing bug beyond the reference-plane
point above; added slot-0 == reference-plane assert, provenance check on skip-existing JSONs,
atomic JSON writes, summary assert on identical arm sets, `val_testselect --dup` guard.

One-bundle smoke (ACDC_patient102 af60, §9's step-2000 true-phase writer; control at step 500):
sel_anchor 19.84, sel_writer 25.03, writer on copies 19.83, control 20.03, untrained 21.41,
equal16 19.15, pass4 22.09, 2-pass 24.09 (its anchors |dz| 0.35 mm vs 5.0 mm, phase err 1.20 vs 0.98),
fill-only 23.09, oracle pick 25.04. Not a result (n=1); it shows every arm is distinct and the
gain on this bundle is entirely from new frames (copies = anchors-only).

**Mechanism (VAL, 30 episodes, §9's step-2000 writer; `temp/writer/mech_recon_only_s2000/`):**
score vs true |dz| Spearman 0.72 per plane, vs phase error 0.07 → the score is a BREATHING
detector, not a phase detector (phase is already handled by the selector's candidates); 92% of the
plane weight goes to rest frames (|dz| < 1 mm); the writer's argmax frame has |dz| 0.93 mm vs the
anchor's 5.0 mm (best available in the top-16: 0.10 mm); the rigid head barely moves (0.82 mm mean
offset vs 5.5 mm true shift, error 5.8 mm) and the non-rigid residual is 0.68 mm with no relation
to phase error (Spearman −0.08). So the trained writer SELECTS rest frames and fills; it does not
correct breathing by shifting, nor cardiac phase by warping. 45% of the selector's top-16 are at
rest (43% of all 60 frames).

**Report arm: the true-phase-trained writer at its END (`w_d4_recon_only`, step 6000; honest
selector candidates; `temp/writer/eval2_recon_only_s6000/summary.txt`; n=20 subjects, af60+hrv60
averaged; the control column here is a step-500 placeholder, not the verdict's control).**
Honest val gain fell from +2.01 (step 1000–1500, §7) to +1.18 at 6000: more training on
true-phase candidates hurt the honest number. Test, heart PSNR:

| arm | PSNR | SSIM | sharp | hole | holes-PSNR |
|---|---|---|---|---|---|
| selector one-frame | 25.98 | 0.778 | 0.73 | 0.211 | 21.6 |
| writer (step 6000) | 27.90 | 0.857 | 0.93 | 0.002 | 27.2 |
| writer on copies / control(step 500) | 26.18 / 26.18 | 0.78 | 0.69 | 0.00 | 22.1 |
| untrained (hole filling) | 27.10 | 0.811 | 0.68 | 0.001 | 23.7 |
| equal weights, 16 frames | 25.39 | 0.771 | 0.62 | 0.001 | 23.5 |
| **frozen model, 4 passes (selector top-1..4), equal weights** | **28.26** | 0.848 | 0.70 | 0.018 | 25.5 |
| 2-pass (writer picks the anchor) | 28.37 | 0.866 | 0.90 | 0.002 | 25.4 |
| oracle phase+rest pick | 31.46 | 0.931 | 0.90 | 0.081 | 21.9 |
| writer on oracle anchors | 28.10 | 0.864 | 0.93 | 0.001 | 27.2 |

- writer − selector +1.92 (p=1e-5); writer − copies +1.72 → the gain IS from new frames;
  fill-only (`where(C0>=0.5, V0, V)`) gives +1.82 of it and "replace" only +0.10 (p=0.5): at this
  checkpoint the writer is a hole filler.
- **writer − best naive (4 frozen-model passes) = −0.37 dB (p=0.25)**: this checkpoint does NOT
  beat the no-learning multi-pass baseline — a NO under the goal's rule for this checkpoint. The
  4-pass arm costs 4 trunk passes (vs 1 + the writer); it is "naive" in learning, not in compute.
- 2-pass anchor +0.47 over 1-pass (p=4e-5; 90% of subjects); its anchors are at |dz| 1.6 mm vs the
  selector's 5.5 mm, phase error 1.36 vs 1.22. Still −3.1 dB to the oracle pick.
- This writer HURTS oracle anchors (−3.36 dB, share 0.88): trained to distrust its anchors, it
  overrides good ones. Per source writer − selector: ACDC +1.9, CMRx23 +2.4, CMRx24 +2.9,
  CMRx25 +2.3, M&Ms +0.2 (n=4 each). af60 / hrv60 separately: 27.57 / 28.23 vs selector
  25.95 / 26.01 vs 4-pass 28.19 / 28.34.
- The §9 step-2000 checkpoint of the same run scored 29.21 / 29.54 (same `sel_writer` arm, old
  evaluator — identical arm construction): later training LOST ~1.4 dB on test. The verdict arms
  are the selector-trained runs (§8), chosen on val at step 6000.

**Model selection on honest VAL (2026-10-05, all three selector-trained runs finished 6000 steps;
`temp/writer/val_final_select.jsonl`, 30 val episodes, absolute heart PSNR; anchors-only 25.10):**

| writer (step 6000) | 1-pass | 2-pass (writer picks the anchor) |
|---|---|---|
| `w_d4_selcand_recon` (per-frame score) | **28.43** (+3.33, 97% win) | 27.37 (anchors-only rises to 26.67, writer adds +0.70, share 0.11) |
| `selcand_patch_recon` (per-patch score) | 28.29 (+3.19) | 28.29 (identical: no plane re-anchored) |
| `selcand_dup_ctrl` (copies) | 25.39 (+0.29) | — |

Chosen for the single test run: **`w_d4_selcand_recon`, 1-pass**. The in-training val curves
(`scratch/writer/runs/*/log.jsonl`) agree: main +2.60 @3000 → +3.33 @6000, per-patch +2.56 → +3.19,
control +0.14 → +0.29. Test snapshots: `temp/writer/snap_<run>_s6000/`.
