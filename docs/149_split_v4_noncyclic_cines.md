# 149 — Split v4: drop GT cines that do not close into one cardiac cycle

> **TL;DR & takeaway** (2026-12-16 → 12-18; measured, nothing trained; user decision 2026-12-18)
> - **Problem.** Every multi-beat simulation (training `hrv_positions`/`render_frac`, eval af/hrv bundles) treats the 12 GT frames t0..t11 as ONE closed cardiac cycle and joins t11 → t0 (positions in (11, 12) blend t11 with t0). In some cines t11 is nowhere near t0: the acquisition stops before the LV refills, or starts at end-systole so systole is missing. For those subjects the simulated multi-beat sequence, the blended GT and the Pvol target phase φ near the wrap are not a real heart.
> - **It is the original data.** 7 CMRxRecon2025 cine files re-downloaded from the organisers' Drive are sha256-identical to ours, all with 12 frames (§2). The CMRx2025 paper says nothing about cycle coverage.
> - **Rule (user-chosen by eye, §5):** on the CineMA-acdc LV curve, f = (LV − min)/(max − min), **wrap = |f(t11) − f(t0)|; exclude if wrap ≥ 0.6**. In words: the t11 → t0 step spans at least 60% of the subject's whole LV range (t11 has refilled less than 40%, or the cine runs ES → ED).
> - **Result:** `training/splits/pooled_curated_v4.txt` = v3 minus 106 → **550 / 75 / 144** (train / val / test). 96 truncated-diastole + 10 systole-missing. 99 of 106 are CMRxRecon2025 (train 172 → 99, val 20 → 12, test 38 → 20); 3 ACDC, 4 CMRx23, 0 CMRx24, 0 M&Ms. Per-subject list `training/splits/qc_exclude_cycle_v4.csv`.
> - **Cross-check:** a segmentation-free image metric (t11 vs t0 pixel distance) agrees with the LV rule (r = −0.80 with refill over 875 subjects); every excluded subject has image jump ≥ 1.55× the median frame step (closed cines: 95th pct 1.41) (§3).
> - **Diversity cost:** all 16 centres and 4 pathology groups remain; scanner UIH umr680 is lost entirely; CIMAX and Sola keep 1 subject, umr670 keeps 2 (§6).
> - **Lessons.** (i) Blinded AI-agent visual grading of small thumbnails UNDER-called truncation (53 of 143 metric-flagged subjects graded "closes", but their image metric says otherwise) — don't use it as the arbiter (§4). (ii) A relative rule ("jump ≥ k × the cine's largest frame step") was rejected: steep systole inflates the denominator and keeps flat, clearly truncated cines (§5).
> - **LIVE since 2026-12-23 (user decision), as v5 = v4 minus 32 train subjects with a wrong CineMA GT segmentation (518/75/144; val/test unchanged; effect not measured):** wired into `default.yaml`, `train_final_518.sh`, the Dangi baseline and the eval defaults. Existing eval bundles are still v2-built; `paths.filter_by_split` / `qc_excluded` now drop the v3 and v4 exclusions, so val/test scoring is 75/144. v5 removes the last Sola subject; §6's diversity counts are v4's. Results before 2026-12-18 are on v2/v3.
> - **Cost of training on v4 (measured, one seed, docs/148 §8g on exp/phase-query):** on the v4 test (144), v4-trained minus v3-trained: |ΔEF| +0.05 pp n.s., heart PSNR −0.15 dB, VTC NMAE +0.33 pp. The per-scanner split of this comparison is not done.

## 1. Background: why closure matters

- Cine = 12 GT frames per subject (T = 12 always). The study (docs/148, branch `exp/phase-query`) uses:
  - **training**, `latent/train.py` (exp/phase-query): `hrv_positions(D, n_frames=60)` draws acquisition times over several beats (beat length ~N(1, 0.15)), maps each to a fractional cine position `% 12`; `render_frac` blends frames `lo % 12` and `(lo + 1) % 12`. A position in (11, 12) is a blend of t11 and t0. The GT target is rendered the same way.
  - **evaluation**, `evaluation/src/engine/build_af_bundle.py`: `pos_compress` (hrv) and `pos_physio` (af) produce positions, `render_phase` blends with `p % T`.
  - **target phase φ (Arm P, Pvol)**, `latent/phase_label.py`: ED = argmax LV → φ 0, ES = argmin → φ 0.5, cyclic interpolation joining t11 → t0.
- All three assume t11 → t0 is one ordinary frame interval. Measured exposure before v4 (Task114 LV, v2 test): targets in the (11, 12) blend ≈ 8% (hrv60) and 5–6% (af60) for the affected subjects.
- Two failure kinds, both seen in images (§3):
  - **diastole_truncated** (96): t0 = ED, the cine ends while the LV is still refilling (median f(t11) of these 96 = 0.19). The next beat's t0 is a jump back to ED.
  - **systole_missing** (10: Siemens Prisma Center006 8, umr790 Center006 1, umr880 Center003 1): t0 ≈ ES and LV rises monotonically to ED at t11 (e.g. Prisma P007: 68 → 141 mL); the whole ED → ES contraction lies inside the t11 → t0 join. Starting at ES is not the problem by itself — the problem is that no frame covers systole. Refill alone misses this kind (refill = 1), hence the symmetric `wrap` rule.

## 2. Original-dataset check (CMRxRecon2025)

- Script: `latent/scripts/cmrx25_redownload_check.py` (exp/phase-query). Fetches only byte ranges of the organisers' Drive zip parts (rclone `cat --offset --count`, root folder id in the script; parts of 8e9 bytes, zip64, password from the challenge), extracts the member with CRC check, compares sha256 with our files. Must run on the login node (compute nodes have no internet).
- 7 `cine_sax` files from TaskR1, TaskR2 and TrainingData-updated: Aera P007, umr780 P010, Sola P007, Prisma P011, Aera P040, CIMAX P022, umr680 P015 → **all sha256-identical, all nt = 12**.
- The CMRxRecon2025 paper (arXiv 2512.21652, read in full) states no frame count or cycle-coverage protocol. Truncation clusters by scanner (umr680 19/19 excluded, umr670 13/15, CIMAX 9/10), consistent with a per-protocol trigger window (INFERENCE, not documented by the organisers).
- Brightness note: cine frames darken over time and are bright again at t0 (bSSFP / trigger effect). That alone is not evidence of truncation; the LV curve and the image metric (z-scored per frame and slice) are.

## 3. Measurement

- **Segmentation:** CineMA-acdc (the project segmenter since docs/147 §10) on every v3 GT cine, all three splits:
  - train: `seg_cinema_acdc_s0_traingt` (7536 segs, `latent/scripts/traingt_cinema.sh`, exp/phase-query);
  - val: `seg_cinema_acdc_s0_valgt` (docs/147 §14);
  - test: `seg_cinema_acdc_s0_testgt` (2160 segs, SLURM job 1279375, 2026-12-17; `SET=test bash latent/scripts/traingt_cinema.sh`).
  - all under `scratch/eval/_segmenter_audit/`; manifests `inputs_{train,val,test}gt_manifest.csv`. No Task114 numbers are mixed in (an earlier draft used Task114 for val/test; superseded).
- **Metrics:** `tools/cycle_check.py metrics` → `training/splits/cycle_check_v3_cinema.csv` (875 rows: lv0..lv11, ed, es, refill, img_far, img_jump, d0_*). Re-running it on this branch reproduced the exploratory file bit-identically (max abs diff 0.0).
  - `refill = f(t11)`; `wrap = |f(t11) − f(t0)|` (computed in the builder).
  - **Image metric (segmentation-free in time):** inside the dilated LV+MYO union over all phases, z-score each frame per slice, D(a, b) = mean |a − b|. `img_far = D(t11, t0) / max_k D(tk, t0)`; `img_jump = D(t11, t0) / median_k D(tk, tk+1)`. Closed cine: far ≈ 0.4, jump ≈ 1.
  - Agreement: corr(refill, img_far) = −0.80. img_far by refill bin: ≤ 0.25 → 0.94; 0.25–0.5 → 0.78; 0.5–0.6 → 0.65; 0.6–0.8 → 0.55; ≥ 0.8 → 0.40. By source (median img_far): M&Ms 0.30, ACDC 0.37, CMRx24 0.51, CMRx23 0.52, CMRx25 0.75.
- **Close-ups** (`tools/cycle_check.py render`: 5 LV planes apex → base, cols ES, t8..t11 | t0..t2, LV contour, LV curve + image distance):
  - `149_sources/closeup_closed_Aera_P024.png` — closed: the basal plane already shows LV at t10–t11.
  - `149_sources/closeup_truncated_umr780_P037.png` — truncated: basal plane shows atria t8–t11, LV only from t0.
  - `149_sources/closeup_truncated_umr680_P031.png` — contracts for all 12 frames, ES at t10, then jumps to ED.
  - `149_sources/closeup_systole_missing_Prisma_P007.png` — t0 = ES, t11 = ED.
  - `149_sources/cmrx25_cycle_examples.png`, `149_sources/es_start_lv_curves.png` (10 systole-missing curves vs 3 closed CMRx25).

## 4. Blinded AI visual review (not used as the arbiter)

- 232 blinded figures (images only; 3 planes × t0..t11 + t0; opaque codes): 143 metric candidates (refill < 0.5 at the time), 59 borderline (0.5–0.6), 30 controls (refill ≥ 0.8). 4 AI subagents, 2 independent graders per figure. Scripts: `latent/scripts/cycle_review.py` (exp/phase-query).
- Controls 30/30 "closes" (no over-calling). Candidates: both "truncated" 52, both "closes" 53, disagree 38; inter-grader agreement ≈ 80%.
- The 53 "both closes" candidates have median img_far 0.71 / img_jump 1.79 (controls 0.39 / 0.95), and close-ups show clear partial refill (e.g. umr780 P037, umr680 P031: slow, small-amplitude contraction invisible at thumbnail size). **Conclusion: thumbnail grading under-calls truncation; the LV curve plus image metric are the evidence.** These graders were AI agents, not humans — say so when citing.

## 5. Choosing the threshold (with the user, by eye)

Each candidate rule was shown as LV-curve grids (removed vs kept) and judged by the user:

| rule | excluded | outcome |
|---|---|---|
| refill < 0.5 (Task114 val/test) | 130 | first draft; misses systole-missing; mixed segmenters |
| wrap ≥ 0.5 | 135 | user: "t11 need not equal t0" — normal late-diastolic filling moves the LV in one frame too (closed cines' largest frame step: median 0.40, p90 0.53) → too loose |
| wrap ≥ 2 × own max step | 105 | user: some nearly-filled curves still removed → stricter |
| wrap ≥ 3 × own max step | 57 | **rejected**: steep systole inflates the max step, so flat, clearly truncated cines were kept (Prisma P001 f(t11) = 0.13, Prisma P027, umr880 P009, CIMAX P006) |
| wrap ≥ 0.7 | 80 | user: "a little less strict" |
| wrap ≥ 0.65 | 89 | user: "can remove a bit more" |
| **wrap ≥ 0.6** | **106** | **accepted (2026-12-18)** |

- Counts at other thresholds (no natural gap; the cut is a judgement): 0.4 → 187, 0.5 → 135, 0.6 → 106, 0.7 → 80, 0.8 → 54.
- Final grids (`tools/plot_cycle_grids.py`): `149_sources/v4_removed_{1,2,3}.png` (106, red), `149_sources/v4_kept_borderline_1.png` (29 kept with 0.5 ≤ wrap < 0.6, blue), `149_sources/v4_kept_typical_1.png` (random 24 kept, green).
- Kept borderline subjects are still refilling at t11 (40–50% refilled); they retain a smaller wrap artefact. Accepted cost.
- Curves that look noisy (possible CineMA error) but are excluded anyway because the image metric also shows t11 ≠ t0: Prisma P023 (376–435 mL, EF ≈ 14%), R1val Vida P012, umr790 P004 (img_far ≥ 0.86).

## 6. Result and diversity

| split | v3 | excluded | v4 | CMRx25 v3 → v4 |
|---|---|---|---|---|
| train | 628 | 78 | **550** | 172 → 99 |
| val | 84 | 9 | **75** | 20 → 12 |
| test | 163 | 19 | **144** | 38 → 20 |

- Excluded by source: CMRx25 99, CMRx23 4 (train 3, val 1), ACDC 3 (train 2, test 1), CMRx24 0, M&Ms 0.
- Per scanner (excluded / total in v3, `manifest.csv` vendor + scanner_model): UIH umr680 19/19 (lost), umr670 13/15, umr790 9/14, umr780 11/38, umr880 3/23; Siemens 30T CIMAX 9/10, 15T Sola 4/5, 30T Prisma 18/40, 15T Aera 5/33, 30T Vida 4/25, MAGNETOM Vida 4/140, Siemens (model n/a) 3/360; Philips 30T IngeniaCX 4/8. Every other scanner 0.
- Centres 16 → 16, pathology groups 4 → 4. Unseen-vendor holdouts of v2 (Canon, CMRx25 Center012 Philips) stay val/test-only.

## 7. Alternatives considered (3-agent debate, 2026-12-18)

- Premises given to all: gating-free real-time goal; multi-beat simulation is the training/eval proxy for it; no ECG/self-gating/extra reference frames; `evaluation/` is user-curated.
- **A — filter (chosen):** one-line rule, zero code change in training/eval, removes the bad input, GT and φ together; cost = data/scanner diversity.
- **B — keep, never cross the wrap** (clamp positions to [0, 11] / hold at t11): no blended pixels, but a fake hold and still a jump to ED each beat; needs an `evaluation/` change (bundle rebuild) and a per-subject branch in training. Its best argument: the defect touches ~1% of test targets yet filtering drops 13% of test subjects, and ED/ES (EF GT) are observed.
- **C — judge:** the missing part (median ~3/4 of diastole) cannot be simulated honestly by any rule, so filter; measure the diversity cost instead of arguing it. Switch to "filter val/test, keep train with (11, 12) rejection-sampling" only if a v3-trained arm beats a v4-trained arm on the v4 test set (EF/VTC or motion PSNR) or shows per-scanner degradation.
- My note on B's 1% figure: it counts only the (11, 12) blend; the simulator stretches the 12 frames over a whole beat, so the timing of every beat of these subjects is distorted (INFERENCE, not measured).

## 8. Reproduce

```bash
# 1) CineMA segs of the GT cines (GPU; train/test — val came from docs/147 §14)
SET=train bash latent/scripts/traingt_cinema.sh        # exp/phase-query; SET=test likewise
# 2) per-subject metrics (CPU, ~2 min on 4 cores, compute node)
python tools/cycle_check.py metrics training/splits/cycle_check_v3_cinema.csv --procs 4
# 3) split + exclusion list (asserts 550/75/144; never overwrites)
python tools/build_curated_split_v4.py training/splits/cycle_check_v3_cinema.csv
# 4) figures
python tools/plot_cycle_grids.py training/splits/cycle_check_v3_cinema.csv docs/149_sources
python tools/cycle_check.py --metrics training/splits/cycle_check_v3_cinema.csv --procs 4 render <out_dir> <id> ...
```

## 9. Open items

- DONE 2026-12-23: v4 wired into training configs / eval defaults (existing eval bundles are v2-built; filter by `pooled_curated_v4.txt` ids).
- Re-report the phase-query study (docs/148) on v4; the Pvol_int N=60 eval launched 2026-12-17 runs on v2 test — stratify closed vs excluded subjects there.
- Paired diversity check (§7 C).
