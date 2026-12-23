> **TL;DR & takeaway** (2026-12-10; measured, nothing trained; 69 test subjects with expert ED/ES labels = 21 ACDC + 48 M&Ms)
> - **DECISION (user, 2026-12-11, §10): use CineMA-acdc as the EF/volume segmenter from now on; no fine-tuning.**
>   - Why: it ties Task114 on EF/VTC, is far closer to expert LV EDV/ESV under the eval's ROI crop, is crop-invariant, and is ~15× faster.
>   - The original 2026-12-10 verdict below ("keep Task114") was based on EF only and on continuity with paper numbers. It is superseded.
> - **Split v3 (§15, 2026-12-15, user decision):** `training/splits/pooled_curated_v3.txt` (628 / 84 / 163) = v2 minus the 23 subjects whose GT cine **CineMA-acdc** cannot segment (17 test §13b + 6 val §14; list `training/splits/qc_exclude_cinema_acdc.csv`). Dropped from every metric, PSNR included. v2 = every result before 2026-12-15.
> - **Wired in and re-scored (§16, 2026-12-15/16, merged to main `b4a5ead`):** eval chain (`run_seg.sh` / `ef_dice.py`, default `SEG_CFG=cinema_acdc`) and training EF val (`ef_seg_backend: cinema`, `cardiac_phase_cinema_acdc.csv`) use CineMA; training stays bit-identical. Re-scored on v3: af12 + hrv12 (31 arms × 163) and the vote N sweep (R/L/C2 × 326), stored beside the Task114 files (`ef_cinema_acdc/`, `summary_v3_cinema_acdc.json`). af12 EF MAE: sel_B_roi_20k 4.22, diff1000 7.32, Fetal 8.75, CineVol 11.39 pp; ranking vs Task114 Spearman 0.97. **Not re-scored:** the 17 gated pooled `_ef/` arms (still Task114 / v2).
> - **Every comparison arm re-scored with CineMA-acdc (§11, 2026-12-14); Task114 results untouched.**
>   - **af12:** the LV ranking holds (Spearman 0.97; VGGT #1, Fetal +1.4 n.s.). RV flips: Fetal beats VGGT by 6.2 pp (p < .001).
>   - **Vote arms:** the variant ranking does not transfer (Spearman LV 0.52, RV 0.01). R336/R518/R224i518/R224s518/R336_seed1 beat R on LV under both segmenters. On RV only L does; the other RV wins over R are Task114-only.
> - **R recon vs EXPERT labels (§12, 2026-12-15):** CineMA-acdc beats or ties Task114 on R's volumes: LV EDV abs 6.6 vs 10.7 %, LV ESV 12.4 vs 15.4, RV EDV 7.6 vs 10.5; RV ESV and EF tie. CineMA's larger pseudo-truth errors are an artifact of comparing against GT cine. **Report CineMA-acdc only; no Task114 row.**
> - **GT-reference QC (§13, 2026-12-15):** a visual check of every GT-cine CineMA segmentation found 9 of 179 subjects (5 %, all CMRxRecon) with broken GT masks: RV missed at ES, RV labelled myo/LV, or LV/RV label swaps. They are excluded from all pseudo-truth scoring: `results/gt_qc_exclude_cinema_acdc.csv`. Numeric screens (e.g. RV EF > 80) catch only 4 of the 9. **QC2 (§13b, full per-subject figures, 8 agents, both segmenters, every MAJOR re-checked) raised it to 17 / 180** (new: CineMA invents LV+MYO inside large RVs on CMRx25 Aera/Sola; 3 M&Ms confirmed by expert error). Task114 has its own 11-subject list with only 2 shared — the list is per segmenter.
> - *(2026-12-10)* On every input the eval actually sees (GT, GT × ROI, real recons), no segmenter is reliably better on **EF** after Holm correction. Task114's own EF error is below the recon errors we report.
> - **(i) Task114's error floor vs expert labels:** LV EF MAE **4.6 pp** [3.6, 5.7] (median 3.2) on the expert frames. Under the exact eval protocol (12-phase GT cine × ROI, curve max/min) it is **5.2 pp** [4.2, 6.2]. RV is about 5 pp. CineMA is 3.9–4.9 pp on the same inputs (no significant difference). This is the scale of published inter-observer LV-EF variability (recalled, not re-checked).
> - **(ii) The heart-ROI crop costs ~0 pp of EF** (Task114 Δ +0.01 [−0.5, +0.6]). It is **not free for volumes**: Task114's LV EDV bias goes −4.5 % → −9.6 % and ESV +2.6 % → −6.9 %. Both shrink, so EF cancels. Absolute volumes under the crop are biased low for every method.
> - **(iii) Blur.** Task114 is fine at in-plane σ 1.4 mm and at through-plane blur. It **collapses at σ ≥ 2.8 mm** (RV EF median AE 9.3 → 22 pp; 6 LV and 18 RV EFs undefined at 4.2 mm). CineMA degrades gracefully. But no real recon is that blurry: in-plane gradient energy relative to GT is 0.59 for VGGT, 0.71 for Fetal and 0.79 for SVRTK, versus 0.43 at σ 2.8 mm. Task114's collapse is outside the regime we evaluate.
> - **(iv) On real recons the result is mixed by arm.** VGGT: Task114 8.8, CineMA-acdc 7.9, CineMA-mnms 10.7 pp (only acdc-vs-mnms survives Holm). Fetal: 8.8 / 6.5 / 8.0 (failure-penalised). SVRTK: 32–37 for all. **The LV method ranking is stable** (SVRTK ≪ VGGT ≈ Fetal). **The VGGT-vs-Fetal LV gap depends on the segmenter:** a tie under Task114 (0.0 pp) versus Fetal better by 1.3–2.7 pp under CineMA. **The RV ranking flips** between segmenters. **Paper-style pseudo-truth error inflates the VGGT−Fetal gap by ~1 pp (LV) and 2–3 pp (RV)** versus the expert reference.
> - **Paper's af12 result under a segmenter swap (§5):**
>   - **LV holds:** VGGT ties or beats Fetal under all three segmenters (gap −1.4…+0.1 pp; Task114 reproduces the paper's 7.49 / 7.79).
>   - **RV flips:** both CineMA models put Fetal ahead by 5–6 pp (p < .001). Any RV-EF claim needs a second segmenter or should be dropped.
> - **Latent-fusion vote arm R, all frames (N = 60), §8 (added 2026-12-11; 179 test subjects × af60/hrv60, pseudo-truth):**
>   - **Its EF holds under every segmenter:** LV |ΔEF| 3.0–3.2 (Task114), 3.6–4.1 (CineMA-acdc), 3.3–3.7 (CineMA-mnms); RV 4.5–5.3 / 6.4–7.6 / 6.1–6.8 pp.
>   - **0 segmentation failures** for any segmenter on 43,200 volumes each. R's recons segment like GT cine: inter-segmenter Dice changes by ≤ 0.016 from GT to R.
>   - Task114 gives R its lowest error. CineMA adds 0.3–0.9 pp on LV and 1.4–2.2 pp on RV (the RV and hrv60-LV gaps survive Holm). R under-contracts under every segmenter (LV bias −1.2 to −3.2, RV −3.7 to −7.2).
> - **(v) Switch / fine-tune?** No: no measured win on our inputs, and switching re-baselines every number. Worth adopting instead:
>   - report failures (undefined EF) as failures, not drops;
>   - add a second segmenter as a robustness row for method comparisons, especially RV;
>   - never compare absolute volumes across crop protocols.
> - **Bugs/caveats found by the 5-agent verification and fixed before any number here:**
>   - EF = 100 % when ESV = 0;
>   - the CineMA-acdc checkpoint needs base-first slices (+0.10 Dice);
>   - Task114 failures were silently dropped (this changed the Task114 VGGT-vs-Fetal verdict from "Fetal better" to a tie);
>   - one subject overlaps Task114's training set (excluded).
> - **Report:** `_html/147_segmenter_audit.html`. **Data:** `scratch/eval/_segmenter_audit/`. **Code:** `tools/segmenter_audit/`.

# 147 — Segmenter audit: Task114 vs CineMA, crop and blur cost

## 1. Question and design

Every EF/Dice number in the paper comes from one public segmenter, nnU-Net v1 Task114 (M&Ms; docs/15).
It is applied to the reconstruction and to the gated GT, both masked to `mask_heart_pad10` (docs/104, 107).
The reported error is pseudo-truth (recon-seg EF vs GT-seg EF). This audit measures the segmenter against **expert labels**.

**Subjects.** All test-split subjects with expert ED/ES labels: 70 (21 ACDC official *testing*, 49 M&Ms-1).
**MNMs_C2J0K3 is excluded** from every statistic, leaving **n = 69**. It comes from M&Ms-1 *Training/Labeled*, which is the training set of Task114 and of CineMA-mnms. It stays in `per_case.csv`.

**Label alignment** (`align_labels.py`). Native expert ED/ES frames (image + label) go through the exact chain that builds our data:
1. `convert_to_sax_layout` reframe;
2. `get_canonical_transforms`;
3. labels nearest.

Proof:
- reframed ED == on-disk `sax_frame_00`, bit-exact;
- canonical ED == gated `cine_gt` t0 (|Δ| ≤ 2.4e-4, fp16);
- ES == `cine_gt`[es_j] for the 40/70 subjects with ES on the 12-phase grid.

**Fault injection: the alignment check catches misaligned labels** (`fault_injection.py` → `fault_injection.csv`).
- Detector: LV Dice between an independent segmentation of the same image (Task114 and CineMA-mnms on GT × ROI) and the label.
- Threshold: the minimum Dice over the 69 aligned subjects, so 0/69 false alarms by construction.
- Absolute catch rate per injected fault:

  | fault | caught |
  |---|---|
  | z-flip | 69/69 |
  | the on-disk `--inject-fault` subject (`aligned_FAULT/ACDC_patient102`) | 1/1 |
  | x-flip | 65/69 |
  | ED/ES label swap | 63/69 |
  | 1-slice z-shift | 60/69 |
  | 4-px (5.6 mm) in-plane shift | 51/69 |
  | 2-px (2.8 mm) shift | 10/69 |

- Paired (fault Dice < the same subject's aligned Dice): 69/69 for every fault except the z-shift, which is 67/69.
- So any misalignment ≥ ~4 px or ≥ 1 slice, or a wrong frame, would have shown up. A 2.8 mm shift is within segmenter noise on an absolute threshold, but is still caught pairwise.

The **af12 `cine_gt` cannot be used**: its phases are rhythm-warped (e.g. ACDC_patient105's ED appears at af12 phases 3–4). So recon conditions use the **gated cohort**, and §5 covers af12 separately.

**Segmenters.**
- **Task114**: `nnUNet_predict -t 114 -m 3d_fullres -tr nnUNetTrainerV2_MMS`, as `run_seg.sh` runs it.
- **CineMA** (HF `mathpluscode/CineMA`, fine-tuned `mnms_sax` and `acdc_sax`, seed 0):
  - its documented preprocessing: 1 × 1 × 10 mm, 192² crop, clip 0.95/99.5 %, uint8, min-max, pad 192×192×16;
  - crop centred on our heart ROI. The "-LVc" control centres on the expert LV as CineMA does and costs nothing;
  - base-first slice order for the acdc checkpoint (§6).

**Conditions.**
- GT full FOV;
- GT × ROI;
- blur: in-plane σ 1/2/3 px (1.4/2.8/4.2 mm) or through-plane σ 0.5/1 slice, then ROI;
- gated recons × ROI, 12 phases: GT cine, VGGT `final518_diff1000_ep300`, Fetal CMR 4D, SVRTK.

**EF.**
- GT conditions: from the two expert-labelled frames.
- Recons: eval protocol (`ef_dice.ef_of`) vs expert EF.
- **Failures** (structure vanishes → EF undefined) are counted, not dropped. The penalty is max(exp, 100 − exp).

**Stats.** Subject bootstrap CIs; paired Wilcoxon on penalised |EF error|; Holm over all 152 tests.

## 2. Results (n = 69; LV EF |error| vs expert, failure-penalised mean [95 % CI] / median, pp)

| condition | Task114 | CineMA-mnms | CineMA-acdc |
|---|---|---|---|
| GT full FOV | 4.6 [3.6, 5.7] / 3.2 | 4.3 [3.4, 5.3] / 3.1 | 3.9 [3.2, 4.7] / 3.4 |
| GT × ROI (eval crop) | 4.6 [3.7, 5.6] / 3.7 | 4.9 [3.9, 6.1] / 3.8 | 4.5 [3.6, 5.4] / 3.3 |
| blur xy σ1.4 mm | 4.7 / 4.1 | 4.8 / 3.0 | 4.2 / 2.8 |
| blur xy σ2.8 mm | 6.5 / 4.8 | 6.3 / 4.6 | 3.7 / 2.6 |
| blur xy σ4.2 mm | **25.9 / 8.5 (6 fail)** | 8.3 / 6.4 | 7.5 / 6.8 |
| blur z σ0.5 / 1 slice | 4.6 / 4.4 | 5.2 / 6.6 | 4.3 / 4.7 |
| GT cine 12-phase (eval protocol) | 5.2 [4.2, 6.2] / 4.0 | 4.8 / 3.3 | 4.6 / 3.2 |
| VGGT recon | 8.8 [7.3, 10.7] / 7.6 | 10.7 / 10.2 | 7.9 / 7.3 |
| Fetal CMR 4D recon | 8.8 [6.3, 11.7] / 5.2 (2 fail) | 8.0 / 5.9 | 6.5 / 5.3 |
| SVRTK recon | 32.5 / 32.9 (1 fail) | 37.1 / 40.0 | 36.5 / 38.8 |

RV, Dice, HD95, volume biases, per-source splits: `results/summary*.csv` and the HTML.

**Holm-surviving segmenter differences** (26/152 tests survive in total):
- **Strong in-plane blur:** CineMA better than Task114 on RV (CineMA-acdc at σ 2.8 mm; both checkpoints at σ 4.2 mm).
- **CineMA-acdc vs CineMA-mnms:** acdc better at blur σ 2.8 mm (LV) and on VGGT recons (LV −2.8 pp).
- **SVRTK recons:** Task114 better than both CineMA checkpoints (LV, +4.0 to +4.5 pp).
- **Not significant:** any segmenter difference on GT full FOV, GT × ROI, GT cine, mild blur, VGGT recons (vs Task114) or Fetal recons. n = 69 detects ≳2 pp differences (power analysis by the stats reviewer). These are "no difference > ~2 pp" results, not equivalence.

**Per-source** (gtroi LV MAE, ACDC / M&Ms): Task114 4.8 / 4.5, CineMA-acdc 3.2 / 5.0, CineMA-mnms 3.7 / 5.4.
Each model does best on its home labelling protocol, so "expert error" partly measures protocol agreement.

## 3. Crop and volume bias
EF is unaffected by the crop: Task114 Δ +0.01 pp LV, −0.02 RV. CineMA-mnms gains 0.6 pp LV without the crop (p = .04 unadjusted; it does not survive Holm). Volumes are affected (Task114, GT full FOV → GT × ROI):
- LV EDV bias −4.5 % → −9.6 %;
- LV ESV bias +2.6 % → −6.9 %.

The crop shrinks both volumes, the opposite direction to docs/104's recon-ESV inflation. Absolute EDV/ESV/SV from the eval are therefore biased low by ~5–10 % for **all** methods. Compare them only within one crop protocol.

## 4. Recons: method ranking and pseudo-truth

| | LV gap (VGGT−Fetal), expert ref | LV gap, pseudo-truth ref | RV gap, expert | RV gap, pseudo |
|---|---|---|---|---|
| Task114 | **+0.0** [−3.2, 2.9] | +0.9 [−2.5, 3.9] | −1.7 [−5.4, 1.8] | +1.5 [−1.9, 4.8] |
| CineMA-mnms | +2.7 [1.1, 4.3] | +3.3 [1.6, 5.0] | +4.7 [1.8, 7.7] | +7.6 [4.5, 10.6] |
| CineMA-acdc | +1.3 [0.1, 2.6] | +2.4 [1.2, 3.5] | +5.3 [2.8, 8.0] | +7.5 [4.8, 10.3] |

(positive = Fetal better; failure-penalised |err|; gated cohort)

- SVRTK is last under every segmenter and reference (by ~24–30 pp LV).
- The **VGGT-vs-Fetal LV comparison depends on the segmenter**: a tie under Task114, Fetal ahead by 1.3–2.7 pp under CineMA.
  - Task114's apparent Fetal advantage before the fix came from dropping 2 Fetal subjects whose LV curve hits 0 (ACDC_patient110, ACDC_patient125).
  - The RV sign flips between Task114 and CineMA.
- **Pseudo-truth is not a neutral proxy for expert error.**
  - It removes the segmenter's own GT error (~5 pp) asymmetrically.
  - Under every segmenter it inflates Fetal's lead over VGGT by ~0.6–1.1 pp (LV) and 2–3 pp (RV).
  - Per-subject |error| ranks correlate only ρ ≈ 0.1–0.5 between the two references (stats reviewer).
- Inter-segmenter disagreement on the same recon volume: mean |ΔLV EF| 4.5–5.2 pp (VGGT), 5–7 (Fetal), 3.5–5 (GT cine). It is driven by basal-slice inclusion, not edge blur (devil's-advocate overlay of MNMs_L8N7Z0: Task114 drops the basal LV slice on the VGGT recon, CineMA keeps it).

## 5. af12 (paper cohort): segmenter sensitivity of the published comparison
CineMA-mnms and CineMA-acdc were run on the **paper's af12 test cohort**:
- 180 subjects × {GT cine, VGGT diff1000, Fetal CMR 4D} × 12 phases × ROI = 6,480 masks each;
- `build_af12_inputs.py`, `run_cinema.py --set af12`, `score_af12.py`.

Task114 = the stored paper values. **Provenance check:** Task114 VGGT 7.49 / Fetal 7.79 pp reproduces the paper's numbers (docs/133, docs/119). Pseudo-truth only; there are no expert labels for CMRx.

| segmenter | LV EF MAE, VGGT / Fetal | LV gap (VGGT − Fetal) [95 % CI], p | RV EF MAE, VGGT / Fetal | RV gap [CI], p |
|---|---|---|---|---|
| Task114 (paper) | 7.49 / 8.48 (7.79 failures dropped; 2 fail) | −1.0 [−2.5, +0.5], p = .30 | 11.4 / 13.4 (3 fail) | −2.1 [−4.4, 0.0], p = .53 |
| CineMA-mnms | 8.07 / 7.97 | +0.1 [−1.1, +1.4], p = .74 | 15.6 / 10.6 | **+5.0 [2.9, 7.1], p < .001** |
| CineMA-acdc | 7.67 / 9.07 | −1.4 [−2.5, −0.3], p = .014 | 16.7 / 10.6 | **+6.2 [4.2, 8.2], p < .001** |

(failure-penalised; negative = VGGT better)

- **LV:** the paper's conclusion (VGGT not worse than Fetal on af12) **holds under all three segmenters**: a tie under two, VGGT ahead under one. The LV EF bias of VGGT is −6.2 to −6.5 pp under every segmenter, so the under-contraction is real and not a segmenter artefact.
- **RV: the conclusion is segmenter-dependent.** Under Task114 VGGT is slightly better. Under both CineMA models Fetal is better by 5–6 pp, because CineMA reads a much larger VGGT RV under-contraction (RV EF bias −14 to −15 pp vs −5 under Task114).
  **Any RV-EF claim in the paper should carry a second-segmenter check, or be dropped.**
- **Generalisation beyond the expert-labelled sources:** pairwise segmenter disagreement on the af12 *GT* cine LV EF is 4.4–5.4 pp on CMRx2023/24/25, versus 3.1–5.7 on ACDC/M&Ms (CineMA-acdc vs -mnms: up to 7.3 on CMRx2025).
  The segmenter-noise scale on CMRx matches the labelled cohorts, with no sign of a CMRx-specific breakdown. This is not proof of accuracy there.

## 6. Verification log (5 independent agents, given code + raw outputs, not conclusions)

| reviewer | found | action |
|---|---|---|
| label alignment | **No defect in labels.** Frames, label maps and native volumes match an independent recompute (70/70, ≤ 6e-14 mL). Gap: the contrast-based fault check could not detect an ED/ES frame swap, and caught a 4-px shift only 34 % of the time on an absolute threshold (100 % paired). | Added `check_frames.py`: the same-frame expert label beats the other frame's in 70/70 (CineMA) and 69/70 (Task114; the 1 is a seg miss). The ED > ES volume check passes 70/70. Ran `--inject-fault` (output `aligned_FAULT/`). |
| metric code | **Bug:** EF = 100 % when ESV = 0 in GT conditions (recon path was correct). Minor n/subject-set inconsistencies in the volume biases, pseudo-truth and agreement tables. | Fixed `ef()`, restricted volume biases to present structures, same subject set for both references, per-pair n. Synthetic test passes. |
| CineMA preprocessing | **Slice order:** our apex-at-z0 is the reverse of CineMA's raw input. The acdc checkpoint loses ~0.10 mean Dice (0.80 vs 0.89; RV up to −0.3); mnms is insensitive. ROI-centred crop costs nothing (0.865 vs 0.864). | Added `--zflip` (auto: on for acdc). The acdc run had not started, so no rerun was needed. mnms stays without the flip (measured insensitive). |
| statistics | All numbers recompute exactly. Failures (undefined EF) were silently dropped and favoured the segmenter that fails more. Tail-driven means under strong blur. No multiplicity correction; acdc-vs-mnms never tested. | Failure-penalised MAE + failure counts, medians, Holm over all 152 tests, all segmenter pairs, method gaps under both references. This changed the Task114 VGGT-vs-Fetal verdict from "Fetal better (p = .017)" to a tie. |
| devil's advocate | (1) "Expert error" partly measures labelling-protocol agreement (each model wins at home). (2) **MNMs_C2J0K3 is from M&Ms Training** → training overlap. (3) RV ranking flips by segmenter; pseudo-truth inflates the gap. (4) Task114 near-empty recon failures. (5) **The Gaussian blur model is far blurrier than any real recon** (gradient-energy ratios above). (6) Paper cohort is af12, not gated. (7) n = 69 power. | Excluded C2J0K3; per-source table; blur collapse demoted to "outside our regime"; ran the af12 extension (§5). |

## 7. Setup facts / reproduction
- Env (CineMA, disposable, node-local):
  ```
  git clone https://github.com/mathpluscode/CineMA /tmp/$USER/src/CineMA        # c10daa1, 2026-06-17
  micromamba create -y -p /tmp/$USER/envs/cinema python=3.11 pip -c conda-forge
  /tmp/$USER/envs/cinema/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  /tmp/$USER/envs/cinema/bin/pip install -r envs/requirements.txt          # re-resolved torch to the PyPI build
  /tmp/$USER/envs/cinema/bin/pip install --no-deps -e .
  export HF_HOME=/tmp/$USER/hf
  ```
  Task114 runs in the existing `nnunet` env.
  **Persisted on GPFS** (the env itself is node-local and disposable): `scratch/eval/_segmenter_audit/cinema_env/`
  - `pip_freeze.txt` (resolved: torch 2.15.0, monai 1.4.0, numpy 1.26.4, simpleitk 2.5.0)
  - `cinema_env.log` (the install log)
  - `SOURCE.txt` (repo commit + HF snapshot id)
  - `weights/{acdc_sax,mnms_sax}/` (seed-0 safetensors + config, sha256-checked against the HF cache)
- Pipeline:
  1. `align_labels.py`
  2. `check_alignment.py`, `check_frames.py`
  3. `build_inputs.py` (4,340 inputs)
  4. `run_task114.sh 3d_fullres <part> 3`, then `run_cinema.py --ckpt {mnms,acdc} [--center expert_lv] [--set af12]`
  5. `score.py [--analysis-only]`, `score_af12.py`
  6. `make_figs.py`, `make_report.py`
- Output counts:
  - main conditions: 4,340 masks each for Task114, CineMA-mnms and CineMA-acdc;
  - LV-centred controls: 280 each;
  - af12 extension: 6,480 each for CineMA-mnms and CineMA-acdc. The first attempt stopped at 5,004 on a > 16-slice CMRx stack; a z-window was added and the run resumed. Previously written masks are unchanged, since that code path is identical for ≤ 16 slices;
  - logs: no error/OOM lines.
- Node: gl1714 (L40S, 4 CPUs). Runtime ≈ 6 h, CPU-bound.

## 8. Latent-fusion vote arm R (all frames, N = 60): segmenter sensitivity (2026-12-11)

**Why.** Future work uses the latent-fusion vote model (docs/135–139), not the 1-frame paper model audited above.

**What.**
- Arm R = the docs/138 vote arm (224 px, seed 0). Its stored full-test eval lives at `../vggt-latent-fusion/temp/owned1/vote_full/R/tasks/*/ef_nifti.tar` (owned1; read, never modified).
- Volumes scored: the GT cine and R at N = 60, all 60 phases.
  - Subjects: 180 test subjects × {af60, hrv60} = 43,200 volumes.
  - MNMs_C2J0K3 is excluded (training overlap, §1), so n = 179 per rhythm.
- Segmenters:
  - Task114 = the eval's stored masks;
  - CineMA-acdc and CineMA-mnms, run as in §1 (ROI-centred crop; base-first for acdc).
- Reference: no expert labels exist for these rhythm-warped phases, so the reference is pseudo-truth — EF(R) vs EF(GT cine) under the **same** segmenter. The vote docs report exactly this with Task114.
- EF is computed from the 60-phase curve, failure-penalised as in §2.
- **Check:** recomputing Task114 LV EF from the stored masks reproduces the eval's `rows.json` for 720/720 subject × volume pairs (max |d| 3e-14).

**Results** (|ΔEF| failure-penalised mean [95 % CI] / median; bias = R − GT; pp)

| rhythm | segmenter | LV \|ΔEF\| | LV median | LV bias | LV slope | RV \|ΔEF\| | RV median | RV bias |
|---|---|---|---|---|---|---|---|---|
| af60 | Task114 | **3.0** [2.7, 3.5] | 2.1 | −1.5 | 0.96 | **4.5** [3.9, 5.1] | 3.3 | −3.7 |
| af60 | CineMA-acdc | 3.6 [3.1, 4.2] | 2.5 | −2.6 | 0.91 | 6.4 [5.5, 7.5] | 4.3 | −5.8 |
| af60 | CineMA-mnms | 3.3 [2.8, 3.8] | 2.5 | −1.2 | 0.91 | 6.1 [5.2, 7.1] | 4.4 | −3.7 |
| hrv60 | Task114 | **3.2** [2.8, 3.6] | 2.5 | −1.9 | 0.96 | **5.3** [4.7, 6.0] | 4.3 | −4.7 |
| hrv60 | CineMA-acdc | 4.1 [3.6, 4.7] | 3.0 | −3.2 | 0.91 | 7.6 [6.6, 8.6] | 6.0 | −7.2 |
| hrv60 | CineMA-mnms | 3.7 [3.2, 4.3] | 2.8 | −1.6 | 0.90 | 6.8 [5.8, 7.7] | 4.7 | −4.5 |

- **No failures:** 0 undefined EFs for any segmenter, rhythm or structure. On the GT cine and on R, no segmenter ever loses the LV or RV at any phase. Unlike the 1-frame model's recons (§4: Task114 near-empty failures on Fetal/SVRTK), R's all-frame recons give a segmenter nothing to break on.
- **Paired, Holm over 12 tests:**
  - Task114 gives R a lower error than CineMA-acdc on RV (af60 −1.9 [−2.8, −1.1], hrv60 −2.2 [−3.2, −1.3]) and on hrv60 LV (−0.9 [−1.5, −0.3]).
  - Task114 is also lower than CineMA-mnms on af60 RV (−1.6 [−2.6, −0.7]).
  - All other pairs are n.s. (p_holm ≥ .058).
- **R looks like GT cine to the segmenters:**
  - mean |ΔEF| between segmenters, LV: 3.9–5.4 pp on the GT cine vs 3.9–5.1 on R;
  - RV: 6.2–8.0 vs 7.3–9.5 (slightly up);
  - per-volume Dice between segmenters drops by ≤ 0.016 from GT to R (`vote_R_dice.csv`).
- **Interpretation.**
  - R's EF claim (LV ≈ 3 pp, RV ≈ 5 pp vs GT) **holds under a segmenter swap**: worst case +0.9 pp LV and +2.2 pp RV (CineMA-acdc, hrv60).
  - Task114 is the most favourable segmenter for R. A lower pseudo-truth error can mean Task114 is more *self-consistent* on GT and recon, not more accurate. Without expert labels on these phases this cannot be separated. Report a second segmenter as a robustness row, as §5 already recommends for RV.
  - R under-contracts under every segmenter (negative bias everywhere), so that is a recon property.
- **Not comparable** to the af12 numbers of §5 (different rhythm protocol, 60 vs 12 phases).
- **Not done:** an expert-label check of R. That would need R inferred on the gated 69-subject cohort.

**Reproduce:**
1. `bash tools/segmenter_audit/extract_vote.sh R` (to /tmp; extracts gt/m1/m60 — m1 unused)
2. `build_vote_manifest.py R` (43,200 rows)
3. `run_cinema.py --ckpt {acdc,mnms} --set voteR --shard {0,1}/2` (4 processes, OMP_NUM_THREADS=1)
4. `score_vote.py --volumes`, then `score_vote.py`, then `score_vote.py --figs`

**Outputs:**
- `seg_cinema_{acdc,mnms}_s0_voteR/<task>/` (43,200 masks each, counted; 0 error/OOM lines in the 4 logs)
- `results/vote_R_{volumes,per_subject,summary,paired,agreement,dice}.csv`
- `figs/vote_R_{scatter,example_MNMs_E4I9O7}.png`

**Runtime:**
- CineMA: 2 h 05 m on gl1714, 4 processes, ≈ 0.33 s/volume/process. The earlier 7 h estimate assumed one serial process.
- Scoring: 5 min.

## 9. EDV / ESV and VTC by segmenter (2026-12-11)

Code: `tools/segmenter_audit/score_volumes_vtc.py`. Outputs: `results/volumes_vs_expert.csv`, `results/vtc_and_volumes_vs_gtcine.csv`. n = 69 gated subjects; 179 for R.

**Volumes vs expert** (eval-protocol GT cine, mean signed / absolute % error):

| | LV EDV | LV ESV | RV EDV | RV ESV |
|---|---|---|---|---|
| Task114 | −8.9 / 9.4 | −8.0 / 17.0 | −4.0 / 8.1 | −10.7 / 14.8 |
| CineMA-acdc | **+1.5 / 5.4** | **−1.2 / 11.7** | +0.6 / 7.2 | −4.4 / 13.8 |
| CineMA-mnms | −3.2 / 5.5 | +3.0 / 14.8 | −2.4 / 8.1 | −4.7 / 15.5 |

- Task114 under-segments systematically (about −9 % LV EDV). CineMA-acdc is the closest to expert volumes.
- **The gap is the crop, not the segmenter.**
  - On full-FOV GT, Task114 is as accurate as CineMA-acdc: absolute error LV EDV 5.8 vs 5.2, LV ESV 12.9 vs 11.2, RV EDV 7.6 vs 8.1, RV ESV 12.6 vs 13.2.
  - Only the eval's ROI masking shifts Task114 low, on both sources (M&Ms LV EDV −5.4 → −10.5 %, ACDC −2.6 → −7.5 %). CineMA-acdc stays within ±1 %.
  - Under the eval protocol, Task114 − acdc absolute error is +4.0 pp for LV EDV (p = 4e-5) and +5.3 pp for LV ESV (p = 2e-4), Wilcoxon, n = 69; for RV it is n.s. (+0.9 / +1.0).
  - Why Task114 is crop-sensitive is not measured. Hypothesis: the zeroed background changes nnU-Net's per-volume z-score normalisation; CineMA re-crops and clips percentiles itself.
- On the VGGT recon, LV EDV absolute error is 13.7 % (Task114), 9.7 (acdc) and 9.1 (mnms).

**VTC NMAE** (recon vs GT cine, same segmenter, %):
- Gated cohort, LV, VGGT / Fetal: Task114 7.2 / 11.3; acdc 6.9 / 9.2; mnms 7.9 / 10.0.
- Gated cohort, RV, VGGT / Fetal: 11.7 / 16.6; 11.3 / 12.3; 11.0 / 13.0.
- **VGGT beats Fetal on VTC under every segmenter, for LV and RV.**
- R (N = 60), af60/hrv60:
  - LV 5.1–5.5 under all three segmenters, i.e. segmenter-independent;
  - RV 6.0–7.3.
  - **R's RV ESV is read much larger under CineMA:** bias +15–16 % (acdc) and +29–32 % (mnms), vs +6 % (Task114). This is where CineMA's larger R RV-EF error comes from.

**Why CineMA-acdc over CineMA-mnms:**
- Expert-referenced LV EF error on recons: VGGT 7.9 vs 10.7 (Holm-significant), Fetal 6.5 vs 8.0.
- Smallest volume bias, and the smaller RV-ESV inflation on R.
- This is **not** a home-dataset effect: on the 48 M&Ms subjects (CineMA-mnms's own training source), acdc still beats mnms on VGGT LV (8.1 vs 10.7) and Fetal LV (6.1 vs 7.7).
- CineMA-mnms is only (insignificantly) better on R's pseudo-truth LV EF (3.3 vs 3.6).

## 10. Decision (user, 2026-12-11): CineMA-acdc is the segmenter from now on

**Evidence:**

| | Task114 | CineMA-acdc |
|---|---|---|
| EF vs expert | tie (§2) | tie |
| VTC | tie (§9) | tie |
| RV volumes | tie | tie |
| LV EDV/ESV under the eval's ROI crop | worse: abs error 9.4 / 17.0 %, 90 % of subjects ~14 mL low | **better: 5.4 / 11.7 %**, bias ≤ ±2 % (§9) |
| crop sensitivity | biased by the crop | invariant |
| speed | 5-fold + TTA | ≈ 15× faster |
| R pseudo-truth error | **lower** (by 0.3–0.9 pp LV, 1.4–2.2 pp RV) — unverifiable as accuracy (§8) | |

**Rules going forward:**
1. **Never mix** Task114 and CineMA numbers in one comparison. Every arm in a table is scored by the same segmenter, so the existing Task114 numbers (paper af12, docs/138–143 vote tables) are re-scored before any CineMA-based comparison against them.
2. ~~RV method comparisons also report Task114 as a robustness row.~~ **Dropped (user, 2026-12-15):** the paper / 1-frame setup is no longer used, and §12 shows CineMA-acdc is at least as accurate on N = 60 recons. Report CineMA-acdc only. (The 1-frame VGGT-vs-Fetal RV flip, §4/§5/§11a, is historical.)
3. **Run CineMA as audited:**
   - `tools/segmenter_audit/run_cinema.py --ckpt acdc` (base-first slice order is automatic);
   - 192² crop centred on the heart ROI;
   - EF failure = structure vanishes at any phase, penalised, never dropped.
   - The env is disposable in `/tmp` (§7). A standing eval integration into `evaluation/` is the user's call.
4. No fine-tuning (§2: the error is already below the recon errors; no recon-domain labels).

## 11. Re-score of every comparison arm with CineMA-acdc (2026-12-14)

**Scope.** Every arm is now scored by CineMA-acdc, the default segmenter (§10).
- **af12:** 12 arms (VGGT ablations plus every baseline), 180 test subjects.
- **Latent-fusion vote:** 10 arms (R plus 9 variants), N = 60, 179 subjects × af60/hrv60 = 358 subject-rhythms (C2J0K3 excluded).

**Metric.** Pseudo-truth failure-penalised |ΔEF| (pp) vs GT cine, with the same segmenter on both sides. Task114 numbers are read from the stored masks and jsons and never rewritten.

**Checks:**
- **Seg counts:** af12 25,920; each vote arm 21,600 (R: 43,200 incl. m1).
- **Logs:** 0 Traceback/Error/OOM in all run logs.
- **Same GT across arms:** every arm's GT input is md5-identical to R's.
- **Stored values reproduced:** Task114 LV EF recomputed from the stored masks equals `rows.json` for all 10 arms (358 each).
- **Matches earlier sections:**
  - Task114 af12 VGGT LV = 7.49, the paper value.
  - R's CineMA/Task114 means (3.86 / 3.13) = the §8 af60/hrv60 average.

### 11a. af12 (paper cohort), 180 subjects

| arm | LV T114 | LV CineMA | RV T114 | RV CineMA |
|---|---|---|---|---|
| **VGGT diff1000** (ref) | **7.49** | **7.67** | 11.36 | 16.72 |
| Fetal CMR 4D | 8.47 | 9.07 | 13.42 | **10.55** |
| VGGT base | 8.89 | 9.47 | 12.81 | 19.25 |
| CiNeVol masked / motion | 10.29 / 10.50 | 11.58 / 11.47 | 11.22 / 11.20 | 13.59 / 14.30 |
| SVRTK / NiftyMIC / NeSVoR / Dangi | 35.7 / 39.1 / 41.2 / 40.9 | 39.0 / 41.8 / 43.4 / 42.0 | 26–31 | 31–35 |
| VGGT nogather / hw0 | 37.6 / 42.9 | 37.2 / 42.2 | 29.1 / 32.3 | 33.4 / 36.0 |

**LV:**
- **Ranking:** stable (Spearman 0.97 between segmenters). VGGT diff1000 is #1 under both.
- **VGGT vs Fetal:** Fetal is behind by +1.0 (Task114) and +1.4 (CineMA). Neither survives Holm (p = 1.0 / .092).
- **VGGT vs every other arm:** all other arms are significantly worse under both segmenters.

**RV:**
- **Ranking:** Spearman 0.85.
- **Fetal flips to #1 under CineMA:** Fetal − VGGT = **−6.2 pp, p_Holm < .001** under CineMA, versus +2.1 (n.s.) under Task114. This is the §5 flip, reproduced.
- **CiNeVol masked:** also beats VGGT under CineMA (−3.1, p_Holm .026).
- **VGGT's own RV error:** rises 11.4 → 16.7 under CineMA. Hypothesis, not tested: CineMA penalises the 1-frame recon's holes more.

**Failures:** at most 3 per arm. 2 of them are CineMA failures (VGGT RV and Dangi RV, 1 each); the rest are Task114.

**→ The paper's LV claim survives the re-score. Its RV claim does not; drop it or report both segmenters.**

### 11b. Latent-fusion vote arms (N = 60)

| arm | LV T114 | LV CineMA | RV T114 | RV CineMA |
|---|---|---|---|---|
| R (ref) | 3.13 | 3.86 | 4.89 | 6.97 |
| R336 | **2.18** | 3.38 | 3.76 | 7.65 |
| R336_seed1 | 2.20 | 3.27 | 3.87 | 7.40 |
| C2 | 2.38 | 3.70 | 3.88 | 6.85 |
| R518 | 2.41 | 3.25 | **3.53** | 6.88 |
| R224i518 | 2.50 | **3.15** | 4.15 | 6.80 |
| R224s518 | 2.73 | 3.32 | 4.30 | 7.60 |
| L | 2.97 | 3.38 | 3.99 | **6.11** |
| R_seed1 | 2.98 | 3.50 | 4.71 | 7.21 |
| Rref | 2.99 | 3.69 | 4.62 | 6.97 |

**The ranking of the variants does not transfer between segmenters:** Spearman 0.52 (LV), **0.01 (RV)**.
- The spread is small, 1 pp LV and 1.5 pp RV. That is about the size of the gap between segmenters (§8), so fine distinctions between arms are segmenter noise.
- Examples:
  - **LV:** R336 is #1 under Task114 and #5 under CineMA.
  - **RV:** R518 is #1 under Task114; L is #1 under CineMA.

**Paired vs R** (Δ = arm − R in pp; ✓ = p_Holm < .05 under that segmenter):

| arm | LV Δ T114 | LV Δ CineMA | RV Δ T114 | RV Δ CineMA |
|---|---|---|---|---|
| R224i518 | −0.62 ✓ | −0.71 ✓ | −0.74 ✓ | −0.18 |
| R336_seed1 | −0.92 ✓ | −0.59 ✓ | −1.02 ✓ | +0.43 |
| R518 | −0.72 ✓ | −0.61 ✓ | −1.36 ✓ | −0.10 ✓ |
| R224s518 | −0.39 ✓ | −0.54 ✓ | −0.60 ✓ | +0.63 |
| R336 | −0.95 ✓ | −0.49 ✓ | −1.13 ✓ | +0.68 |
| L | −0.16 | −0.48 ✓ | −0.90 ✓ | −0.86 ✓ |
| R_seed1 | −0.15 | −0.36 ✓ | −0.18 | +0.24 |
| C2 | −0.74 ✓ | −0.17 | −1.02 ✓ | −0.13 ✓ |
| Rref | −0.13 | −0.17 | −0.28 | −0.01 |

**What survives both segmenters:**
- **LV:** R224i518, R336_seed1, R518, R224s518 and R336 all beat R, by 0.4–0.95 pp.
- **RV:** only L beats R by a meaningful margin (−0.9 under both). R518 and C2 pass under both, but their CineMA gains are ≤ 0.13 pp.
- **Under Task114 only:** the RV wins of R336, R336_seed1, R224i518 and R224s518 hold under Task114 alone. Under CineMA they are n.s., and 3 of the 4 point the other way.
- **Rref:** n.s. everywhere.
- **Failures:** CineMA RV has 2 per arm in 5 arms (C2, R224s518, R336, R336_seed1, R518). Task114 has none.

**→ Any docs/138–143 claim that an arm "improves RV EF" over R rests on Task114 alone. "Bigger/resolution arms improve LV EF over R" is robust.**

**Reproduce:**
- Run: `sbatch --account=jjparkcv_owned1 --partition=spgpu2 tools/segmenter_audit/rescore_acdc.sh` (job 996936, L40S, ~3 h). It rebuilds the env, extracts gt+m60, runs CineMA on the missing sets, then scores.
- **Env gotchas, fixed in the script:** `pip_freeze.txt` must be filtered of:
  - the conda-local `packaging @ file://` line;
  - 13 `-cu12==` orphans from the first torch-2.6 install. They overwrite torch 2.15's cu13 NCCL (`undefined symbol: ncclCommResume`).
- **Outputs** in `results/`: `af12all_{per_subject,summary,vs_vggt,rank}.csv` and `vote_arms_{volumes,per_subject,summary,vs_R,rank}.csv`. The pre-existing `af12_*.csv` and `vote_R_*.csv` files are untouched.

## 12. R (N = 60) recon volumes vs EXPERT labels (2026-12-15)

**Question.** §9C scored R's recon volumes only against GT cine under the same segmenter. CineMA-acdc showed larger errors there (e.g. RV ESV abs 16.9 % vs 6.5 % for Task114). This section asks which segmenter measures R's recon volumes closer to the truth.

**Setup:**
- Subjects: the 69 gated subjects with expert labels (21 ACDC + 48 M&Ms; all are in R's af60/hrv60 cohorts).
- Recon EDV/ESV = max/min of R's phase curve, compared with the expert ED/ES volumes.
- **Sanity check:** the GT-cine rows of the vote bundles reproduce §9 exactly (Task114 LV EDV −8.9 / 9.4 %, acdc +1.5 / 5.4 %). Same input space.

**R recon vs expert, af60** (hrv60 is within ±1.8 pp; signed bias / abs %, EF in pp):

| | Task114 | CineMA-acdc | paired T114 − acdc (abs) |
|---|---|---|---|
| LV EDV | −9.8 / 10.7 | −1.4 / **6.6** | +4.1, p < .001 |
| LV ESV | −4.3 / 15.4 | +2.9 / **12.4** | +3.0, p = .039 |
| RV EDV | −9.1 / 10.5 | −3.8 / **7.6** | +2.9, p = .042 |
| RV ESV | −5.6 / 13.6 | +2.3 / 13.4 | n.s. |
| LV EF | −0.7 / 5.2 | −0.9 / 5.1 | n.s. |
| RV EF | −1.4 / 5.6 | −2.6 / 5.8 | n.s. |

hrv60: same signs and same significance (LV EDV p < .001, LV ESV .041, RV EDV .006, RV ESV and EF n.s.).

**Findings:**
- **Against expert labels, CineMA-acdc measures R's recon volumes better than or equal to Task114:**
  - LV EDV: −4 pp abs error;
  - LV ESV and RV EDV: −3 pp each;
  - RV ESV and EF: tie.
- **Why §9C's RV ESV error is 16.9 % (af60): a few subjects where CineMA nearly loses the RV on the GT cine.**
  - **The cause (measured; corrects an earlier wrong explanation):** CineMA under-segments the RV at one phase of the GT cine. That makes the GT ESV denominator tiny and the per-subject % explode.
  - **The worst subject:** CMRx25 UIH P017 has GT RV ESV 13.5 mL on an EDV of 250 mL; R's is 181.5 mL. That gives **+1242 %**, worth +6.9 pp of the mean on its own.
  - **How often:** CineMA gives an implausible GT RV EF > 80 % on 5 of 179 GT cines (Task114 on 1).
  - **Mean vs median:** median 5.2 % (CineMA) vs 4.4 % (Task114). Mean R − GT RV ESV is +6.3 mL vs +4.1 mL.
  - **Without the 2 extreme subjects:** abs 9.2 % vs 6.0 %.
  - **Against expert labels, R's RV ESV is a tie** (above). The near-vanishing RV is a real CineMA failure mode on GT cine; it inflates the GT RV EF reference for those subjects.
- **The larger pseudo-truth EF errors under CineMA (§8, §11) do not show up against expert labels:** there, R's EF error is a tie between segmenters. That the same GT-cine outliers drive them is plausible but not checked per subject.
- **→ The switch to CineMA-acdc is supported on recons too (N = 60). Pseudo-truth error is not a fair way to compare segmenters.**

**Reproduce:** `python tools/segmenter_audit/score_R_vs_expert.py` (svr env, CPU, seconds) → `results/R_vs_expert_{per_subject,summary,paired}.csv`.

## 13. GT-reference QC: exclude subjects whose GT-cine segmentation is broken (2026-12-15)

**Why.** Pseudo-truth scoring (recon vs GT cine, same segmenter) assumes the segmenter is correct on the GT cine. Where it is not, the subject has no valid reference, and every arm's error on that subject is wrong in the same way. §12 found this behind the RV ESV 16.9 % mean (one subject alone was +1242 %).

**Rule (user, 2026-12-15):**
- Exclude subjects whose **GT-cine** segmentation is visually grossly wrong.
- The decision uses only the GT cine and its masks. Recon outputs are never looked at.
- One list, applied identically to every arm and method.
- Report the n excluded next to every table.

**How the list was made:**
- `tools/segmenter_audit/render_gt_qc.py` renders the CineMA-acdc GT-cine masks of all 180 test subjects (af60 bundles; GT is md5-identical across arms and rhythms). Each subject gets 3 rows (ED, LV-ES, RV-ES) × all z-planes. Output: `figs/gt_qc/sheet_00..59.png` + `index.csv`. Light; it runs on a login node.
- **Review:** sheets 00–04 by me. Sheets 05–59 by 3 independent agents with the same rubric (gross = corrupts the volume curve; ignore top-plane basal ambiguity and small apex misses). Every agent-flagged "gross" subject was re-checked by eye, except 2 marked agent-only below.

**Excluded (9 / 179 = 5 %, all CMRxRecon; LV and RV both):** `results/gt_qc_exclude_cinema_acdc.csv`

| failure | subjects |
|---|---|
| RV cavity missed at ES (tiny cyan fragments on a clearly visible bright RV) | CMRx25 Vida P001, CMRx24 Train P038, CMRx25 Aera P041 |
| RV cavity labelled myocardium/LV at ED and at the RV-min phase. This also corrupts the LV curve (the RV-min phase lands near ED) | CMRx24 Train P073, Test P016, Train P051, Test P034, Test P013 |
| LV/RV labels swap between phases; atypical, not clearly SAX-looking image | CMRx25 UIH P017 |

All 9 were re-checked by eye on per-subject figures: `figs/gt_qc/subj_<id>.png` (`render_gt_qc.py <ids…>`).

**Not excluded** (moderate or ambiguous, kept as a watch list):
- CMRx25 Sola P003 and MNMs_B3F0V9: partial RV mislabel at one ES phase.
- CMRx25 Aera P034/P036: small LV/myo islands in the RV.
- CMRx25 Vida P005 R2test/P012 R1val, CMRx24 Val P053, CMRx23 Val P014: possible RV under-segmentation at one phase.
- CMRx23 Test P028: noisy basal planes.
- CMRx23 Val P005: truncated stack, no apex.
- CMRx25 Vida P012 (R2test): LV EF 11; dilated or a bad acquisition, unclear.
- MNMs_E4I9O7: LV EF 80 at ES, but the expert LV EF is 75, so it is real.

### 13b. Second QC pass (QC2, 2026-12-15): full coverage, both segmenters — SUPERSEDES the 9-subject list above

The first pass reviewed packed 3-subject sheets and missed cases (user spotted odd myocardium). QC2:
- **Figures:** `tools/segmenter_audit/render_gt_qc_subj.py` → `figs/gt_qc_{cinema,task114}/<id>.png`, one per subject, 3 rows (ED = LV max, LV-ES, RV-ES under that segmenter's own curve) × every content z-plane, ROI-cropped. Ran as CPU job 1068037 (`gt_qc_render.sh`, standard/jjparkcv98, 8 CPU); it also extracted the Task114 GT masks (10,800 = 180 × 60) to `seg_task114_voteR_gt/`. 180 + 180 figures.
- **Review:** 8 agents (4 per segmenter, 45 subjects each), every subject graded LV / MYO / RV / image as OK / minor / MAJOR / UNUSABLE. 360/360 graded; none UNUSABLE.
- **Arbitration:** every MAJOR was re-checked by me on the figure. For ACDC/M&Ms (expert labels) a MAJOR is excluded only if the segmenter-vs-expert error on GT cine for the flagged structure exceeds that segmenter's 69-subject p90 (CineMA p90: RV ESV 31.8 %, RV EF 13.0 pp, LV ESV 30.2 %, LV EF 10.4 pp; Task114: 29.1 %, 13.0, 25.5 %, 9.3). Source: `results/R_vs_expert_per_subject.csv`, input = GT cine, af60.

**CineMA-acdc: exclude 17 / 180** (`results/gt_qc_exclude_cinema_acdc.csv`) = the 9 above + 8 new:

| failure | new subjects |
|---|---|
| second LV+MYO structure inside the RV cavity (the dominant CineMA failure on CMRx25 Center004/007) | Aera P034, Aera P036, Sola P003 |
| LV placed beside the RV + extra myo rings at ED | Philips IngeniaCX P002 (R1test) |
| RV under-segmented at ED (RV EF 19 vs LV EF 62) | Vida P005 (R1val) |
| RV under-segmented at ES, confirmed by expert error > p90 | MNMs_B3F0V9, B9G4U2, O4O6U5 |

**Task114: exclude 11 / 180** (`results/gt_qc_exclude_task114.csv`): UIH790 P017 (swap), Vida P001 (RV-ES), CMRx23 Test P028 (ES LV ring + RV unlabelled), Train P018 (ES z7 unlabelled), Val P017 (ES z2 unlabelled), CMRx25 UIH780 P050 (RV-ES missing, RV EF 87), Prisma P002 (false RV crescent behind the LV in every row), ACDC_patient118, MNMs_B3E2W8, D1L6T4, E9V9Z2 (all expert error > p90).

**Answer to "exclude the same subjects for both?" — no.** Overlap is only 2 (UIH790 P017, Vida P001). Failures are segmenter-specific: CineMA fails by inventing LV/MYO inside a large RV; Task114 fails by dropping ES planes / RV. The QC list belongs to the segmenter. Since only CineMA-acdc is reported (§10), **use the 17-subject CineMA list**; the Task114 list is reference only.

**Kept, watch list (MAJOR flag not confirmed or < p90):**
- CineMA: umr670 P017 (small myo blobs in RV at ED), Vida P012 R2test (thin RV-ES crescent missed; SVs consistent), Prisma P002 (RV split at RV-ES; stack has no apex), CMRx23 Test P028 (small blobs, noisy base), Val P005 (truncated), Val P017 (LV leak at ED z9, probable), CMRx24 Val P053, ACDC_patient147, MNMs_E5S7W7/H8K2K7/A4K8R4 (expert error < p90 on the flagged structure).
- Task114: CMRx23 Train P012, Vida P012 R2test, Philips P008 (extra myo only, no volume effect), CMRx24 Val P038/Train P073, ACDC 133/135/148, MNMs_E5S7W7; plus a recurring basal-ES RV dropout on 13 CMRx23/ACDC subjects that may inflate RV EF.

**GT data defect (not a segmenter failure):** CMRx23 Val P017 z2 and CMRx25 UIH780 P050 z7 have periodic low-signal GT frames (mean intensity in `mask_heart_pad10` 0.63× and 0.34× the plane median). CineMA labels through them; Task114 drops them.

**Numeric screens cannot replace the visual check:**
- RV EF > 80 catches only 4 of the 9.
- "LV at RV-ES / LV max" and "max phase jump" overlap with normal subjects. The label-mixing cases have ordinary EFs (e.g. P051 RV EF 33, P034 59).

**Task114:**
- The QC is per segmenter. Task114 fails on different subjects (e.g. CMRx25 UIH P050, RV EF 87 under Task114, 66 under CineMA). It segments the 3 RV-miss subjects above correctly.
- Task114 is no longer used (§10), so no Task114 list was built. Build one only if old Task114 numbers are re-analysed.

(The Task114 paragraph above predates QC2; the Task114 list now exists — §13b.)

All 17 CineMA exclusions were checked by eye on `figs/gt_qc_cinema/` (the 3 M&Ms ones after the expert-error arbitration; B9G4U2 is visually borderline — one basal RV-ES plane — and rests on its +25.8 pp expert RV EF error).

### 13c. Re-score without the 17 (CineMA-acdc only; `tools/segmenter_audit/rescore_qc_excl.py` → `results/qc_excl_*.csv`)

n: vote arms 358 → 324 subject-rhythms; af12 180 → 163; expert subset 69 → 66.

| measure | full | QC-excluded |
|---|---|---|
| R recon vs GT cine, RV ESV mean abs % (af60 / hrv60) | 17.0 / 16.5 | **7.8 / 8.0** |
| same, RV EDV / LV EDV / LV ESV (af60) | 6.2 / 4.7 / 7.0 | 5.9 / 4.3 / 7.1 |
| vote R \|ΔEF\| MAE, LV / RV (pp) | 3.86 / 6.97 | 3.61 / 6.09 |
| af12 VGGT diff1000 \|ΔEF\| MAE, LV / RV | 7.67 / 16.72 | 7.32 / 15.74 |

What changes and what does not:
- **The RV pseudo-truth outlier is gone** (RV ESV 17 → 8 %, median unchanged at ~5–6 %): it was the GT-mask failures, as §12 argued.
- **LV**: every number drops ~0.3 pp; no conclusion changes. Vote arms beating R on LV are the same 7 (Holm p ≤ .003); af12 VGGT still #1, Fetal − VGGT +1.43 pp (Holm p .028 → .052).
- **RV, vote arms**: L (−0.91), **C2 (−0.67) and R518 (−0.68)** now beat R (Holm p ≤ .002). R224s518 / R336 / R336_seed1, which looked worse than R on RV (+0.4–0.7), drop to ~0 (n.s.): that "loss" was the broken subjects.
- **RV, af12**: Fetal still beats VGGT (−5.6 pp, p < .001); CiNeVol's RV edge loses significance (Holm p .010 → .052 masked, .028 → .126 motion).
- **vs expert (§12)**: unchanged within 0.8 pp (only 3 of the 69 are excluded).

**Where the 17 come from (9 % of 180):** ACDC 0/21, CMRx23 0/26, CMRx24 6/38 (16 %), CMRx25 8/46 (17 %), M&Ms 3/49 (6 %). In CMRx25 they cluster by scanner: Center004 Aera 3/6, Center005 Vida 2/3, Sola 1/1, Center006 UIH umr790 1/2, Philips IngeniaCX 1/6. Consistent with an out-of-distribution failure: CineMA-acdc was fine-tuned on ACDC and fails mostly on large-RV images from other scanners. Because the exclusions are concentrated in CMRx24/25, per-source results for those must state the reduced n.

**Sensitivity to the exclusion list** (still CineMA-scored; `rescore_qc_excl.py <list.csv> [...]` takes the union of the given lists; the default writes the `qc_excl_*.csv` files):

| R (N = 60) | full | CineMA 17 | Task114 11 | union 26 |
|---|---|---|---|---|
| RV ESV abs err vs GT cine (af60) | 17.0 % | 7.8 % | 9.2 % | 7.6 % |
| R \|ΔEF\| LV / RV (pp) | 3.86 / 6.97 | 3.61 / 6.09 | 3.75 / 6.58 | 3.62 / 6.00 |
| RV arms beating R (Holm p < .01) | L −0.86; C2 −0.13, R518 −0.10 (p .007, negligible effect) | L −0.91, C2 −0.67, R518 −0.68 | L −0.89, C2 −0.62, R518 −0.70 | L −0.97, C2 −0.60, R518 −0.78 |

The conclusions do not depend on which list is used. The Task114 list already removes most of the RV outlier, because it also contains CineMA's two worst subjects (UIH P017, Vida P001). **Use the CineMA 17:** the 9 subjects that are only on the Task114 list are segmented correctly by CineMA, so excluding them would only shrink n.

## 14. Val set: CineMA-acdc reference + visual QC (2026-12-15)

**Why.** Training validation (`training/monitor/ef_eval.py`, `ef_val_sweep`) picks each val subject's ED/ES phase and GT EF from `scratch/data/whs/cardiac_phase.csv`, which is **Task114-derived** (`source = task114_3d`; tools/nnunet_mnms_eval/compute_cardiac_phase.py on the sibling `heart_seg.nii.gz`). Val drives ckpt selection, so it needs the same segmenter and the same QC as test. Nothing in `scratch/data/` or `training/` was changed.

**What ran** (job 1074287, spgpu2): `build_valgt_manifest.py` → `run_cinema.py --ckpt acdc --set valgt` on the 90 val subjects × 12 on-disk phases (`sax/3d_recon/sax_frame_XX`, the exact inputs of the Task114 reference; crop centre = sibling `heart_roi`) → `valgt.py score` → `valgt.py render {cinema,task114}`. 1080/1080 segs, 90 + 90 figures (`figs/valgt_qc_*`).
- **Check:** Task114 ED/ES/EDV/ESV recomputed from `heart_seg.nii.gz` reproduce `cardiac_phase.csv` for all 90 (assert).
- **Output:** `results/valgt_cardiac_phase_cinema.csv` (same schema + RV columns + the Task114 values), `results/valgt_volumes.csv`; `results/valgt_vs_expert.csv` (`valgt_expert.py`, 35 ACDC/M&Ms with expert labels: CineMA abs err LV EDV 4.4 %, ESV 9.6 %, LV EF 3.7 pp; Task114 3.8 / 11.9 / 3.6 — a tie on val).

**QC** (same procedure as §13b): 4 agents (2 per segmenter, all 90 each), every MAJOR re-checked by me on the figure or, for ACDC/M&Ms, against expert labels (test p90 thresholds). Extra objective check for "tiny ES cavity on dark ES frames" flags: myocardial volume ES/ED (median 1.05, p90 1.14) — the flagged subjects (Aera P014, umr880 P009, umr780 P005) are not outliers, so their high EF is consistent with myocardial mass conservation and they are kept.

**CineMA: exclude 6 / 90** (`results/valgt_qc_exclude_cinema_acdc.csv`) → `results/valgt_cardiac_phase_cinema_qc.csv` (seg_flag = `qc_fail`, 84 ok):
| failure | subjects |
|---|---|
| **new mode:** false LV/MYO/RV on non-cardiac tissue at the image corner, every row | CMRx23 Val P009, CMRx24 Train P127, CMRx25 CIMAX P021 |
| false RV blob outside the heart, every row | CMRx25 Vida P021 (R1test C005) |
| nonsense labelling of an atypical stack (RV ED < ES) | CMRx25 umr670 P007 (R2test C005) |
| RV-ES under-segmented, expert RV EF err +18.7 pp | MNMs_A5P5W0 |

**Task114: exclude 6 / 90** (`results/valgt_qc_exclude_task114.csv`): CMRx24 Train P091 and CMRx25 Prisma P001 (ED apical LV unlabelled), CMRx24 Test P020 (RV-ES phase set by a dropped plane), CMRx25 umr780 P007 and IngeniaCX P013 (ES phase set by a corrupted/near-black GT frame), umr670 P007. Overlap with CineMA: 1 (umr670 P007).

**Watch (kept):** CineMA umr780 P045 (small apical RV-ES misses), CMRx23 Val P032 (noisy stack, RV EF 79 under both segmenters), Aera P014 / umr880 P009 / umr780 P005 (high EF, myo-conserving), umr680 P007 (near-static cine, EF 11 under both — a data question), ACDC_patient050 (expert says CineMA is right).

**CineMA vs Task114 reference on the 84 kept:** LV EF +1.6 pp mean, 4.6 pp mean |diff|; same ED phase 92 %, same ES phase 68 % (ES differs by ±1 frame in 21 of the 27). So switching the val reference changes which phase is reconstructed for ES in a third of subjects, mostly by one frame.

**Not done (needs a go):** wiring this into training (`ef_eval.py` CineMA backend + `cardiac_phase_csv` pointing at the QC'd file). The CSV stays under `_segmenter_audit/results/` until then.

## 15. Split v3: drop the QC-excluded subjects from every metric (2026-12-15, user decision)

**Decision.** The 23 subjects of §13b (17 test) and §14 (6 val) are removed from the split itself, not only from EF. Every reported metric (PSNR, breathing, EF, VTC) then uses one cohort, and nothing downstream needs its own exclusion logic.
- `training/splits/pooled_curated_v3.txt` = v2 minus those 23, train unchanged: **628 / 84 / 163**. Built by `tools/build_curated_split_v3.py`, which asserts each id is in the section the list says and the totals.
- `training/splits/qc_exclude_cinema_acdc.csv` = the list (id, section, failure, verified_by), now in git.
- Live pointers switched to v3: `training/config/default.yaml` `split_file`, `sbatch/train_final_518.sh`, `sbatch/eval_pooled_val.sh` default, `evaluation/src/engine/build_inputs/pooled.py` `DEFAULT_SPLIT_FILE`. `dataset_name` stays `curated898` (log-dir names and the requeue parser depend on it).
- **v2 is kept.** Every result before 2026-12-15 is n = 90 val / 180 test. Existing eval bundles were built from v2 (180 test) and are not rebuilt. Every eval consumer picks its cohort from the bundles' manifest split, not the split file, so the exclusion is enforced in `evaluation/paths.py` `filter_by_split` (drops the ids in `qc_exclude_cinema_acdc.csv`; used by run_vggt, run_baselines, score/run, ef_dice, aggregate and ~10 tools) and in `latent/vote_full_tables.py` `load`. Measured: 84 val / 163 test over the five pooled sources, 163 per rhythm cohort, MIITT/OCMR unchanged. The engines therefore no longer reconstruct or score the 23 either; there is no off switch.
- **Bundles archived (2026-12-15).** Many latent/analysis scripts list subjects straight from disk (`glob`/`listdir` of `out/`), and latent val inherited v2 from the VGGT ckpt's run config, so a code filter alone left leaks (motion EPE, dice floors, vote summaries, eval60 probe). The 23 subjects' bundle dirs were therefore MOVED (rename, same filesystem, nothing deleted) from every real `<cohort>/out/<id>` to `<cohort>/_excluded_v3/<id>`: 289 dirs in 54 cohorts across `scratch/eval/*`, `temp/owned1/eval60_full/*`, `scratch/interp/eval60/*_*60` (symlinked cohort aliases and `_superseded_*` cohorts skipped). List: `scratch/eval/_segmenter_audit/results/v3_archive_moves.txt` (original paths; revert = move each back). Measured after: pooled manifests 84 val / 163 test; every rhythm/OOD cohort 163; eval60_full af60/hrv60 163 each; eval60 probe 36.
- Code that asserted v2 counts updated: `latent/eval_vote_full.py` `N_SUBJ` (163), `latent/eval_vote.py` (36 probe bundles). `frame_selector/train.py` `make_ds` (used by latent/writer/frame_selector training and val) now takes `split_file` from the live `default.yaml`, not from the VGGT ckpt's run config.
- Latent vote merge (`latent/eval_vote_full.py merge`) drops the excluded ids from the v2-era task outputs, asserts exactly 326 (163 × af60/hrv60, no duplicates), and writes `summary_v3.json` next to the untouched v2 `summary.json`; `vote_full_tables.per_source` reads `summary_v3.json`. Re-merged for R / L / C2: 326/326 each. These EF columns are still Task114 until the CineMA switch. New v3 runs of `eval_vote_full` must use a FRESH `--out` (task sharding and `sidx` changed with the counts). `frame_selector --n-val` default 84.
- Also on v3: `sbatch/train_dangi_baseline.sh` (Dangi model selection), and `evaluation/src/score/ef_dice.py score` re-applies `qc_excluded()` to the dump's subject list, so re-scoring a pre-v3 dump or seg dir (e.g. re-segmenting old dumps with CineMA) yields the v3 cohort. Scripts that glob `out/` with no code filter (motion EPE, `dice_floors`, latent probes) are v3 only while the archived bundles stay archived.
- **Reproducing a v2 number** (n = 90/180): check out `412df34` (main before this change) AND move the archived bundles back.
- Training runs on v3 have a different val set (84), so their val numbers are not comparable with v2 runs.

## 16. Eval + training EF switched to CineMA-acdc (2026-12-15)

**Eval chain.** `evaluation/src/engine/run_seg.sh` now defaults to `SEG_CFG=cinema_acdc`: it sources `evaluation/src/engine/cinema_env.sh` (builds the disposable /tmp env from the §7 freeze on first use, verifies the `acdc_sax_0` weights' sha256 against the persisted copy) and runs `evaluation/src/engine/seg_cinema.py`, a port of `tools/segmenter_audit/run_cinema.py` (acdc, seed 0, zflip, crop centred on each subject's `mask_heart_pad10`, looked up in `evaluation/volumes`, then `temp/owned1/eval60_full`, then `scratch/interp/eval60`). `SEG_CFG=2d|3d_fullres` still runs Task114. `ef_dice.py` takes the same variable (via `paths.EF_SEG`), so the GT seg cache (`seg_gt_cinema_acdc/`) and the stamp check stay segmenter-matched. `paths.ef_summary` is now segmenter-keyed: CineMA results go to `metric_results/<split>/_ef_cinema_acdc/`, Task114 stays in `_ef/`, so a per-cohort merge can never mix segmenters. The merge also refuses to keep a cohort whose old per-subject rows contain a §15-excluded id. Baseline-internal nnU-Net calls (`fetal4d_gate.py`, `baselines/fetal_cmr_4d/recon_ef.py`) are part of those methods and are unchanged.
- Port check: on one A40 node, `seg_cinema.segment` and the audit `run_cinema.segment` gave bit-identical labels and crop boxes on 6 af12 volumes (GT + VGGT, 3 cohorts), and repeated runs were identical. Against the stored audit segs made on another node, 7/72 were identical and 65 differed in at most 1.7e-5 of voxels (run-to-run GPU numerics between nodes, not the protocol). Jobs 1080987, 1081184; script `temp/ab_port_cinema.py`.

**In-training EF val.** `logging.ef_seg_backend: cinema` (new backend in `training/monitor/ef_eval.py`: the same `seg_cinema.py` via subprocess, LV label 1) and `cardiac_phase_csv: scratch/data/whs/cardiac_phase_cinema_acdc.csv` (= §14's `valgt_cardiac_phase_cinema_qc.csv`; 84/84 v3 val subjects present, all `seg_flag=ok`; its `T114_*` columns equal the old table's ED/ES for 84/84, so the phase indexing is unchanged). CineMA needs the crop centre, so on EF epochs the monitor also writes each subject's `heart_roi_canonical` as `<subject>_roi.nii.gz` next to the volumes. `sbatch/train_final_518.sh` builds the env once at job start, in a subshell. All of it runs only on val EF epochs; the training step is untouched. Note the val ED/ES targets change for 32/84 subjects (ED differs for 7, ES for 27; CineMA vs Task114 phase picks), so val EF/per-phase numbers from runs before this are not comparable.

**Review follow-ups** (2 verifier agents × 2 rounds; commits `1e90101`, `cbc7fb8`):
- Latent probes whose dumps use a canonical or own ROI (`latent/ef_eval.py`, `latent/eval_miitt_rt.py`, `latent/scripts/e518_chain.sh`) are pinned to `SEG_CFG=3d_fullres`: `seg_cinema.py` cannot find a `mask_heart_pad10` for them.
- `ef_dice.py` stamps `seg_config` in each summary and refuses to merge into a file written by another segmenter.
- `run_fetal4d.sh` GT-ED roll cache defaults to `cinema_acdc`.
- **2026-12-23 (user decision):** the Fetal CMR 4D self-gating (`fetal4d_gate.py`, LV-area ED anchor) also defaults to CineMA-acdc (`--segmenter task114` = before). The Task114 step was our SAX adaptation, not part of the published method. Code only: every existing Fetal gate and reconstruction still uses Task114 gating, and CineMA's gating accuracy is not measured. `latent/eval_miitt_rt.py` on `exp/phase-query` is switched as well.
- `aggregate.py` warns on stderr when only a Task114 `_ef/` file exists for an arm.
- `tools/af_pilot_report.py` and `tools/fetal_failure_modes.py` read through `paths.ef_summary`.
- `cinema_env.sh`: build under `flock` (parallel jobs), explicit `|| exit 1` per build step (errexit is off left of `||`), weight sha checked once (`.weights_ok`), then `HF_HUB_OFFLINE=1`.
- Training monitor: a missing `heart_roi_canonical` logs a warning and skips that subject instead of failing the EF epoch.

**End-to-end check of the training path** (job 1114777, spgpu2; `temp/e2e_ef_cinema.py 8`): the first 8 v3 val subjects' GT ED/ES volumes go through the real val dataloader, `save_pred_volume` + `save_pred_roi` (canonical 1.4 mm, native z) and `segment("cinema")`. EF vs the reference CSV: slope 1.00, Spearman 1.00, MAE 0.86 pp, 0 skipped (the residual is the canonical resample vs the native frames the CSV was made from). This confirms the z-order, the ROI geometry and offline weight loading. `pytest tests/`: 369 passed.

**Existing results.** `qc_excl_af12.csv` (§13c) already is the v3 test cohort (n = 163). `qc_excl_vote_arms.csv` has n = 324, not 326, because the audit also drops MNMs_C2J0K3 (§1); v3 keeps it. The latent vote tables (`temp/owned1/vote_full/*/summary_v3.json`, docs/138) are v3 (n = 326) but their EF is Task114 (`ef_seg/nnunet_config = 3d_fullres`). Everything under `evaluation/metric_results/*/_ef/` is Task114 on v2 and needs a CineMA re-run.

**Re-score on v3 + CineMA (2026-12-16; spgpu2, jobs 1115547/8 + 1115635/6 GT, 1115806/7 pred, 1115549 + 1115808 vote).**
- Rhythm cohorts: `sbatch/rhythm24_seg.sh` (now `SEG_CFG`-aware) on af12 (16 arms) and hrv12 (15 arms) → `metric_results/test/<src>_<rhythm>/ef_cinema_acdc/<arm>.json`, masks in `scratch/eval/_rhythm24_segs_cinema_acdc/`. 31 × 163 subjects. Table: `python tools/rhythm24_ef_table.py <rhythm> --ef ef_cinema_acdc` (the Task114 lv_vanish fill is skipped for CineMA).
- Vote N sweep (docs/138 §8): `latent/scripts/vote_full_reseg.sh` re-segments the stored dumps (QC-excluded subjects dropped by `latent/scripts/ef_in_v3.py`), then `python -m latent.eval_vote_full merge --out <model> --ef ef_cinema_acdc` → `summary_v3_cinema_acdc.json`. R/L/C2 326/326 each.
- Not re-run: the gated pooled `_ef/` files (17 older arms) — not used by current tables; Task114 results stay where they were.
- Fixes found while running (all on main):
  - `cinema_env.sh`: the first smoke run failed on 5/10 tasks with `libmamba ... LockFile ... Stale file handle` — `~/.condarc` pins `pkgs_dirs` to `$HOME` (NFS) and several nodes built the env at once. The build now uses `micromamba --no-rc` with `CONDA_PKGS_DIRS` and `PIP_CACHE_DIR` under node-local `/tmp/$USER` (`77454ba`). Env build ≈ 7 min per node, then ≈ 0.2 s per volume on an L40S.
  - `latent/eval_vote_full.py merge` asserts that every task dir has `<ef>/rows.json` (a merge before all tasks finished would otherwise write a partial summary silently).
  - `tools/rhythm24_ef_table.py --ef ef_cinema_acdc` skips the lv_vanish EF fill, whose saved masks are Task114.
  - The svr env had lost the repo's editable install (`import training` worked only from the repo root); re-installed with `pip install --no-deps -e .` from main (2026-12-16).
  - `sbatch/rhythm24_seg.sh`: non-SLURM `REPO` fallback pointed at the old `vggt-afsim` worktree → main.
- docs/138 tables under CineMA: `python -m latent.vote_full_tables --ef ef_cinema_acdc` (R/L/C2 only; output `temp/vote_tables_cinema/vote_full_tables_cinema_acdc.txt`, Task114 rerun beside it). Paired |dEF| (pp, bundle n = 326, Wilcoxon), Task114 → CineMA:

  | pair | N = 1 | N = 60 |
  |---|---|---|
  | R − C2 | +7.33 → +9.75 (both p < 1e-34) | +0.78 (p 2e-8) → **+0.22 (p 0.16, n.s.)** |
  | L − C2 | +15.89 → +19.36 | +0.67 (p 2e-8) → **−0.26 (p 0.047, L better)** |
  | L − R | +8.50 → +9.62 | −0.11 (n.s.) → **−0.48 (p 9e-6, L better)** |

  At N = 1 C2 wins by more under CineMA. **At N = 60 the conclusion changes:** C2's EF lead over the vote arms (Task114) disappears, and L becomes the best on |dEF| (3.12 vs C2 3.37, R 3.60). PSNR / hole are segmenter-independent and unchanged (m60: R − C2 +0.27 dB, L − C2 +0.45 dB). The docs/143 caveat still applies: a second seed of R moves |dEF| by 0.1–2.0 pp, so sub-pp margins at N = 60 are not established across seeds. Pointers to §16 were added at the top of docs/119, 123, 130 and 138.

af12 / hrv12, EF MAE pp (bias), n = 163:

| method | af12 | hrv12 |
|---|---|---|
| fetal_cmr_4d | 8.75 (−6.6) | 6.34 (−4.3) |
| cinevol_masked | 11.39 (−10.0) | 5.98 (−4.7) |
| VGGT diff1000 | 7.32 (−5.9) | 7.29 (−6.6) |
| VGGT diff1000_sel_B_roi_20k | 4.22 (+0.6) | 3.57 (−0.1) |
| sel_oracle | 3.78 (+0.9) | 3.36 (+0.9) |
| SVR baselines, hw0, nogather | 37–45 | 38–45 |

Vote |dEF| pp, af60+hrv60 (n = 326): m60 R 3.60 / L 3.12 / C2 3.37; m1 R 15.2 / L 24.8 / C2 5.47.

**Verification** (independent agent, computed): every file 163 unique subjects, no excluded ids, `seg_config = cinema_acdc`, GT EF identical across arms. Against the audit's independent CineMA run (11 overlapping af12 arms, 1793 pairs): 90 % bit-identical, LV EF max diff 0.66 pp, per-arm MAE within 0.008 pp, same ranking. Vote rows reproduce the audit to ≤ 0.39 pp (the audit's 324 vs 326 = MNMs_C2J0K3). Task114 → CineMA changes GT EF per subject (mean +0.6, SD 6.1 pp, 26/326 > 10 pp), but method ranking by EF MAE holds (Spearman 0.97 af12, 0.96 hrv12); diff1000 7.33 → 7.32, fetal 8.62 → 8.75 on af12.
