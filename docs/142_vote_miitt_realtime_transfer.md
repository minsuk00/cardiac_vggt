# 142 — "Every frame votes" on real real-time data: MIITT RT transfer test

> **TL;DR & takeaway** (2026-10-28, complete; 3 MIITT subjects × 3 arms; n = 3, per subject, no p-values)
> - **Question:** the vote (docs/138, docs/139) was trained and tested only on gated cine with simulated
>   breathing and arrhythmia. Does it work on **real free-breathing real-time (RT) cine**, which no model has
>   seen? Test data: two volunteers and one AF cardiomyopathy patient, scored against the same subject's gated
>   breath-hold cine. Arms: R (224), R336, R518. N = 60 consecutive RT frames per plane, 120 contiguous targets
>   (3 s) per subject.
> - **Yes, the vote transfers.** All 9 subject × arm runs give clean anatomy on every plane, **0 heart holes**,
>   and periodic volume–time curves. **EF is within 0.0–6.6 pp of gated EF** (gated 60 / 71 / 45 %). The
>   no-model control, which copies one raw frame per plane, gives EF 11–17 %, so the EF comes from the model.
>   Through-plane, the models are 2–5× smoother than the raw frames and near gated cine (§3.4).
> - **The R336 / R518 > R ordering from docs/139 is NOT reproduced on real data.** Mean |ΔEF| vs gated: R 2.8,
>   R336 3.4, R518 4.6 pp. Each arm wins on one subject. At n = 3, these 1–4 pp differences are within the
>   spread you would expect between an RT and a gated EF of the same heart. They do not overturn docs/139; they
>   also do not confirm it.
> - **The AF patient's beat-to-beat EF is visible.** All three arms reconstruct the same three beats with
>   EF ≈ 48 / 40 / 46 % (range 9–10 pp). The volunteers' beats differ by ≤ 4 pp (beat-EF SD 0.5–2.0).
>   Model-free check: on the raw RT reference plane the LV fractional area change at the same beats is
>   44 / 35 / 43 %, so the dip is in the data. Caveat: the beat-to-beat information can only enter through the
>   reference plane, because the other planes hold fixed 1.5 s windows (§4).
> - **Cost:** recon s/volume (L40S, N = 60, D = 13) R 6.0, R336 15.1, R518 50.6. nnU-Net 1.44 s/volume.
> - **Caveats:**
>   - Gated EF is the clinical reference, not truth: a breath-hold, beat-averaged acquisition at higher
>     resolution (1.5 vs 2.3 mm).
>   - AF patient: RT has 12 planes, gated 15 (user decision: EF-only comparison; EDV/ESV are reported, but with
>     different coverage).
>   - One 3 s target window per subject: 2–4 beats.

## 1. Setup

- **Data (docs/78):** `scratch/data/MIITT/nifti/<s>/{realtime,gated}/sax/4d_recon.nii.gz`, already reconstructed
  images (converted from the .mat files by `tools/convert_miitt_to_nifti.py`).
  - RT: 128², 2.3 mm, dz 10 mm, 180 frames × 25 ms (4.5 s), free-breathing, no ECG.
  - Gated: 1.5 mm, dz 10 mm, 30 phases, breath-hold.
  - MIITT is in no training split (pooled_curated_v2 has 0 MIITT subjects), so every arm sees these hearts for
    the first time.
- **Subjects:** Volunteer1, Volunteer2, Patient_2024Jan04_Cardiomyopathy_AFib.
  - RT D = 13 / 13 / 12; gated D = 13 / 13 / 15.
  - The AF patient fails the goal's STOP rule (D differs). The user chose to proceed with an EF-only comparison
    for this subject.
- **Arms:** R = `temp/owned1/vote/R_v2/best.pt` (224), R336 = `R336_r3/best.pt`, R518 = `R518_r3/best.pt`
  (docs/139).
  - `frame` = no model: each plane's window-centre RT frame, with the reference plane at frame t.
  - `gated` = the gated cine, all 30 phases.
- **Information contract:** the model gets z per slice only. No cardiac or respiratory phase, no ECG.
  - The reference plane is the dataset's mid-ventricular plane (z6 for all three subjects). It carries the
    60-frame consecutive window holding target t, with only t marked (`latent.ef_eval_seq.ref_window`).
  - Every other plane gets a fixed 60-frame consecutive window (centre from `rng(name_seed)`, as in
    `eval_vote_full.nested`).
  - Targets: RT frames 30..149, i.e. 120 contiguous targets, 3 s.

## 2. Geometry (step 1)

`latent/build_miitt_rt.py` builds canonical inputs: 1.4 mm / 256² in-plane, native z, LPS, 0.5 / 99.9 percentile
normalization. RT uses `run_vggt_rt.build_rt_bundle`; gated gets the same in-plane resample and normalization.
The NIfTI headers are synthetic (diagonal, origin 0), so slice correspondence is checked from the **images**:

| subject | best same-order NCC (offset) | best reversed | order | flipped-RT fault case |
|---|---|---|---|---|
| Volunteer1 | 0.109 (+2) | 0.040 | OK | caught |
| Volunteer2 | 0.504 (+0) | 0.121 | OK | caught |
| AF patient | 0.355 (+2) | 0.154 | OK | caught |

- **Slice order:** the check is order only (same − reversed ≥ 0.05). NCC barely separates adjacent planes
  because RT and gated differ in contrast and FOV.
- **Correspondence:** the renders (`figs/142/geom_<s>.png`) show the same slice order with apex at z0. The
  volunteers' planes correspond one-to-one. The AF RT stack sits inside the gated one at an offset of about 2–3.
- **Masks:**
  - Every volume (all arms, gated) is multiplied by its content mask (geometric FOV) and its heart ROI: the
    provided `heart_roi`, max over time, dilated 7 px in-plane.
  - `figs/142/check_refs.png` confirms the masking.
  - For Volunteer1 the gated ROI reaches one plane further basally (z10, LVOT / atria only, no LV seg) than
    the RT ROI (z9).

## 3. Results

### 3.1 EF / EDV / ESV vs gated (primary)

Recon EF is max/min LV volume over the 120 targets. Gated EF comes from the 30-phase gated cine. nnU-Net Task114,
`-tr nnUNetTrainerV2_MMS`, LV = label 1.

| subject | arm | EF % | ΔEF | EDV mL | ESV mL | holes | s/vol |
|---|---|---|---|---|---|---|---|
| Volunteer1 | gated | 60.2 | | 136 | 54 | | |
| | R | 54.6 | −5.6 | 133 | 60 | 0 | 6.0 |
| | R336 | 57.2 | −3.0 | 140 | 60 | 0 | 14.8 |
| | R518 | 54.5 | −5.7 | 131 | 60 | 0 | 51.2 |
| | frame | 15.4 | −44.8 | 97 | 82 | | |
| Volunteer2 | gated | 71.4 | | 114 | 33 | | |
| | R | 71.4 | −0.0 | 129 | 37 | 0 | 5.9 |
| | R336 | 74.4 | +2.9 | 130 | 33 | 0 | 15.4 |
| | R518 | 72.8 | +1.4 | 125 | 34 | 0 | 50.0 |
| | frame | 17.0 | −54.4 | 78 | 64 | | |
| AF patient | gated | 45.4 | | 181 | 99 | | |
| | R | 48.1 | +2.7 | 183 | 95 | 0 | 5.5 |
| | R336 | 49.7 | +4.4 | 186 | 93 | 0 | 13.7 |
| | R518 | 51.9 | +6.6 | 181 | 87 | 0 | 35.4 |
| | frame | 10.8 | −34.6 | 158 | 141 | | |

**Mean |ΔEF|:** R 2.8, R336 3.4, R518 4.6 pp.

- **Bias pattern:**
  - Volunteer1: all three arms under-estimate EF, from the same ESV (+6 mL).
  - Volunteer2: all three over-estimate EDV by 11–16 mL.
  - AF patient: all three over-estimate EF, with ESV −4 to −12 mL.
  - Within a subject the arms agree with each other better than with gated (the EF spread across arms is
    2.7 / 3.0 / 3.8 pp). Most of the deviation is therefore shared, i.e. a property of the RT input or of the
    RT-vs-gated difference, not of the model resolution. **Hypothesis, not tested here:** lower RT in-plane
    resolution and breath-hold vs free-breathing physiology.
- **Holes:** fraction of heart-ROI voxels with coverage < 0.5 is 0.0000 for every arm and subject.

### 3.2 Volume–time curves and cycle-to-cycle variation

`figs/142/vtc.png` shows LV volume over the 120 targets (25 ms per frame), per arm, with detected beats and the
gated EDV/ESV lines.

- All three model arms produce the same beat timing.
- Volunteer2: 4 beats, ~0.68 s period.
- Volunteer1: ~1.1 s period with long diastasis plateaus, 2 detected beats inside the window.
- The `frame` control moves only through its reference plane, so its curve is a low-amplitude copy.

Beats are detected with `find_peaks` (distance ≥ 12 frames, prominence 0.1 · range). ED = peak, ES = minimum
until the next peak.

| subject | arm | per-beat EF % | beat-EF SD |
|---|---|---|---|
| Volunteer1 | R | 53.6, 50.5 | 1.6 |
| | R336 | (8.5\*), 53.0, 48.9 | 2.0 excl. \* |
| | R518 | 52.4, 50.5 | 0.9 |
| Volunteer2 | R | 67.4, 70.7, 69.9, 70.1 | 1.3 |
| | R336 | 72.1, 73.1, 72.7, 73.5 | 0.5 |
| | R518 | 69.7, 71.3, 71.7, 71.1 | 0.8 |
| AF patient | R | 48.1, 39.4, 46.5 | 3.8 |
| | R336 | 49.1, 39.9, 46.1 | 3.8 |
| | R518 | 51.9, 42.0, 49.3 | 4.2 |

\* Detector artefact: a 2-frame notch in R336's Volunteer1 diastolic plateau (~1.15 s in `vtc.png`) passes the
prominence threshold. `rows.json` keeps it, and the score printout's SD of 20.1 includes it.

### 3.3 Is the AF beat-to-beat variation real? (model-free check)

`temp/owned1/miitt_rt/refplane_fac.json` holds the LV fractional area change (FAC) on the **raw RT reference
plane** (the `frame` arm's z6 nnU-Net segmentation), measured at each model arm's beat ED/ES frames:

| subject | arm's beats | model beat EF % | raw ref-plane FAC % |
|---|---|---|---|
| AF patient | R | 48.1, 39.4, 46.5 | 44.2, 34.9, 43.0 |
| | R336 | 49.1, 39.9, 46.1 | 44.5, 34.9, 40.3 |
| | R518 | 51.9, 42.0, 49.3 | 48.3, 34.5, 42.5 |
| Volunteer2 | R336 | 72.1, 73.1, 72.7, 73.5 | 66.0, 65.7, 66.3, 65.4 |

- The AF patient's second beat is weaker in the raw data: FAC −8 to −9 pp vs the other two beats. All three
  arms reproduce it as an EF drop of −8 to −10 pp.
- This beat has the shorter cycle: its ED to the next ED is 27–28 frames (≈ 0.68 s), vs 37 frames (≈ 0.93 s)
  for the beat before it.
- The volunteers' raw FAC is flat beat to beat, and so are the reconstructions.

### 3.4 Through-plane consistency

`temp/owned1/miitt_rt/through_plane.json` measures LV-area z-profile roughness: the mean |second difference| of
LV area along z, divided by the mean area, averaged over all targets (lower = smoother).

| subject | gated | frame | R | R336 | R518 |
|---|---|---|---|---|---|
| Volunteer1 | 0.12 | 0.50 | 0.27 | 0.22 | 0.25 |
| Volunteer2 | 0.16 | 0.72 | 0.15 | 0.15 | 0.19 |
| AF patient | 0.25 | 0.59 | 0.18 | 0.19 | 0.16 |

- The raw frames (planes at unrelated phases) are 2–5× rougher than the models. The models are at or below
  gated roughness for Volunteer2 and the AF patient, and about 2× gated for Volunteer1.
- `figs/142/reslice_<s>.png` (long-axis reslice at ~ED / ~ES): the model LV is a coherent tapered cavity at both
  phases, whereas the frame arm's is jagged.
- No arm is consistently smoothest.

### 3.5 Figures

- `figs/142/allz_<s>.png`: all z planes at ~ED / ~ES (argmax / argmin of each arm's own curve), gated + frame +
  R / R336 / R518, with the nnU-Net LV contour.
- `figs/142/reslice_<s>.png`: long-axis reslice.
- `figs/142/vtc.png`: volume–time curves.
- `figs/142/geom_<s>.png`, `check_refs.png`: geometry and masking checks.
- `figs/gifs/miitt_rtinput_<s>.gif` (2026-10-29, `latent/scripts/gif_examples.py`, no inference): top row the RT
  input itself (RT frame 30 + t on every plane, `inputs/<s>/rt.npy`, masked like the recon), bottom row R at
  N = 60 for target t; 120 targets, 4 planes over the LV incl. the reference plane. Same scan, so planes are
  aligned. Only the reference plane is time-matched by construction: the other planes' recon comes from a fixed
  window (§4), so it need not match RT frame t there (seen e.g. on Volunteer1 z9).
- `figs/gifs/miitt_<s>.gif` (older): gated cine (looped) vs R; separate acquisitions, so planes only roughly
  matched. Made by an earlier version of `gif_examples.py`.

## 4. Answers and caveats

1. **Does the vote transfer to real RT data? Yes.**
   - 9/9 runs give anatomically plausible volumes on every plane, 0 holes, periodic VTCs with consistent
     timing across arms, and EF within 6.6 pp of gated.
   - The deviations are shared across arms, so they look like RT-vs-gated differences, not model failure.
     This is not proven: gated is not truth.
2. **Does R336 / R518 > R hold? Not on this test.**
   - Mean |ΔEF| is R 2.8 < R336 3.4 < R518 4.6. Per subject, the best arm is R336 (Volunteer1), R (Volunteer2)
     and R (AF patient).
   - With n = 3 and a reference that is itself a different acquisition, this neither confirms nor refutes
     docs/139 (180 test subjects, significant). Within-subject arm differences (≤ 3.8 pp) are smaller than the
     shared RT-vs-gated offsets.
   - What would settle it: more MIITT subjects (13 available, docs/78), or an RT reference that does not depend
     on gated cine.
3. **Is the AF patient's beat-to-beat EF visible? Yes.**
   - The three beats come out at about 48 / 40 / 46 %, and the dip is in the raw reference-plane FAC.
   - Mechanism caveat: by design, the per-target information enters through the reference plane. The other
     planes are fixed 60-frame (1.5 s) windows. The whole-volume beat EF therefore tracks the reference plane's
     contraction. That is correct use of the information contract, but a beat whose abnormality is off the
     mid-ventricular plane would be under-represented.

**Further caveats:**
- **Window length:** one 3 s target window per subject (2–4 beats). Cycle-to-cycle SD from 2 beats is
  indicative only.
- **AF patient coverage:** gated has 15 planes vs RT 12. EF is compared; EDV/ESV are coverage-dependent.
- **Single checkpoints:** one checkpoint per arm, the same ones as docs/139.

## 5. Repro

Run from the worktree root (`/home/minsukc/vggt-latent-fusion`, branch exp/latent-fusion), on a compute node,
in the `svr` env:

```
python -m latent.build_miitt_rt --out temp/owned1/miitt_rt/inputs                      # geometry + renders
unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/miitt_rt.sh   # recon, 9 array tasks
python -m latent.eval_miitt_rt refs --out temp/owned1/miitt_rt                          # frame + gated volumes
python -m latent.eval_miitt_rt manifest --out temp/owned1/miitt_rt
bash evaluation/src/engine/run_seg.sh temp/owned1/miitt_rt/ef_in temp/owned1/miitt_rt/ef_seg
python -m latent.eval_miitt_rt score --out temp/owned1/miitt_rt                         # rows.json + table
python -m latent.scripts.miitt_figs --out temp/owned1/miitt_rt                          # figs/142, through_plane, refplane_fac
bash latent/scripts/pack_miitt.sh temp/owned1/miitt_rt                                  # per-subject tars
python -m latent.scripts.gif_examples                                                   # figs/gifs/ (§3.5)
```

- **Job and timings:** job 64976757 (L40S). Wall time per task: R 15–16 min, R336 32–36 min, R518 77–107 min.
  nnU-Net: 1530 volumes in 36.7 min on gl1714 (L40S).
- **Outputs in `temp/owned1/miitt_rt/`:**
  - `recon/<arm>/<s>.json`: per-target s/volume and holes.
  - `rows.json`, `through_plane.json`, `refplane_fac.json`.
  - `nifti_s00{0,1,2}.tar`: per-subject inputs + nnU-Net seg masks.
  - `ef_nifti_meta.tar`: manifest + dump id.
  - Extract with `for f in *.tar; do tar xf $f; done` inside that dir.
- **Smoke runs** (kept): `temp/owned1/miitt_rt_smoke{,2}`.
