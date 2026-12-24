# 139 — "Every frame votes" round 3: input resolution, splat density, random reference plane

> **TL;DR & takeaway** (2026-10-28, complete; full test, 180 subjects × af60/hrv60, paired vs R at subject level)
> - **⚠️ 2026-11-02 (docs/143 §6.4): seed check.** R's EF moves 0.1–2.0 pp between training seeds; R336's moves
>   ≤ 0.3 pp at N ≥ 6. R336 > R replicates on both seeds (VTC NMAE every N, |ΔEF| N ≥ 6), but its low-N EF
>   margins below are seed-0-inflated (seed 1: −0.9 pp at N = 6, not −2.3). Rref / R224s518 vs R margins are
>   inside R's seed spread → not established.
> - **Question:** does the real-pixel vote (docs/138, best config = arm R) improve with a higher model input
>   resolution (336, 518), a denser splat, or a random (instead of consecutive) reference plane? Judged on its own
>   EF/VTC/holes vs N; the decode C2 is a reference row only.
> - **Resolution helps, on both primary metrics, at every N.** R336 and R518 (both initialized from the 518 paper
>   ckpt) beat R on |ΔEF| (−0.7 to −4.2 pp) and VTC NMAE (−0.4 to −2.0), all p ≤ 7e-4, with fewer N ≤ 6 holes.
>   At N = 60 (af60) R518 has |ΔEF| 2.38 / NMAE 4.70 and R336 2.16 / 4.94, vs R 3.08 / 5.33 (C2 reference
>   2.29 / 5.17).
> - **R518 vs R336:** R518 is better on VTC NMAE (−0.1 to −0.5) and on N = 1 |ΔEF| (−1.2), and has +0.07 to
>   +0.30 dB PSNR. |ΔEF| at N ≥ 6 is not different. Cost: 2.8× R336's s/volume (N = 60: 34.2 vs 12.4 s; R 5.4).
> - **Random reference plane (Rref) and splat density alone (R224s518) do not help:** each lowers |ΔEF| at N ≤ 24
>   but costs PSNR and leaves VTC NMAE equal or worse. So R336/R518's gain comes from input res (+ the 518 init),
>   not from splat density.
> - **Recommendation for the next round: R336** (consecutive reference plane, 336 input, splat 336, 518-ckpt init):
>   most of R518's EF/VTC gain at 36 % of its cost. Use R518 only if VTC / single-frame EF matters more than 2.8×
>   compute. Caveats: this is a recipe-vs-recipe result, not "336 beats 224": resolution is confounded with init
>   (no 224 arm from the 518 ckpt was run), and each arm is one training seed (p-values cover test-subject
>   variance, not training-run variance) — §5.
> - **Real RT data (docs/142, MIITT, n = 3):** all three arms transfer: 0 holes, and EF within 6.6 pp of gated. The
>   ordering is not reproduced there: mean |ΔEF| R 2.8, R336 3.4, R518 4.6 pp, mostly shared RT-vs-gated
>   offsets. Too few subjects to overturn this doc.
> - **Cost vs CardioStitch (§4.1, D = 15, L40S, no splat):** at N = 60 latent fusion takes 6.3 / 16.5 / 58.3 s at
>   224 / 336 / 518 vs CardioStitch 35.0 / 164 s / OOM (CardioStitch at 518 OOMs from N = 30). Latent fusion is
>   linear in N; the gap grows with resolution.
> - **Report + GIFs (§7):** `_html/latent_fusion_vote_report.html`; example cines in `figs/gifs/`.
> - **Step 1 passed:** code + 29 tests; the R path is bit-identical; the 518 paper ckpt run at 336 is a sane init.
> - **R518 K rule (user decision 2026-10-21):** K ~ U{2..min(12, ⌊160/D⌋)} (`--max-frames 160`); K = 12 does not
>   fit at D = 20. Changes ≤ 33 / 628 training subjects (D ≥ 14).
> - **R518 N = 60 memory:** a no-grad N = 60 vote at 518 ran out of memory for D ≥ 18. R518 trains with the
>   info-only N = 60 val off; for Step 3 an exact host-RAM offload makes D = 20 fit (36.5 GB) (§2–3).

## 1. Arms (all = docs/138 arm R unless stated)

R = latent-fusion trunk + shared DPT vote head, K ~ U{2..12}, non-reference planes K random frames, reference
plane a consecutive window holding the target frame (only it marked), lr 2e-4 / 1e-5 / 1e-5, loss vol L1 +
0.5 heart L1, 30k steps, seed 0, val every 2000 at N=12 (stratified 30), best.pt by val.

| arm | change vs R | init | flags (`latent/vote_train.sh`) |
|---|---|---|---|
| Rref | reference plane also K random frames, target frame forced in at a random slot, only it marked | CardioStitch 224 | `--sample rand --ref-sample rand` |
| R336 | model input 336 (24² tokens), splat 336² points | 518 paper ckpt run at 336 | `--img 336 --splat-res 336` |
| R518 | model input 518 (37² tokens), splat 518² points | 518 paper ckpt `final518_diff1000` | `--img 518 --splat-res 518` |
| R224s518 | splat 518² points only (control: input res vs splat density) | CardioStitch 224 | `--splat-res 518` |

Window `w = 3` patches at every resolution (as docs/135's 518 trunk), so the latent's xy window is physically
smaller at 336 / 518.

## 2. Step 1 (code + tests + probes; gl1714, L40S)

Code (all `latent/`): `train_splat.py` `--img`, `--init`, `--splat-res`, `--ref-sample` (+ `rand_ref_window`,
`init_ckpt`; `build()` sets `train_trunk_g.IMG`, which `inputs_from_batch` resamples the native slices to);
`splat_v0.py` `VoteHead(splat_res=)` + `run_vote` resamples the native slice to S² points (bilinear,
align_corners=True, as `training/config` `splat_res`), output grid stays (D, 256, 256); `eval_vote.load_model`
reads img / init / splat_res from args.json (old arms default to 224 / 256); `scripts/mem_vote.py` `--img
--splat-res --D`; new `cs_val_res.py`, `test_splat_r3.py`.

- **R path unchanged:** pre-edit vs post-edit at img 224 / splat 256 on fixed synthetic inputs (perturbed head,
  open read gates), `torch.use_deterministic_algorithms(True)`: V (eval + train), Δ, c, coverage and the head's
  last-layer gradient **bit-identical**; trunk gate gradient differs by 9e-8, the same as re-running the
  pre-edit code (7e-8: flash-attention backward is non-deterministic). Without deterministic mode the splat's
  atomic scatter_add varies V by ~3e-7 run to run even with unchanged code.
- **Tests 24/24** (`latent/test_splat_r3.py` 10 + `test_splat_v0.py` 14): shapes / grad reach the head and the
  trunk at (img, splat) = (224, 256), (336, 336), (518, 518), (224, 518); init (Δ = 0, c = 0) = splat of the
  plane's frame mean, |V − splat(mean)| ≤ 8e-7 at every density, |V − mean| 2e-7 at 256, ≤ 1.1e-4 at 336 / 518 on
  smooth content; `rand_ref_window` holds the target frame at its slot, distinct frames, every slot occurs,
  not a window (fault case fires); real val subject: Rref keeps R's target / GT, its reference plane holds the
  target at tslot and `build_inputs` marks exactly that one frame; `--sample seq --ref-sample rand` refused.
- **518 ckpt at 336 is sane** (`latent/cs_val_res.py`, full CardioStitch forward, same 30 val episodes as
  `cs_val224`): 518 at 518 **23.48** dB, 518 at 336 **22.89**, CardioStitch 224 at 224 23.01, no-model frame
  20.21 — R336's init is on par with the 224 init.
- **Memory / speed, one training step** (`mem_vote.py`, synthetic, AdamW incl., L40S 46 GB;
  `temp/owned1/r3/mem_probe.jsonl`):

| img / splat | D | K | s/step | peak GB |
|---|---|---|---|---|
| 224 / 256 (R) | 20 | 12 | 7.1 | 20.0 |
| 224 / 518 | 20 | 12 | 7.5 | 35.6 |
| 336 / 336 | 20 | 12 | 19.3 | 29.0 |
| 336 / 336 | 20 | 16 | 26.1 | 34.6 |
| 336 / 336 | 20 | 20 | OOM | |
| 518 / 518 | 20 | 4 / 6 / 8 | 19.7 / 28.8 / 37.8 | 26.1 / 33.0 / 39.6 |
| 518 / 518 | 20 | 10, 12 | OOM | |
| 518 / 256 | 20 | 6 / 8 | 28.5 / 37.7 | 32.2 / 39.0 |
| 518 / 518 | 11 | 12 | 21.9 | 34.6 |
| 518 / 518 | 14 | 12 | OOM | |

At 518 the memory is the trunk + DPT tokens (37² per frame), not the splat (518² vs 256² splat: same peak);
budget ≈ 132–160 frames per step. At 224 the 518² splat costs +15.6 GB (35.6 vs 20.0).

**R518 K rule (user decision):** `train_splat.py --max-frames 160` → each step K ~ U{2..k_cap}, k_cap =
min(12, ⌊160 / D⌋) (`k_cap`, test `test_k_cap`; off = bit-identical rng stream). Training D (manifest `n_z`,
628 subjects): 595 have D ≤ 13 (unchanged), 15 D = 14 (K ≤ 11), 9 D = 15 (≤ 10), 5 D = 16 (≤ 10), 4 D = 17–20
(≤ 9–8). The probe's D = 20, K = 8 step: 40.0 GB.

**No-grad vote at N = 60 (val / Step 3; `mem_vote.py --eval-k 60 --eval-D`, `temp/owned1/r3/mem_probe_val518.log`):**

| img / splat | D | state resident | peak GB |
|---|---|---|---|
| 518 / 518 | 16 | none (eval-only) | 39.9 (79 s) |
| 518 / 518 | 18 | none | OOM |
| 518 / 518 | 20 | none | OOM |
| 518 / 518 | 18 | AdamW state (grads cleared) | OOM |
| 518 / 518 | 18 | grads + AdamW (train loop as is) | OOM |
| 518 / 518 | 18, N = 12 | grads + AdamW | 20.1 |
| 336 / 336 | 20 | none | 23.3 |
| 336 / 336 | 18 | grads + AdamW | 28.5 |
| 224 / 518 | 18 | grads + AdamW | 23.3 |

The DPT head is already chunked (8 frames); the likely hold-all (from the code, not measured) is the trunk's
intermediate outputs for all D·N frames, which the head reads. (The earlier init eval-only at N = 60, 36.1 GB, passed because the stratified 30 val subjects
contain no D = 18 stack.) Val D: max 18 (3 subjects); test D: 16 ×3, 17 ×1, 18 ×5, 20 ×1.

## 3. Step 2 (training)

| arm | job | out |
|---|---|---|
| Rref | 64552447 | `temp/owned1/vote/Rref_r3` |
| R336 | 64552448 | `temp/owned1/vote/R336_r3` |
| R224s518 | 64552449 | `temp/owned1/vote/R224s518_r3` |
| R518 | 64553684 | `temp/owned1/vote/R518_r3` (`--max-frames 160 --eval-n2 0`: the info-only N = 60 val off, user go 2026-10-21; best.pt still by N = 12) |

**Eval memory fix (for R518 Step 3):** `splat_v0.SplatTrunk` moves the 4 DPT-input token tensors to host RAM
when grad is off and they exceed `OFFLOAD_GB = 16` (518 at D·N ≳ 750 frames; never at 224 / 336, never in
training), `VoteHead` copies each 8-frame chunk back. Exact: `test_offload_exact` (4 resolutions) — Δ and c
`torch.equal`, V within 1e-5 (splat atomic-add noise), offload happens, not under grad; 29 / 29 tests pass.
518 / 518, N = 60, eval-only: D = 18 → 33.2 GB GPU, 24.8 GiB host RSS, 105 s; D = 20 → 36.5 GB, 27.4 GiB, 100 s
(the eval job has 48 GB host). So every test subject fits at N = 60.

Final val (30 stratified, N = 12 / N = 60 heart PSNR; R_v2 26.69 / 30.00): Rref 26.42 / 30.18 (best = 30k);
R224s518 26.53 / 30.23 at 30k, but the evaluated best.pt is 24k (26.52 / 30.08, see below); R336 **26.61 / 30.23**
(best = 30k; resumed at 14k after the quota crash, job 64634506); R518 **26.88** (best = 30k; N = 60 val off;
4 d 7 h wall, 12.4 s/step). Full-test evals: Rref 64637375, R224s518 64637376, R336 64709429 (+ 64778610),
R518 64805177 (`--time=4-00:00:00`: R336's tasks took up to 13 h, 518 is slower than the 1-day default).

**Inode quota hit (2026-10-22 ~19:50):** the shared owned1 fileset reached its file cap (6,291,456; space was
only 60 % used). Casualties: R224s518 finished 30k steps but its step-30k `best.pt` save failed (val N12 26.529);
the on-disk `best.pt` is step 24k (26.522, Δ 0.007 dB) and is the one evaluated. R336 crashed at its step-15k
save (resumes from step-14k `last.pt`). Rref's first full-test eval (64627084) failed in every task. Each full
eval writes ~303k NIfTIs (nnU-Net `ef_in/` + `ef_seg/`); the tables read only `test/*.json` + `ef/rows.json`.
Fix: `latent/scripts/pack_ef.sh` packs a scored task's `ef_in/` + `ef_seg/` into one `ef_nifti.tar` (lossless,
masks kept; loose files removed only after member count = file count and `tar --compare` passes; fault case
checked) — applied to R / C2 / L, and `vote_eval_full.sh` now packs each task after scoring.

## 4. Step 3 (eval)

Tables: `python -m latent.vote_full_tables --r3 Rref,R224s518,R336,R518 --ref R` → per-source table, paired vs R
per N at bundle (n = 360) and subject (n = 180: a subject's af60 + hrv60 bundles averaged) level for PSNR, |ΔEF|,
VTC NMAE, heart holes (Wilcoxon), and s/volume. Default mode unchanged (output byte-identical to docs/138's
`tables.log`).

**Rref, R224s518 vs R (full test, `temp/owned1/vote_full/tables_r3_partial.log`).** Paired, subject level
(n = 180; mean diff vs R, subjects where the arm is better, Wilcoxon p). |ΔEF| and VTC NMAE lower = better:

| N | Rref PSNR | Rref \|ΔEF\| | Rref NMAE | R224s518 PSNR | R224s518 \|ΔEF\| | R224s518 NMAE | R224s518 heart hole |
|---|---|---|---|---|---|---|---|
| 1 | −0.13 (62, 8e-5) | **−1.70** (127, 2e-8) | +0.21 (n.s.) | +0.05 (n.s.) | **−1.49** (117, 2e-5) | −0.27 (102, 0.02) | **−0.087** (175, 5e-31) |
| 6 | −0.25 (45, 9e-15) | **−1.57** (125, 2e-9) | −0.19 (n.s.) | −0.15 (53, 7e-9) | **−1.78** (126, 4e-10) | −0.14 (n.s.) | −0.009 (118, 1e-7) |
| 12 | −0.36 (28, 2e-20) | **−0.80** (110, 5e-5) | +0.07 (n.s.) | −0.25 (40, 1e-15) | **−0.53** (110, 3e-3) | +0.21 (n.s.) | 0 |
| 24 | −0.25 (39, 3e-15) | **−0.46** (108, 3e-4) | +0.21 (77, 0.02) | −0.29 (24, 6e-21) | **−0.71** (110, 7e-5) | +0.24 (73, 0.01) | 0 |
| 60 | −0.05 (n.s.) | −0.13 (n.s.) | +0.21 (72, 6e-3) | **−0.47** (14, 3e-28) | −0.39 (109, 0.02) | **+0.50** (58, 4e-7) | 0 |

Absolute (af60 all, PSNR / |ΔEF| / slope / NMAE): R m12 25.58 / 5.22 / 0.92 / 6.80, m60 30.33 / 3.08 / 0.96 / 5.33;
Rref m12 25.23 / 4.31 / 0.90 / 6.75, m60 30.29 / 2.97 / 0.95 / 5.55; R224s518 m12 25.35 / 4.42 / 0.95 / 6.90, m60
29.86 / 2.80 / 0.99 / 5.83. hrv60 gives the same pattern. s/volume at N = 60: R 5.36, Rref 5.34, R224s518 6.16
(+15 %).

Reading (two arms only; R336 / R518 pending): both changes trade the same way — lower EF error (|ΔEF| −0.5 to
−1.8 at N ≤ 24, p ≤ 3e-3) but lower PSNR (−0.15 to −0.47 dB) and equal-or-worse VTC NMAE (the whole-curve
volume error; significantly worse at N = 24 / 60). R224s518's 518² points cut N = 1 heart holes by half
(0.187 → 0.100) but lose 0.47 dB and 0.5 NMAE at N = 60. Neither is a clean win over R on the primary metric:
|ΔEF| improves, VTC NMAE does not. Caveat: R224s518 is its step-24k best.pt (§3).

**R336 vs R (full test, `temp/owned1/vote_full/tables_r3_3arms.log`; eval task 0 hit a transient mamba-lock
failure in run_seg and was re-run alone, job 64778610 → all 30 tasks scored).** Subject level (n = 180):

| N | PSNR | \|ΔEF\| | VTC NMAE | heart hole | R336 abs. af60 (PSNR / \|ΔEF\| / slope / NMAE) | R abs. af60 |
|---|---|---|---|---|---|---|
| 1 | +0.12 (108, 0.01) | **−3.07** (132, 4e-14) | **−1.43** (141, 3e-15) | −0.042 (142, 1e-17) | 22.70 / 9.58 / 0.73 / 8.68 | 22.60 / 12.52 / 0.91 / 10.34 |
| 6 | **+0.33** (126, 2e-11) | **−2.33** (131, 8e-13) | **−1.27** (139, 2e-14) | −0.006 (108, 2e-4) | 24.49 / 5.75 / 0.89 / 6.80 | 24.15 / 8.49 / 0.87 / 8.11 |
| 12 | **+0.23** (120, 5e-8) | **−0.94** (114, 2e-5) | **−0.77** (127, 1e-9) | n.s. | 25.82 / 4.19 / 0.92 / 5.91 | 25.58 / 5.22 / 0.92 / 6.80 |
| 24 | +0.08 (95, 0.05) | **−0.79** (114, 4e-4) | **−0.43** (114, 7e-5) | 0 | 28.13 / 3.24 / 0.92 / 5.21 | 28.04 / 4.09 / 0.91 / 5.76 |
| 60 | −0.12 (72, 8e-4) | **−0.95** (125, 2e-8) | **−0.37** (110, 9e-5) | 0 | 30.24 / 2.16 / 0.97 / 4.94 | 30.33 / 3.08 / 0.96 / 5.33 |

R336 is the first arm better than R on **both** primary metrics at **every** N (|ΔEF| −0.8 to −3.1, VTC NMAE
−0.4 to −1.4, all p ≤ 4e-4, bundle level the same), with fewer N = 1 heart holes and +0.1 to +0.3 dB PSNR at
N ≤ 24 (−0.12 dB at N = 60). At N = 60 its af60 |ΔEF| 2.16 / NMAE 4.94 beat the decode C2 reference row (2.29 /
5.17). Cost: s/volume 2.3–2.5× R (N = 60: 12.4 vs 5.4 s). Its init differs from R's (518 paper ckpt run at 336
vs CardioStitch 224), so "resolution" here means input res + that init, not res alone.

**R518 vs R and vs R336 (full test, all 30 tasks scored, `temp/owned1/vote_full/tables_r3_all.log`,
`tables_r3_R518vsR336.log`).** Subject level (n = 180; bundle level, n = 360, gives the same signs and
significance):

| N | R518−R PSNR | \|ΔEF\| | VTC NMAE | heart hole | R518−R336 PSNR | \|ΔEF\| | VTC NMAE | R518 abs. af60 (PSNR / \|ΔEF\| / slope / NMAE) |
|---|---|---|---|---|---|---|---|---|
| 1 | +0.27 (123, 2e-8) | **−4.25** (141, 2e-16) | **−1.96** (149, 2e-18) | −0.067 (161, 3e-26) | +0.16 (112, 2e-5) | **−1.20** (107, 3e-3) | **−0.52** (116, 3e-4) | 22.87 / 8.41 / 0.84 / 8.34 |
| 6 | **+0.57** (164, 3e-27) | **−2.44** (133, 4e-12) | **−1.38** (142, 2e-17) | −0.013 (119, 4e-12) | +0.25 (147, 4e-16) | −0.11 (n.s.) | −0.11 (n.s.) | 24.73 / 5.74 / 0.88 / 6.74 |
| 12 | **+0.53** (162, 7e-27) | **−1.15** (114, 2e-6) | **−0.98** (141, 5e-14) | −0.002 (69, 6e-3) | +0.30 (144, 5e-17) | −0.21 (107, 0.02) | −0.21 (107, 4e-3) | 26.12 / 3.88 / 0.93 / 5.67 |
| 24 | +0.28 (137, 6e-16) | **−0.67** (113, 7e-4) | **−0.63** (135, 3e-10) | 0 | +0.21 (139, 6e-15) | +0.12 (n.s.) | −0.20 (115, 2e-3) | 28.34 / 3.25 / 0.94 / 5.02 |
| 60 | −0.04 (n.s.) | **−0.75** (124, 7e-7) | **−0.58** (136, 4e-11) | 0 | +0.07 (107, 1e-3) | +0.21 (n.s.) | −0.21 (114, 8e-4) | 30.32 / 2.38 / 0.98 / 4.70 |

R518 beats R on |ΔEF| and VTC NMAE at every N, with larger margins than R336 at N ≤ 12. Against R336 its gain is
mostly VTC NMAE (−0.1 to −0.5, significant at N = 1, 12, 24, 60), N = 1 |ΔEF| and PSNR; |ΔEF| at N ≥ 6 is not
different. hrv60 gives the same pattern (N = 60: R518 2.47 / 4.65, R336 2.27 / 4.83, R 3.26 / 5.17). N = 1 heart
holes (af60): R 0.187, R336 0.144, R518 0.119, R224s518 0.100.

s/volume (mean over bundles, L40S):

| N | R | Rref | R224s518 | R336 | R518 |
|---|---|---|---|---|---|
| 1 | 0.11 | 0.11 | 0.12 | 0.26 | 0.69 |
| 12 | 0.98 | 0.97 | 1.20 | 2.44 | 6.41 |
| 60 | 5.36 | 5.34 | 6.16 | 12.38 | 34.18 |

R518 is 6.4× R and 2.8× R336 at N = 60, and the full-test eval took ~1 h per bundle (vs ~0.6 R336, ~0.35 R).
Training: R518 4 d 7 h (12.4 s/step, K capped by `--max-frames 160`).

The s/volume table is a mean over test subjects (D = 6–20, mostly ≤ 12). It grows ~linearly in D; at N = 60,
D = 15 the eval gives R 7.5, R336 18.1, R518 60.5 s. R518 jumps between D = 12 (35.5 s) and D = 13 (50.2 s),
consistent with the host offload switching on at D·N ≳ 750 (§3; not checked per subject).

### 4.1 Inference cost vs CardioStitch at 224 / 336 / 518 (2026-10-29)

`latent/time_res.py` (job 65016780, one idle L40S 46 GB, D = 15, synthetic inputs, bf16, no grad, init weights,
median of warm reps, **no splat**, stops at the first OOM). lf = latent-fusion trunk + vote DPT head (the compute
of R / R336 / R518); cs = CardioStitch (VGGT global attention + DPT point head; the 518 paper ckpt run at each
size). s/volume / peak GB:

| N | lf 224 | cs 224 | lf 336 | cs 336 | lf 518 | cs 518 |
|---|---|---|---|---|---|---|
| 1 | 0.14 / 4.1 | 0.11 / 4.1 | 0.36 / 4.7 | 0.28 / 4.8 | 1.01 / 6.2 | 0.93 / 6.4 |
| 4 | 0.44 / 4.3 | 0.59 / 4.6 | 1.18 / 5.2 | 1.80 / 5.8 | 3.18 / 7.5 | 6.19 / 9.0 |
| 8 | 0.86 / 4.9 | 1.50 / 5.6 | 2.24 / 6.4 | 4.71 / 8.1 | 6.17 / 10.3 | 19.1 / 14.4 |
| 16 | 1.69 / 5.5 | 3.98 / 7.7 | 4.42 / 7.8 | 14.2 / 12.7 | 12.2 / 13.5 | 66.1 / 25.3 |
| 30 | 3.17 / 6.8 | 10.5 / 11.3 | 8.21 / 11.0 | 43.1 / 20.8 | 22.9 / 20.7 | **OOM** |
| 60 | 6.32 / 9.9 | 35.0 / 19.0 | 16.5 / 18.2 | 164 / 38.0 | 58.3 / 28.2 | **OOM** |

- lf is ~linear in N; cs is super-linear (global attention over all D·N frames; doubling N at N ≥ 16 costs
  ×3–3.8 in time).
- At N = 60, lf is 5.5× faster at 224 and 10× at 336; cs at 518 runs out of memory from N = 30 (450 frames).
  lf at 518, N = 60 fits (28.2 GB at D = 15).
- At N = 1 cs is slightly faster (no latent write / read).
- Consistent with the eval: lf (no splat) is 6.3 / 16.5 / 58.3 s vs the eval's D = 15 s/volume (with splat)
  7.5 / 18.1 / 60.5 s. The eval's 34.2 s for R518 is the mean over smaller-D subjects, not a different cost.
- Per output volume = one target phase; a T-phase cine costs ×T (the reference frame changes per target, so the
  whole forward reruns).

### 4.2 Holes: definition and a cross-resolution caveat

Heart hole = fraction of heart-ROI voxels (`mask_heart_pad10` ∩ content) whose plain (unweighted) trilinear
coverage is < 0.5. A full splat of N frames gives coverage ≈ N·(S/256)² per voxel (S = splat res), so the fixed
0.5 threshold favours denser splats: at equal N, R336 has 1.7× and R518 4.1× R's coverage. Part of their N ≤ 6
hole advantage may be this density, not the model (not separated).

## 5. Verdict and next-round config

| change | EF (\|ΔEF\|) | VTC NMAE | holes | PSNR | cost | verdict |
|---|---|---|---|---|---|---|
| random reference plane (Rref) | better N ≤ 24 | equal / worse | equal | worse | = R | no |
| 518² splat at 224 input (R224s518) | better | worse at N = 24, 60 | fewer at N = 1 | worse | +15 % | no |
| 336 input + 518 init (R336) | better, all N | better, all N | fewer N ≤ 6 | +0.1–0.3 N ≤ 24 | 2.3× | **yes** |
| 518 input + 518 init (R518) | better, all N (≈ R336 at N ≥ 6) | best, all N | fewest N ≤ 6 | best | 6.4× | yes, costly |

**Next round: R336** (consecutive reference plane, `--img 336 --splat-res 336`, init 518 paper ckpt run at 336).
It delivers most of R518's EF/VTC gain at 36 % of the eval cost, and trains with the full K ~ U{2..12} (R518 needs
the K cap). Splat density alone is ruled out as the cause (R224s518).

**What this does NOT show (not run):**
- **Resolution vs init.** R336 / R518 change input res AND init together (518 paper ckpt vs CardioStitch 224). At
  init the 518 ckpt at 336 is not better on val (22.89 vs 23.01 dB, §2), but it may still carry a better trunk.
  Separating them needs a 224 arm initialized from the 518 ckpt (run at 224): ~20 h training (Rref at 224:
  19 h 57 m) + ~10 h full-test eval at throttle 15.
- **Training-seed variance.** One seed per arm. Margins at N ≤ 6 are large (R336 |ΔEF| −2.3 to −3.1 pp), at
  N = 24 / 60 smaller (−0.8 to −0.95 pp); seed spread of these vote arms is unmeasured (docs/133 found the paper
  model's EF to be a favourable draw). A second seed of R and R336 would bound it.

## 6. Repro (worktree root, svr env, compute node)

```bash
# train (one arm; ARM = Rref | R336 | R518 | R224s518)
unset ${!SLURM_@}; ARM=R336 OUT=temp/owned1/vote/R336_r3 sbatch -J vote_R336 --account=jjparkcv_owned1 \
  --partition=spgpu2 --export=ALL latent/vote_train.sh
# full-test eval (30 tasks; R518 also --time=4-00:00:00; throttle raised 5 -> 15 for R518 with
# scontrol update JobId=<id> ArrayTaskThrottle=15). Scored tasks are packed to ef_nifti.tar (§3).
unset ${!SLURM_@}; CKPT=temp/owned1/vote/R336_r3/best.pt OUT=temp/owned1/vote_full/R336 sbatch -J vfull_R336 \
  --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/vote_eval_full.sh
python -m latent.eval_vote_full merge --out temp/owned1/vote_full/R336
# tables (per_source now keys on --ref; default mode byte-identical to docs/138 tables.log)
python -m latent.vote_full_tables --r3 Rref,R224s518,R336,R518 --ref R > temp/owned1/vote_full/tables_r3_all.log
python -m latent.vote_full_tables --r3 R518 --ref R336 > temp/owned1/vote_full/tables_r3_R518vsR336.log
# figures -> figs/139/<arm>/ (logs temp/owned1/logs/figs139_<arm>.log)
E=temp/owned1/eval60_full
python -m latent.scripts.vote_figs --ckpt temp/owned1/vote/R336_r3/best.pt --out figs/139/R336 --allz \
  $E/acdc_af60/out/ACDC_patient102:0,30 $E/cmrx2023_hrv60/out/CMRx23_Test_P005:0,30 \
  $E/cmrx2025_af60/out/CMRx25_R1test_Center003_UIH_30T_umr880_P012:0,30 $E/mnms_hrv60/out/MNMs_A1K2P5:0,30
# tests (from the worktree root: test_episode_rref_real_data reads repo-relative data; 29 pass)
python -m pytest -q latent/test_splat_r3.py latent/test_splat_v0.py
# inference cost vs CardioStitch, §4.1 -> temp/owned1/timing_res/{lf,cs}{224,336,518}.json
unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/time_res.sh
# §7: pipeline figure, report, GIFs (no inference; GIFs read the saved ef_nifti.tar / MIITT tars)
python -m latent.scripts.pipeline_diagram     # figs/latent_vote_pipeline.png
python -m latent.scripts.report_html          # _html/latent_fusion_vote_report.html
python -m latent.scripts.gif_examples         # figs/gifs/ (skips existing GIFs)
```

Figures (`latent/scripts/vote_figs.py`, best.pt, gl1714 L40S, `figs/139/<arm>/`): all z at N = 60, targets t = 0
and 30, ACDC P102 af60, CMRx23 P005 hrv60, CMRx25 C003 P012 af60, MNMs A1K2P5 hrv60; rows GT / one frame / model /
|error| / coverage / top-frame provenance / top-frame share, + learned weight vs oracle score. `provenance()` now
resamples the frames to the head's splat_res as `run_vote` does (it crashed on R224s518). R reproduces docs/138
(P102 30.06 / 28.72). Heart-ROI PSNR (single-subject, illustrative only — the verdict is the full-test table):

| arm | P102 t0 / t30 | P005 | C003 P012 | A1K2P5 |
|---|---|---|---|---|
| R | 30.06 / 28.72 | 33.69 / 29.97 | 31.10 / 32.61 | 30.19 / 29.41 |
| Rref | 28.53 / 28.91 | 34.57 / 30.18 | 30.25 / 34.01 | 30.32 / 28.66 |
| R224s518 | 27.88 / 26.56 | 33.28 / 30.26 | 30.35 / 34.01 | 28.92 / 28.20 |
| R336 | 27.71 / 27.18 | 33.30 / 30.27 | 30.78 / 33.45 | 29.07 / 28.43 |
| R518 | 27.85 / 27.19 | 33.79 / 30.61 | 30.95 / 32.98 | 29.15 / 28.66 |

R518 P005 t30 (10 planes) inspected: all planes sharp, no holes; the reference plane takes mostly one frame
(top-frame share high), other planes blend many frames (share low); largest error on the basal z9.

R224s518 at 518² points has coverage > 2 everywhere (≈ 4× the point density), so the coverage row saturates; its
P102 z7 (basal) has the largest error, with a fragmented provenance there.

## 7. Report, pipeline figure, example GIFs (2026-10-29)

- **Report:** `_html/latent_fusion_vote_report.html` (self-contained, `latent/scripts/report_html.py`): what changed
  from CardioStitch, training vs test data, pipeline, N sweep (R only), resolution (R / R336 / R518 only; Rref,
  R224s518 and C2 left out), ablations, MIITT. Curves are means over the 360 test bundles (af60 + hrv60 pooled)
  with a ±1 SD band across bundles; arm differences are paired (Wilcoxon), so overlapping bands do not mean
  "no difference".
- **Pipeline figure:** `figs/latent_vote_pipeline.png` (`latent/scripts/pipeline_diagram.py`): one reference frame
  (★), block cycle ① frame attention → ② write → ③ 3D self-attention → ④ read → next block, DPT head outputs Δ and
  the confidence c, splat weight = softmax(c) over each plane's frames per pixel.
- **GIFs:** `figs/gifs/` (`latent/scripts/gif_examples.py`, reads the saved heart-masked eval volumes, no
  inference). Arm R (224).
  - `test_hrv60_<subject>.gif` × 10 (2 per source, rng 0): rows GT / N = 1 / N = 60, 4 planes incl. the
    reference plane, all 60 targets.
  - MIITT: see docs/142 §3.5.
  - Volumes are heart-ROI masked, as scored (docs/98 §5 crop-everyone protocol).
