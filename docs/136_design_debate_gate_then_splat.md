# 136 — Design debate + literature sweep: gate, then write real pixels

> **⚠️ INVALID RECOMMENDATION (user, 2026-10-16).** The debate brief omitted the project's core premise: the method
> is GATING-FREE (the model knows only z + the target-phase reference; no phase/breathing labels, no self-gating —
> self-gating is what the classical baselines do). The agents therefore converged on explicit gating + splat, which
> is essentially the existing multi-frame writer (docs/134, selector + softmax splat) plus provenance maps — not a
> new direction. §4 and the gating parts of the TL;DR are void. Still usable: compression = speed only (R3);
> no phase-warp branch (R6); score frames by their difference to a guide, learned end-to-end (R4); trust/evidence
> package (R5); paired real-time data Zenodo 10117943 + EF targets (R7). Gating-free alternative to evaluate:
> latent-fusion trunk reads all frames → head outputs per-plane softmax weights over REAL frames + bounded explicit
> motion → splat, with a flagged residual (debater C's "decode-to-blend").

> **TL;DR & takeaway (original, superseded where it recommends gating)** (2026-10-16; 5-agent debate × 2 rounds + 7 literature agents; nothing trained or run on GPU
> except a CPU analysis of saved test volumes by one debater, NOT independently re-checked)
> - **Recommended direction: "gate, then write real pixels".** Per target phase, pick/weight the frames of each plane
>   that show the right cardiac phase at rest breathing (GATING), then backward-gather their real pixels on the
>   native 256 grid with a bounded explicit motion (rigid breathing offset + small residual) (WRITING). Generation
>   (the latent-fusion decode) survives only as a flagged fallback and as the reference ("guide") that frames are
>   checked against. Every output voxel carries provenance (which frames, weights) and a real-pixel fraction.
> - **Why:** (1) real pixels have the higher ceiling — no-model splat of correct frames 36–39 dB vs the decoder's
>   own GT-autoencode ceiling 34.6; (2) the writer (explicit softmax splat, 30.47 dB) already beats latent decoding
>   (29.1–29.7) on PSNR, mostly in high frequencies (reported: +2.2 dB HF vs +0.5 dB LF); (3) EF does not separate
>   them (reported: 3.15 vs 3.97 pp, p = 0.29); (4) trust: cardiac journals judge EF agreement on real paired data
>   plus visible provenance/data-consistency, and a generative fallback is acceptable only if flagged.
> - **ZPressor-style compression: speed tool, not quality.** Literature: compression only improved quality where the
>   base model DEGRADED with N; ours improves with N (+4 dB, 20/20). Its advocate withdrew "compress then run the big
>   trunk". Surviving form: encode every frame once per scan, gate to a few frames, cheap per-target gather.
> - **Warping wrong-phase frames to the target phase: no.** Through-plane motion ED→ES is ~13 mm at the base (≈ one
>   slice pitch), so the right cross-section is not in the frame; our oracle-transport probe gained ≤ 1.4 dB and
>   collapsed at ES. Keep only a small capped warp between nearest-phase real frames.
> - **"Which information to splat" (the user's question) — answer from burst-SR / HDR / SVR:** never label frames;
>   score each frame by its DIFFERENCE to a trusted reference (low-pass guide), normalised by local statistics,
>   learned only from the reconstruction loss; then sparse weights (entmax/top-k) × robustness mask × through-plane
>   PSF. Learned scores that see a frame alone do not converge — exactly the writer's failure (it uses good
>   candidates, +2.01 dB, but cannot find them, −0.39 dB).
> - **Gating is the bottleneck, and acquisition ORDER is the missing signal.** Every working self-gating method
>   treats a plane's frames as a time series (15–34 ms vs ECG, ~2–4 % of the cycle; our docs/105 classical gater
>   ~4 %); our selector scores frames independently (~10–13 % phase error; different tasks, suggestive only).
>   **Using frame order is a contract decision for the user** (order ≠ phase; it is free acquisition metadata).
> - **Real arbiter:** the sim flatters picking (a right-phase rest frame IS the GT slice). Public paired real-time
>   + gated SAX set: **Göttingen/Graz, Zenodo 10117943** (Schilling et al. Sci Rep 2024; 15 volunteers, 120–150
>   frames/slice, expert ED/ES on both). MIITT leaks (its gated arm is in training). Clinical bar (RT vs breath-hold
>   literature): EF bias ≤ 2 pp, MAE ≤ 3 pp, LoA within ±7 pp.
> - **Decisive next experiment (no training):** on the 40 af60/hrv60 test bundles, untrained gate-then-splat
>   (existing selector/writer scores → no-model native backward gather) vs writer vs latent fusion vs oracle pick, at
>   N = 12 and 60, PSNR split low/high frequency, EF slope, per cohort.

## 1. Inputs to the debate

Shared brief (problem, info contract, every model's measured numbers, the three papers, the user's two ideas):
`docs/136_sources/debate/BRIEF.md`; outcome note `docs/136_sources/debate/CONVERGED.md`. Papers read: GaLA-SVR (feed-forward SVR, PSF-aware
backward FEATURE aggregation, beats forward-lifting by ~1.7 dB), ZPressor (anchor/support cross-attention
compression; gains grow with N because the base degrades), Fus3D (learned 3D embeddings cross-attend VGGT
features at 4 depths → conv decoder — essentially our E1 head). User lead: arXiv 2604.02870 (backward token
warping beats forward pixel warping; tangential).

Key measured facts carried into the debate (sources: docs/134, docs/135, docs/44):
| quantity | value |
|---|---|
| writer (explicit splat, selector top-16) af60/hrv60 pooled | 30.47 dB, EF MAE 3.97 |
| latent fusion all frames (rand 224 / seq 224) | 29.70/29.64, 29.07/29.17 dB; EF 3.4/3.2, 2.8/3.5 |
| oracle one-frame pick | 31.46 dB |
| no-model splat of correct frames (top-4 / native 256) | 37.38 / 39.2 dB |
| frozen CardioStitch on breathing-free frames | 32.1 dB |
| writer with oracle anchors | 33.22 dB |
| latent-fusion decoder GT-autoencode ceiling | 34.6 dB |
| breathing cost with the right phase | ~5.6 dB (content loss, not placement) |

## 2. Debate (5 agents, 2 rounds; papers in `docs/136_sources/debate/r{1,2}_*.md`)

Round 1 positions: A compress-first (ZPressor anchors → full trunk → splat); B explicit splat only ("GateSplat":
phase/rest heads, entmax, provenance); C keep latent decode + safeguards; D physics hybrid (forward model
y_i = D B W_i(V), PSF, residual trust map); E red team (task = gating + writing; GateSplat; template+deformation
and test-time optimisation judged fallback-only).

Round 2: A withdrew compress-then-trunk; D dropped the deformable phase warp; C conceded real-pixel output and
kept latent fusion as frame scorer + flagged filler. Remaining disagreements:
- **Short windows (N ≤ 12, < 1 breath):** latent fusion beats the best in-window real frame by ~3.1 dB
  (25.42 vs 22.29 at N=6; 26.36 vs 23.13 at N=12) — no rest frame exists, synthesis may be unavoidable there.
  At N=60 the best single real frame/plane reaches 37.55 dB.
- **Per cohort (reported by C via a scratchpad CPU script, not kept; unverified):** latent fusion loses −2.7 to −3.0 dB to the writer on
  CMRx2024 (absent from the 30-subject val set), wins low-frequency anatomy on M&Ms (+1.0–1.5), ties ACDC/CMRx2025.
- **The trunk/Δ head loses dB on correct frames** (no-model 36–39 vs model 32–33): writing should not go through
  the full learned Δ.

## 3. Literature sweep (7 agents; reports in `docs/136_sources/research/R{1..7}_*.md`)

| # | topic | takeaway for us |
|---|---|---|
| R1 | self-gating | classical time-series gating ~2–4 % of cycle; all use frame ORDER; no published self-supervised phase embedding for RT cine; AF breaks constant-HR methods, beat-by-beat ED detection survives; nothing works < 1 breath. Gater: per-plane time-series phase (LV-area ED + time-delay PCA) + learned one-offset-per-plane alignment anchored to the reference. |
| R2 | cardiac SVR | working cardiac 4D SVR = rigid per slice + phase binning + Gaussian PSF (FWHM = thickness) + two-level EM outlier rejection (pixel × frame) against a simulated slice; deformable inter-phase motion only in small PoCs. PSF weight at 8 mm thickness: 0.34 at 5 mm offset, ≤ 0.013 at 10–12 mm → PSF doubles as a breathing gate; neighbour planes add ~nothing at our pitch. Trust via leave-out prediction, frames-included fraction, EF vs breath-hold. |
| R3 | many-view compression | compression helps quality only when the base degrades with N (ZPressor, FastVGGT); Fast3R/LVSM improve with N. Cache per-frame tokens once per scan; gate by reference-vs-frame feature similarity + coverage term; never compress slot 0 (FastVGGT's largest ablation effect). |
| R4 | blending real pixels | rejection = difference to a trusted reference, locally normalised, learned from recon loss only (softmax splatting needed the warp error as input; Deep Burst SR +0.68 dB from feeding the difference). Borrow Google handheld-SR robustness mask R = clamp(s·exp(−d²/σ²) − t) + min-filter vs a low-pass guide; weights = gate × R × PSF; fallback V = (Σwx + λV_dec)/(Σw + λ) with per-voxel real-pixel fraction; decaying per-candidate loss. Blending beats regression by ~0.4–0.5 dB PSNR in the literature, more perceptually. Risk: a mean-biased guide rejects correct ES frames. |
| R5 | trust / hallucination | hallucinations pass SSIM 0.94–0.96 (fastMRI 2020); FDA clearance bar is low (Deep Resolve 510(k): no clinical tests), but cardiac journals reject on EF bias (Sonic DL 12× rejected for ~6 % EF bias). Evidence package: paired real data + Bland-Altman/ICC/EF slope; provenance map; data-consistency residual with fault injection; lesion insertion/removal; conformal EF intervals; blinded reader study. Flagged generative fallback acceptable if usage reported and excluded from / shown not to change EF. |
| R6 | 4D motion models | oracle-transport probe already tested template+deformation (≤ 1.4 dB, collapses at ES); ED→ES through-plane motion ~12.8 mm base / 6.9 mm mid (tagged MRI); SAX-only barely constrains z (MulViMotion, DeepMesh add LAX). Use motion as structure only (consistency, VTC smoothing, flagged fill); capped nearest-phase warp; optional per-subject 4D fit for data consistency; LAX is the biggest lever (acquisition/contract decision). |
| R7 | real-time data / EF targets | paired public set Zenodo 10117943 (above); OCMR / Göttingen radial: no paired gated; MIITT leaks. RT vs breath-hold cine: EF bias ~−1.5 pp (n=202), arrhythmia −3.7 pp, LoA ~±6–7 pp; inter-observer ~3 pp. Protocol: Bland-Altman + CI, ICC, ±3 pp equivalence, EF 35/50 % agreement, AF scored per beat; n=15 estimates agreement only, interchangeability needs n ≥ 40–60. |

All agent-reported numbers are as quoted from papers by the agents; unverified ones are marked in their reports.

## 4. Recommended design (to be falsified before building)

1. **Encode once per scan:** frozen DINO (or latent-fusion trunk) tokens for all N·D frames.
2. **Gate (once per subject, reference-anchored):** per-plane time-series phase + rest score + rigid offset per
   frame (if frame order is allowed; else learned from images alone, weaker); one phase offset per plane aligned to
   the reference. Sparse weights (entmax/top-k).
3. **Check:** robustness mask per frame vs a low-pass guide (latent-fusion decode or per-plane median of the top-k),
   two-level (pixel × frame) as in classical SVR.
4. **Write:** backward gather of real pixels on the native 256 grid, weights = gate × R × through-plane PSF,
   bounded rigid breathing offset + small residual; no full learned Δ head on the writing path.
5. **Fallback + provenance:** decode blended in with weight λ only where Σw is small; outputs per-voxel real-pixel
   fraction, provenance (frame ids/weights), forward-residual (data-consistency) map, gating trace.
6. **Validate:** sim (40 af60/hrv60 bundles, per cohort) then real paired Zenodo 10117943 with the R7 protocol.

## 5. Decisions needed from the user

1. Allow acquisition ORDER of frames within a plane as an input (not phase)? Biggest gating lever per R1.
2. Download Zenodo 10117943 (9.1 GB) as the real paired test set?
3. Run the no-training decisive experiment (§TL;DR) before any new training?
4. LAX views (acquisition change) — out of scope unless the user decides otherwise.
