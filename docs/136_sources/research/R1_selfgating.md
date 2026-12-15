# R1 — Retrospective self-gating from image content: literature → our gater

Scope: real-time (RT) / free-breathing CMR, image-derived cardiac + respiratory signals, cross-slice phase alignment, AF, short windows. "Read" = I opened the paper or its full abstract; "abstract" = numbers come from search snippets only.

## 1. Key papers

| Paper | Signal | Accuracy vs reference | Failure modes | Code |
|---|---|---|---|---|
| Kellman 2009, [RT→retro cine](https://pmc.ncbi.nlm.nih.gov/articles/PMC4137913/) (read) | **image-based resp navigator** = non-rigid registration of each RT frame to an end-expiration reference; cardiac phase from **ECG** | single-slice EF 46.1 vs 45.9 % (gated), IQ 4.2 vs 4.4, n=10; 25 % navigator acceptance window | 60 s/slice needed; arrhythmia = simple rejection only | — |
| Feng 2016, [XD-GRASP](https://pmc.ncbi.nlm.nih.gov/articles/PMC4583338) (abstract) | golden-angle k-centre → sort data into extra resp/cardiac dimensions, CS recon | qualitative gains | k-space method; needs long scans | reported on author site (unverified) |
| Di Sopra 2019, [5D self-gated](https://cibm.ch/publications/an-automated-approach-to-fully-self-gated-free-running-cardiac-and-respiratory-motion-resolved-5d-whole-heart-mri/) (abstract) | k0 / ICA / **PCA** of SI projections | trigger deviation vs ECG: PCA **17.4±6.1 ms**, ICA 19.8, k0 26.0 | healthy n=12; period filters assume regular rhythm | Free-running framework |
| Rosenzweig 2020, [SSA-FARY](https://ar5iv.labs.arxiv.org/html/1812.09057) (read) | time-delay (Hankel) PCA of AC data; cardiac phase = angle in the quadrature EOF pair | trigger SD vs ECG **14.7–34 ms** (7 vol.); LV area ED err 1–13 %, ES 4–23 % | window ~3 s; erratic breathing, arrhythmia, yawning → insufficient; components picked by eye | [mrirecon/SSA-FARY](https://github.com/mrirecon/SSA-FARY) + BART |
| Usman 2015, [Manifold ECG-free cine](https://repositorio.uc.cl/dspace/items/ebd6d523-2bfb-4d4f-9a52-96669363c053/full) (abstract) | **Laplacian eigenmaps on low-res image series**; 2nd/3rd eigenvectors ≈ cardiac / resp ([discussed here](https://arxiv.org/pdf/1802.08909)) | feasibility, 5 vol. | eigenvector ↔ motion assignment is heuristic | — |
| Usman/Baumgartner [SGA, ISMRM 2014](https://archive.ismrm.org/2014/4359.html); Chen 2017 [manifold alignment, TMI](https://eprints.nottingham.ac.uk/41803) (abstract) | per-slice (or per-angle-group) manifolds **aligned into one common embedding** → cross-slice consistent gating | sharper than k-centre gating (stat. sig.) | needs inter-slice similarity, i.e. overlap/neighbouring content | — |
| Zou & Jacob 2021, [variational manifold, multislice](https://arxiv.org/abs/2111.10889) (abstract) | per-slice/frame latent vectors learned jointly with a generator from k-t data; shared generator aligns slices | qualitative | subject-specific optimisation (slow) | not found |
| van Amerom 2019, [fetal 4D RT](https://arxiv.org/abs/1812.02249) (read full text) | per-slice HR = peak of temporal FFT ("x-f") over heart ROI (MAD outlier rejection, interpolate HR from neighbours); **cross-slice sync = one cyclic Fourier time shift per slice maximising overlap-weighted similarity of per-slice cines** | sim: cross-slice sync error **< 5 % of cycle** | constant HR per slice (no beat-to-beat variation); needs spatially overlapping slices (multi-orientation) — SAX-only stacks break it (our docs/34) | [mriphysics/fetal_cmr_4d](https://github.com/mriphysics/fetal_cmr_4d) (in `baselines/`) |
| Åkesson 2025 (Clin Physiol Funct Imaging; summarised in our docs/35) | per-slice **LV blood-pool area** from CNN seg: ED = area max, ES = min between EDs | RT SAX, per slice | fails at base/apex (no LV cavity) | none |
| Hoppe 2021, [DL ECG-free navigation, TMI](https://cris.fau.de/publications/256945542) (abstract) | CNN classifier on repeated 1D SI projections predicts R-wave times; **supervised with ECG** | **>98 %** R-wave accuracy on unseen subjects | needs ECG labels for training; projections not images | not found |
| [Self-supervised phase via registration](https://arxiv.org/abs/2510.05819) 2025 (abstract) | dense DIR fields → 1D global contraction descriptor → rule-based keyframes; **no labels** | cyclic frame error < 1.31 frames SAX (M&Ms-2, M&Ms, ACDC) | gated cine, whole-cycle sequences | [Cardio-AI/cmr-multi-view-phase-detection](https://github.com/Cardio-AI/cmr-multi-view-phase-detection) |
| AF: [DRACO](https://pmc.ncbi.nlm.nih.gov/articles/PMC13466586/) 2026; [RR-resolved 5D flow](https://onlinelibrary.wiley.com/doi/10.1002/mrm.28642) 2021 (abstracts) | DRACO: data-driven **clustering** of self-gating data instead of period filters; 5D flow: self-gating → RR-length tag per line → bin by RR length (4 bins) | DRACO IQ > RT cine in AF | authors state PCA/band-pass self-gating fails in AF (no stable frequency) | — |

Contrastive / SSL learned *phase embeddings* for RT cine: I found **no** paper (searched twice). Learned image-based phase is either ECG-supervised (Hoppe; also [angiography, 97.6 % acc.](https://arxiv.org/abs/1811.02797)) or registration-derived (Cardio-AI).

## 2. What the literature agrees on

1. **Every working self-gater uses the time series, not independent frames.** PCA/SSA/x-f/manifold methods all exploit periodicity and temporal ordering. Our docs/130 selector scores frames *independently* and ignores acquisition order (docs/130 §1; docs/129 §5 leaves order use open). This is the biggest gap between us and the field.
2. **Periodic signals give period + relative phase, not an absolute landmark.** Absolute phase needs an anatomical anchor (LV area → ED; docs/35) or, for us, **the reference frame**.
3. **Respiration from images = registration to an end-expiration reference** (Kellman) or the slow eigenvector of the series (Usman). End-expiration is the longest-dwell state = the mode of the resp signal.
4. **Accuracy achieved:** trigger jitter 15–34 ms (≈2–4 % of an 800 ms RR); cross-slice sync < 5 % of cycle (van Amerom, sim). Our own classical gater on rolled gated data (docs/105): 94 % of slices within one frame, median cross-slice ED scatter 13.9° (≈4 % cycle); real MIITT RT pilot 15.6°.
5. **AF breaks period-based methods** (fixed-band filters, constant-HR x-f). Survivors: beat-by-beat landmarks (LV-area ED per beat), clustering/nearest-neighbour by image similarity, RR-resolved bins.
6. **Short windows are the weak spot.** SSA-FARY needs ~3 s windows over tens of seconds; Kellman used 60 s; x-f over 5 beats has ~12 bpm frequency resolution. Under one breath, resp signals have one cycle and no reliable mode.

## 3. Takeaways for our gater

**A. Signal / architecture: hybrid "within-plane track + cross-plane offset".**
- *Within plane (per subject, test-time, no learning):* build a temporal phase track from the frame series — LV-area curve from nnU-Net (already used in docs/105) plus a time-delay PCA / Laplacian-eigenmap embedding of the heart-ROI crop. Detect each beat's ED (area max) and assign phase per beat as fraction of that beat's R-R (or, better under AF, by nearest-neighbour similarity within the plane's own beats). Respiratory: per-plane slow component; rest = the mode (longest dwell), cross-checked by registration of each frame to the plane's median rest frame.
- *Across planes (the hard part, learned):* the reference frame only fixes the phase at the mid plane. Instead of matching each frame independently to the reference (the selector's mode, phase error 1.26–1.54 bins test), estimate **one phase offset per plane**: align the plane's whole track to the reference's phase embedding, pooling over all 60 frames. One scalar from 60 frames is far less noisy than 60 independent picks. LV-area ED anchoring already does this implicitly (every plane's ED = θ=0); the learned embedding only needs to resolve the target phase relative to ED and handle base/apex planes where LV area fails (propagate the offset from neighbouring planes, as van Amerom interpolates HR).
- Repo evidence: classical gating on our data ~4 % cycle; learned selector ~10–13 % (1.26–1.54/12 bins). **Different tasks** (rolled gated cine vs af60/hrv60 streams) — suggestive, not head-to-head (§4).

**B. Can it be learned in sim and transferred?**
- The classical within-plane track has **no domain gap**: it is per-subject and label-free, and it runs on MIITT/OCMR RT unchanged. Prefer it for the parts it does well (period, ED anchor, rest mode).
- The cross-plane embedding can be supervised in sim for free (true phase labels). The SSL alternative is time-contrastive learning: positives = frames one R-R apart in the same plane; negatives = half a cycle apart. It needs only ordering + a period estimate, so it can also be **fine-tuned self-supervised on real RT data**. That is the transfer path; no paper does exactly this (gap).
- Sim caveat: sim frames are exact gated-phase samples without RT artifacts or lower resolution. Real check = MIITT (paired gated + RT). Unchecked: whether MIITT/OCMR RT carry ECG (if so, it is the ground truth to score against).

**C. Cross-plane alignment with the reference frame.** Precedents: van Amerom's cyclic time shift per slice (needs overlap; fails for SAX-only), manifold alignment of per-slice embeddings (Baumgartner/Chen), shared-generator latents (Zou & Jacob). For us: the reference anchors plane z_mid; adjacent SAX planes share LV contraction timing (same heartbeat physiology). So chain offsets mid → base/apex with a smoothness prior over z, weighted by per-plane confidence (peak height, as in van Amerom's MAD rejection).

**D. AF.** Our target is *defined by image content* (the reference), so similarity-based phase (nearest neighbour to the reference's appearance, per beat) is the right notion under AF, not fraction-of-mean-RR. Do not use x-f / band-pass periodicity as the primary signal in af60; use it only as a prior for hrv60. Beat-wise LV-area ED detection is AF-robust and should define the beats.

**E. Short windows (N ≤ 12, < 1 breath).** The literature has no answer: every method needs several beats and breaths. Here, gate on cardiac phase only, weight frames by resp similarity to the reference/plane median, and flag the plane (coverage grade) for fallback synthesis. This agrees with CONVERGED.md's "never generate silently".

**F. Accuracy target.**
- Cardiac: the 12-bin grid is ~8 % of cycle per bin. Classical self-gating reaches 2–5 %, so a target of **≤0.5 bin (~4 %) mean phase error** is realistic and matches the literature. The current selector is at ~1.3–1.5 bins.
- Respiration: picking a breathed frame costs ~5.6 dB. The oracle scores |dz| on a 2 mm scale; writer-found anchors reach |dz| 0.44 mm vs the selector's 5.53 mm (docs/134). So a **rest classifier precise to ~1–2 mm through-plane** is needed. Whether that fully recovers the 31.46 vs 30.47 dB gap is unmeasured. Proposed measurement: PSNR vs injected |dz| error and vs injected phase error (in bins) on the oracle pick, to turn these targets into dB.
- Kellman's 25 % window still matched gated EF, so the rest gate can favour precision over recall (~43 % of frames are rest at N=60).

## 4. First experiment (no training)
40 af60/hrv60 bundles: classical gate vs docs/130 selector vs oracle → phase error, rest |dz|, PSNR after the same no-model splat, split af/hrv and base/mid/apex.
