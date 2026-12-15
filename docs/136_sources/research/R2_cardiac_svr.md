# R2 — Motion-corrected cardiac reconstruction from 2D slices (classical + learned SVR)

Evidence levels: **[read]** = I read the methods text; **[abs]** = abstract or summary only.

## 1. Method table

| Method | Inputs | Motion model | Frame weighting / rejection | Output | Validation | Runtime / code |
|---|---|---|---|---|---|---|
| **Kuklisova-Murgasova 2012** ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4067058/)); **Kainz 2015** GPU version ([PDF](https://cronfa.swan.ac.uk/Record/cronfa52239/Download/52239__15444__5f349e31040445e49955f1228b44f41a.pdf)) [read Kainz] | ≥3 orthogonal stacks (fetal brain) | rigid per slice; slice registered to the current SR volume (NCC) | Each pixel's residual vs. a *simulated slice* (forward model of the current estimate) goes into an EM mixture: **zero-mean Gaussian inlier vs. uniform outlier** → per-pixel inlier posterior p. The per-slice mean of p goes into a second EM → slice weight q. Final weight = p·q. Bias field and scale are refit each iteration. "Complete outlier removal" | SR volume (a model estimate, regularised by edge-preserving diffusion) | phantoms, fetal | minutes; Kainz >30× faster than CPU; SVRTK |
| **van Amerom 2019** fetal whole-heart 4D ([arXiv/ar5iv](https://ar5iv.labs.arxiv.org/html/1812.02249), [MRM](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6617816/)) [read] | 3–6 multi-planar stacks of **real-time** bSSFP, 2×2×6 mm, 96 frames/slice, 72 ms | **rigid**, 3 levels: stack→stack, slice→volume, then **frame→volume** on dynamic frames | **Image-derived self-gating**: heart rate per slice from the peak of the temporal Fourier spectrum in a heart ROI (MAD-based rejection, interpolated from neighbouring slices). Cross-slice phase alignment uses a cyclic Fourier shift that maximises correlation in overlapping regions (greedy). Frames enter the reconstruction through a **Gaussian spatial PSF × sinc temporal PSF** into 25 phase bins. Robust EM per voxel and **per frame** (product of the two). Constant HR per slice (no beat-to-beat variation) | 1.25 mm iso × 25 phases | MRXCAT phantom: TRE 1.34 mm, sync error <5% of the cycle. 20 fetuses: 3-reader 5-point scores, 7 compared with ultrasound. 2/11 cases needed manual slice exclusion | runtime not reported (SPARC measured 49±14 min); [code](https://github.com/mriphysics/fetal_cmr_4d) |
| **SPARC (Boutillon…Deprez 2026)** ([arXiv](https://arxiv.org/abs/2608.18616)) [read] | 4–16 Doppler-US-gated stacks, T=20 | **rigid, one transform per slice shared by all frames** (deformable explicitly excluded for cost); NMI | EM voxel × slice weights w = q_k·p; Charbonnier regulariser; **no temporal PSF** (frames are already gated) | 1 mm iso × 20 | **Leave-stack-out** NCC 0.91 / NRMSE 0.11 vs. van Amerom 0.89 / 0.13. Data-consistency NCC 0.96. **Frames included: 78% vs. 55%**. 121 clinical cases, 82.6% fully automatic | 4.8 min vs. 49 min CPU; [svr-lite](https://github.com/baby-MedIA/svr-lite), Docker |
| **Roy 2017** fetal radial CS cine ([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5357808/)) [abs] | golden-angle radial, metric-optimised gating | in-plane rigid correction | **through-plane-moved data discarded** (hard rejection) | 2D cine | 7 fetuses | — |
| **Uus DSVR** fetal body ([arXiv](https://arxiv.org/abs/1906.08827)) [abs] | multi-stack | **hierarchical deformable** SVR | structure-based outlier rejection | static 3D | 20 sim + 100 qualitative | SVRTK |
| **Odille 2015** adult 3D cine ([HAL](https://hal.univ-lorraine.fr/hal-01737189)) [abs; full text blocked] | free-breathing 2D bSSFP stacks in SAX + 2 LAX | **nonrigid** cardiac + respiratory (GRICS family) per stack, then SR across 3 orientations | — (not verified) | isotropic 3D cine | 8 volunteers + 10 dyspnoeic patients; sharpness | — |
| **Jantsch 2012** ([OASIcs](https://drops.dagstuhl.de/entities/document/10.4230/OASIcs.ICCSW.2012.69)) [abs] | free-breathing real-time 2D stacks | cyclic **4D B-spline FFD** (cardiac) + 1D affine respiratory model | — | 4D beating heart | "initial results" | — |
| **Tian/Nayak ISMRM 2025 #0364** ([abs](https://archive.ismrm.org/2025/0364.html)) [abs] | RT spiral bSSFP + **ECG**, 4 orientations | SVR (details not public) | — | 1 mm³ × 25 phases | **EF vs. breath-held cine r=0.99**, including arrhythmia patients | scan 8:47 |
| **Chen Z. 2024** SAX MC+SR ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11144076/)) [read] | SAX **segmentations** | in-plane xy shift per slice (learned) | — | z ×5 (10→2 mm) via EDSR, i.e. **generated** | sim misalignment 3.33→1.36 mm; Sunnybrook Dice vs. LAX 0.945 | [code](https://github.com/zhennongchen/CMR_MC_SR_End2End) |
| **SVoRT** ([arXiv](https://arxiv.org/abs/2206.10802)), **FC-SVR** ([CVPR'24](https://openaccess.thecvf.com/content/CVPR2024/html/Young_Fully_Convolutional_Slice-to-Volume_Reconstruction_for_Single-Stack_MRI_CVPR_2024_paper.html)), **SVRMamba** | brain stacks | rigid (learned) | none explicit; intensity splat → CNN/CG refine | model volume | sim brain PSNR (GaLA Tab. 1: 23.6–26.9 dB) | 0.05–1.3 s/subject (GaLA Tab. 2) |
| **NeSVoR** ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10287191/)) [read] | stacks | rigid per slice (axis-angle), optionally SVoRT-initialised | **learned heteroscedastic noise: pixel variance (network) + slice variance (learned scalar)**; Gaussian NLL, so precision = weight; variance maps shown as uncertainty | INR volume | brain/fetal sim + clinical | 2–6 min (2–10× faster than SVRTK); [code](https://github.com/daviddmc/NeSVoR) |
| **Gaussian SVR** (Dannecker, [arXiv 2512.11624](https://arxiv.org/abs/2512.11624)); GaussianSVR, M-Gaussian [abs] | stacks | rigid | (not stated) | 3DGS volume; **analytic PSF = Σ_HR + Σ_PSF** | fetal/neonatal | <30 s |
| **GaLA-SVR** (scratchpad text) [read] | 3 orthogonal stacks | dense patch canonical coordinates + planar Kabsch (rigid) | **through-plane PSF weight exp(−d²/2σ_z²), σ_z = FWHM/2.355, top-K slices per stack**, applied to *features* | 3D Gaussians (generated) | brain sim, PSNR +1.9–2.5 dB vs. best baseline | 0.1–0.3 s |

## 2. What the field converges on

1. **Cardiac motion is handled by binning, not by deformation.** Every working cardiac 4D SVR (van Amerom, SPARC, Tian) is **rigid per slice or per frame, plus a temporal assignment** of frames to phase bins. Deformable cardiac motion models (Jantsch FFD, Odille GRICS) exist only in adult proof-of-concept work, with small cohorts. SPARC drops even per-frame rigid motion and reports more frames included (78% vs. 55%) and 10× speed.
2. **Weighting = residual against a forward-simulated estimate.** The canonical scheme is EM with a Gaussian inlier and a uniform outlier, at pixel and slice/frame level, combined multiplicatively. Weights reach ≈0, so wrong data is removed rather than averaged in. NeSVoR is the learned equivalent: predicted per-pixel plus per-slice variance, trained with NLL.
3. **PSF:** Gaussian slice profile with FWHM = slice thickness (Kuklisova). In-plane is roughly a Gaussian or windowed sinc. Temporal PSF is a sinc over phase bins in van Amerom, and none when the data are pre-gated (SPARC).
4. **z super-resolution from real data requires multiple orientations** (SAX + LAX stacks: Odille, van Amerom, Tian). SAX-only z-SR (Chen 2024, ×5) is a learned prior, i.e. generated.
5. **Trust is proven by** leave-stack-out prediction and a data-consistency residual (SPARC), the fraction of included frames (SPARC), phantoms with known motion (van Amerom), blinded expert scoring against ultrasound (van Amerom), clinical EF agreement (Tian r=0.99), and uncertainty/variance maps (NeSVoR). None of them proves trust by PSNR against a generated "GT".

## 3. Takeaways for "gate → backward-gather real pixels + provenance"

**(a) Weighting scheme to borrow: a two-level robust EM on residuals, wrapped around the learned gate.**
- The learned gate provides the *prior* inlier probability per frame (phase match × rest score).
- A non-learned EM step then computes, per frame f and pixel x, the residual r = I_f(x+u_f) − Ŷ(x), where Ŷ is the current estimate at that plane. Ŷ can be the gated weighted median of the top-k, or the latent-fusion decode used **only as a reference, never written**.
- Pixel posterior: p = N(r;0,σ²)·c / (N(r;0,σ²)·c + m(1−c)).
- Frame weight q = second EM over the per-frame mean of p.
- Gather weight ∝ gate · p · q · PSF.

This is exactly Kuklisova/Kainz/SPARC, it is deterministic and auditable, and it zeroes ghosts from wrong-phase frames that slipped past the gate. A cheaper learned alternative is NeSVoR-style: the writer predicts a per-pixel log-variance, trained with Gaussian NLL. Its output is directly the uncertainty map in our provenance output. I'd do both: EM for the decision, NLL variance for the map.

**(b) Through-plane PSF at 8–12 mm pitch.** Gaussian FWHM = slice thickness. For an 8 mm slice, σ_z = 3.4 mm, which gives these weights by z-offset (computed):

| z-offset | 2 mm | 3 mm | 5 mm | 8 mm | 10 mm | 12 mm |
|---|---|---|---|---|---|---|
| weight | 0.84 | 0.68 | 0.34 | 0.06 | 0.013 | 0.002 |

For a 6 mm slice, the weight at 5 mm is already 0.15.

On our native-z grid the voxel sits on the plane, so the PSF weight is set by the frame's **estimated breathing offset Δz** (our through-plane EPE is 0.90 mm). Applying exp(−Δz²/2σ_z²) is a **physics-justified rest-gate**: it down-weights off-level frames by the same law SVR uses, and it matches our measurement that breathing is a content loss. **Cross-plane borrowing is physically negligible at ≥10 mm pitch (≤1.3%)**, so per-voxel gather should only pull from its own plane's frames. Filling between planes is interpolation or generation, and must be flagged as such. Do not claim z-SR from SAX-only real pixels: the literature gets it only from LAX stacks. Adding LAX real-time frames would be the honest route.

**(c) Deformable inter-phase motion: not worth modelling first.**
- Classical cardiac SVR succeeds with **phase binning + rigid motion**. SPARC beats the per-frame-motion method by sharing one rigid transform.
- Our writer's warp heads barely move (BRIEF), which is consistent with this.
- Keep: rigid SI/AP breathing offset + small bounded residual warp + a **temporal kernel** (van Amerom's sinc/Gaussian over phase distance) whose width trades blur against coverage.
- Deformable phase-to-phase warping only pays when **borrowing neighbour-phase frames to fill coverage holes** at short windows (N≤12). Gate it there, and log the warp magnitude in provenance.

**(d) Self-gating from images is classical, so the information contract is fine.** van Amerom estimates heart rate and phase from the **temporal Fourier spectrum of the slice itself** and aligns phases across slices by a cyclic shift that maximises correlation in overlap. That is exactly a non-learned version of our gater: per plane, phase is cyclic in time within a consecutive window. A cheap baseline/initialiser for the learned phase embedding:
- x-f FFT heart rate per plane
- cyclic offset matched to the slot-0 reference at the mid plane
- propagated plane-to-plane by maximising correlation of adjacent planes' (thick-slice-overlapping) content

Caveat: this assumes constant HR within a slice, which fails for af60 (it is van Amerom's stated limitation). That is where a learned gate must earn its keep.

**(e) How to prove trustworthiness (borrow SPARC's protocol, applicable to REAL MIITT data without GT):**
1. **Leave-frames-out / leave-plane-out prediction.** Hold out frames, reconstruct, forward-simulate the held-out frame's plane (with its estimated Δz/phase), and report NCC/NRMSE. This works on real-time data that has no gated GT.
2. **Data-consistency residual map** per voxel (the EM residual).
3. **% frames included** and a per-voxel weight entropy as the coverage grade.
4. **EF agreement vs. breath-held cine** (Tian's r=0.99 is the bar for a classical RT pipeline) plus **blinded reader scoring**.
5. A phantom/sim with known motion for registration error (we already have it).

## 4. Caveats / unverified
- Odille 2015 full text was blocked, so its outlier and weighting details are not verified.
- The Kuklisova 2012 original was not readable (captcha). The EM details above come from Kainz 2015 §IV.C and SPARC, which both state they follow it.
- Tian 2025 and Jantsch 2012 are abstract-only.
- Learned SVR (SVoRT/FC-SVR/SVRMamba/GaLA) is all brain, static, rigid and simulated. None handles cardiac phase.
