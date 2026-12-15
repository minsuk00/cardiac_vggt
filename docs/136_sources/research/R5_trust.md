# R5 — Trust and hallucination in learned MR reconstruction: what convinces people

Verification legend: [read] = I read the passage myself (full text or FDA PDF). [abs] = abstract or secondary summary only. [unv] = my inference, not checked.

## 1. Hallucinations are documented, and pixel metrics miss them

- **fastMRI 2020 challenge** (Muckley et al., IEEE TMI 2021, [arXiv 2012.06318](https://arxiv.org/abs/2012.06318)) [read]. Radiologists flagged hallucinations in all three tracks (Fig. 6): a false vessel at 4×, a linear bright signal that mimicked a CSF cleft at 8×, and a false sulcus or vessel in the transfer track. Models also "morphed an abnormality into a more normal brain structure". These images had SSIM 0.938–0.964. Quote: "These images had high SSIM scores… they are not optimized regarding hallucination features… hallucination and artifacts remain a real concern, particularly at higher accelerations." The authors say future reader studies must show the ground truth so that readers can watch for hallucination.
- **Bhadra, Kelkar, Brooks, Anastasio**, "On hallucinations in tomographic image reconstruction", IEEE TMI 2021 ([PMC8673588](https://pmc.ncbi.nlm.nih.gov/articles/PMC8673588), [arXiv 2012.00646](https://arxiv.org/abs/2012.00646)) [abs]. The paper defines a hallucination as structure in the **null space** of the forward operator, meaning content the measurements did not determine, or could not determine stably. It splits the estimate into a measurement component and a null component and builds a **hallucination map** from the null-space error. This definition fits our setting directly: content the acquired frames do not support.
- **Antun et al.**, PNAS 2020 ([arXiv 1902.05300](https://arxiv.org/abs/1902.05300)) [abs]. Three kinds of instability: tiny perturbations cause severe artefacts, **small structural changes such as a tumour are not reconstructed**, and more samples can make results worse.
- **Buğday, Saeys, Peck**, 2026 ([arXiv 2602.18536](https://arxiv.org/abs/2602.18536)) [abs]. Adversarial perturbations on UNet and E2E-VarNet (fastMRI) trigger hallucinations, and conventional IQ metrics cannot tell those reconstructions apart from clean ones.

**What this means for us:** reporting PSNR or SSIM alone will not answer the hallucination objection. The fastMRI evidence shows that high SSIM and hallucinations coexist.

## 2. Safeguards the field accepts

**Data consistency (DC).** The products that won clinical trust all keep the measurements in the loop. Unrolled networks with DC layers (VarNet and similar) are the fastMRI baselines. Edupuganti et al. (IEEE TMI 2021, [arXiv 1901.11228](https://arxiv.org/abs/1901.11228)) [abs] found that more recurrent DC blocks *reduce* uncertainty, while adversarial (GAN) losses *increase* it. DC is a necessary safeguard, not a sufficient one. A null-space hallucination passes DC by definition (Bhadra), and the 2026 attack above targets a model that has DC.

**Uncertainty quantification.**
- MC sampling, VAE posteriors and SURE risk maps (Edupuganti) [abs].
- Conformal per-pixel intervals with distribution-free coverage (Angelopoulos et al., ICML 2022, [PMLR v162](https://proceedings.mlr.press/v162/angelopoulos22a.html)) [abs]. The MRI example shows high-uncertainty regions over hallucinated regions.
- **Task-driven conformal** (Wen, Ahmad, Schniter, ECCV 2024, [arXiv 2405.18527](https://arxiv.org/abs/2405.18527)) [abs]. The interval is placed on a downstream *scalar*, not on pixels; the paper's example is a knee meniscus-tear score. The authors state it is "not ready for clinical use". I found no paper that puts a conformal interval on a **segmentation-derived volume or EF** after MRI reconstruction. That looks like an open gap and could be a contribution for us [unv: one search].

**Provenance and attribution.** I found no standard in MR reconstruction for per-voxel source attribution. The nearest precedents are the null-space map and motion-corrected averaging. Motion-compensated reconstruction that *registers and averages real acquired images* (non-rigid MOCO LGE, e.g. [Zeilinger et al., Eur Radiol 2022, PMC9213263](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9213263/)) [abs] is judged on image quality and residual-motion artefacts. I did not find reviewers raising hallucination objections against it [unv]. A per-voxel provenance map (frame id, time, weight) would be a distinctive feature for us, not a box we have to tick.

## 3. How cleared products are framed and validated (FDA)

- **Siemens Deep Resolve Boost/Sharp**, K232535 ([FDA PDF](https://www.accessdata.fda.gov/cdrh_docs/pdf23/K232535.pdf)) [read]. Training targets were acquired data, with inputs made by "discarding k-space lines… addition of noise". Testing used PSNR, SSIM and "most importantly… visual comparisons" (aliasing, sharpness, denoising). Quote: **"No clinical tests were conducted to support substantial equivalence"**; sample images and literature were cited instead. Clearance went through the 510(k) route as a feature of the scanner, framed as denoising or de-aliasing of *acquired* data.
- **GE AIR Recon DL**, framed as noise and ringing reduction on raw data. For K213717, a third-party summary reports that 133/133 cases had equivalent or better SNR and sharpness, each rated by 3 radiologists ([Innolitics K213717](https://510k.innolitics.com/device/K213717)) [abs; not checked against the FDA PDF].
- **GE Sonic DL** (cardiac cine, one heartbeat per slice, cleared June 2023, [HITN](https://www.healthcareitnews.com/news/ge-healthcares-dl-model-cardiac-mri-gains-fda-clearance)) [abs]. Its peer-reviewed validation is the cardiac template described in §4.
- **Generative devices.** At FDA's first Digital Health Advisory Committee meeting on GenAI devices (Nov 2024), the Commissioner reportedly said no GenAI-enabled device had yet been authorized ([Jones Day summary](https://www.jonesday.com/en/insights/2024/12/fda-digital-health-advisory-committee-discusses-genaienabled-devices)) [abs]. Every cleared DL recon product I found presents itself as "restores the acquired signal", never as "synthesises anatomy" [unv as a universal claim].

**Takeaway:** the regulatory bar for a recon *feature* is lower than people assume (bench metrics plus visual rating). The **published clinical-acceptance bar** is set in journals by agreement with a reference standard (§4).

## 4. Cardiac: how accelerated and real-time DL cine was validated

- **Zucker et al.**, Radiology 2021 ([doi 10.1148/radiol.2021202624](https://pubs.rsna.org/doi/10.1148/radiol.2021202624)) [abs]. Prospective, n=50 children and young adults, free-breathing 12× DL cine vs breath-hold bSSFP. ICC 0.76–0.97 and mean differences −2.7 to 3.9 for ventricular measures. Five-point Likert image quality was about 0.5 below bSSFP but still diagnostic. Model trained on adults.
- **Eyre et al.**, JCMR 2024 (Sonic DL, [PMC11367510](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11367510/)) [abs]. A 16-subject pilot compared 8× and 12×. **12× under-estimated EF by about 6%**, so 8× was chosen and then validated in n=108 with Bland–Altman, Pearson and paired t-tests, two readers, LV/RV volumes, mass and strain. This is the most relevant precedent for us: reviewers accept DL cine **when it is calibrated against a reference on EF/volume**, and a systematic EF bias from temporal blurring caused the higher acceleration to be **rejected**. Our "flat EF" failure mode is the same kind of objection.
- **Gabbour et al.**, JCMR 2025 ([doi 10.1016/j.jocmr.2024.101645](https://doi.org/10.1016/j.jocmr.2024.101645)): Sonic DL vs standard-of-care segmented cine for LV function [abs; numbers not retrieved].
- Real-time vs segmented cine in **atrial fibrillation** (Laubrock et al. 2022, Eur J Radiol Open) [abs]. EF was comparable and volumes slightly lower. In AF, the segmented "reference" is itself unreliable because of beat-to-beat variation, and reviewers know this. That cuts both ways: we cannot treat gated cine as ground truth for arrhythmic patients.
- Other designs seen: blinded Likert reading (e.g. plug-and-play free-breathing, [arXiv 2002.03226](https://arxiv.org/abs/2002.03226)), inter-field and intra-field reproducibility ([PMC12572370](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12572370/)), and inter-observer and intra-observer variability.

**The standard cardiac evidence package**, consistent across these papers: prospective paired acquisition (new method plus breath-hold gated reference in the same session) → LV/RV EDV, ESV, SV, EF and mass by blinded expert contouring → Bland–Altman bias and LoA, ICC, paired test → reader Likert scores for image quality and diagnostic confidence → a subgroup where the reference fails (arrhythmia, dyspnoea).

## 5. Venues and what reviewers ask for

- **MRM / JMRI / IEEE TMI** (methods): accept both explicit-motion and generative recon. Reviewers ask for prospective or real (not only simulated) data, comparison to CS or classical baselines, and ablations. Since fastMRI, they also ask for hallucination or stability analysis [unv: reviewer expectations inferred from the challenge recommendations, not from published review policies].
- **JCMR / Radiology / Radiology: Cardiothoracic Imaging** (clinical): the §4 package. A simulation-only study would not pass [unv but consistent with every paper above]. Reporting follows **CLAIM 2024** (Tejani et al., Radiol AI 2024, [PMC11304031](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031)): reference standard, data splits and external testing.
- **MICCAI / MIDL / ICLR**: simulated benchmarks are acceptable. Hallucination is rarely a gate there.
- Splatting real pixels with an explicit motion field is closer to accepted MOCO practice than generative recon. That is a *rhetorical* advantage, not a free pass: the Antun "missed tumour" failure applies equally to a learned motion field that drops or relocates content (cf. our own measured Δ-head loss on correct frames).

## 6. Concrete evidence package for our method

Ordered by persuasive value per unit of effort:

1. **Real paired data with an EF/volume agreement analysis (non-negotiable).** MIITT RT vs gated, same session. Report Bland–Altman bias and LoA for LVEDV, LVESV and LVEF, plus ICC, against the gated breath-hold stack. Use nnU-Net *and* one expert's contours on a subset. Prespecify an acceptance band, e.g. EF LoA within roughly ±5–7 pp, similar to inter-observer variation [unv: the band needs a literature check against inter-observer LoA]. Report EF *slope* explicitly, since flat EF is exactly the Eyre-12× failure. The simulated test set is supporting evidence only; CONVERGED.md already notes that the simulation flatters frame picking.
2. **Per-voxel provenance map** (source frame id, acquisition time, weight, rigid offset) plus **coverage grade**. This directly answers "is this pixel real?" No product offers it, so it is a differentiator.
3. **Forward data-consistency residual.** Re-slice the 3D reconstruction at each acquired frame's estimated pose, phase and breathing state, then compare with the frame itself (the "image-domain DC" analogue for SVR). Report this residual on real data. Fault-inject it: insert a synthetic lesion or remove one, and show the residual fires. Following Bhadra's framing, also report how much of the volume is *unsupported* (no frame within the PSF), as a null-space fraction.
4. **Stability tests à la Antun.** Insert a small synthetic structure (e.g. a myocardial defect or thrombus) into the input frames and check it survives into the output. Measure the false-structure rate when there is no insertion. Gather-from-real-frames should win here; that is the experiment that *demonstrates* the premise instead of asserting it.
5. **Uncertainty on the clinical scalar.** Split-conformal interval on EF and volumes (Wen et al. style, calibrated on the paired real set). This is a likely novel contribution [unv: single search]. Ensemble or MC uncertainty is secondary.
6. **Blinded reader study.** 2–3 cardiac readers. Likert image quality, diagnostic confidence and an artefact or hallucination flag, rating ours vs gated vs vendor real-time. Following fastMRI, show the reference side by side so readers can spot hallucinations. Include an arrhythmia subgroup where gated cine fails; that is where real-time adds clinical value.

**Is a flagged generative fallback acceptable?** Yes, under conditions [judgement, unv]:
- It is spatially localised and visibly marked: provenance = "synthesised", plus a coverage or uncertainty overlay.
- It is excluded from, or separately reported in, quantitative EF unless the paired study shows EF agreement is unchanged with and without it.
- Its usage rate is reported per subject.

Precedents support this: cleared products already ship learned priors framed as acting on acquired data, and the fastMRI objection was to *silent* hallucination that mimics anatomy. The unacceptable form is a fallback that is invisible in the DICOM a reader sees. Ship the flag as a DICOM overlay or secondary series. A fallback that dominates short windows (N ≤ 12) should be reported as a separate operating point, not mixed into the headline.
