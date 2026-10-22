# R6 — Explicit 4D cardiac motion models and phase-to-phase warping

**Scope.** When can a wrong-phase frame be warped to the target phase? Is a template + deformation output (V(t) = warp(T, φ_t)) a better output form than per-target splats? What accuracy and speed are realistic? Claims are marked [paper] (abstract or full text read), [ours] (repo measurement), or [inference] (my reasoning, not measured).

## 1. Why warping a wrong-phase SAX frame fails: through-plane motion

- **Physiology [paper].** Tagged MRI in 19 normal volunteers measured ED→ES long-axis displacement: **base 12.8 ± 3.8 mm, mid-LV 6.9 ± 2.6 mm, apex ≈ 0** ([Rogers 1991, as summarised in PMC7853831](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7853831/)). A fixed SAX plane therefore images different tissue at ED and at ES. Correcting for basal descent with LAX information raised the LVEF–wall-thickening correlation from 0.57 to 0.82 ([JCMR 2009 abstract](https://jcmr-online.biomedcentral.com/articles/10.1186/1532-429X-11-S1-P108)).
- **Scale against our grid [inference].** Our slice pitch is 8–12 mm, so basal descent is about one full plane. A 2D in-plane warp cannot create tissue that was not in the slab. A 3D warp could fetch it from the neighbouring plane, but that plane is 8–12 mm away and thick-slice blurred, so the fetched content is an interpolation. The same effect is "occlusion" in video frame interpolation. Even FILM, built for large motion, relies on a Gram loss to *hallucinate* disocclusions ([FILM, ECCV'22](https://arxiv.org/pdf/2202.04901)), and surveys name occlusion and long-range correspondence as the core failure modes ([AceVFI survey](https://arxiv.org/pdf/2506.01061)).
- **Appearance is not conserved [inference + paper].** Blood-pool bSSFP signal, papillary/trabecular folding and myocardial thickening all change intensity patterns with phase, and intensity-preserving warps do not model this. Dynamic Gaussian and INR methods that keep a canonical template still predict per-time *colour/opacity* changes, not only positions ([InnerGS](https://arxiv.org/pdf/2508.13287)). The flow-guided dynamic INR reports residual "blurred ring-shaped artifacts… in some end-systolic frames", attributed to hard intermediate-frame flow ([Flow-guided INR, arXiv 2511.16948](https://arxiv.org/html/2511.16948v1)).
- **Through-plane motion is poorly identifiable from SAX alone [paper].** MulViMotion ([TMI 2022](https://arxiv.org/pdf/2208.00034)) and DeepMesh ([TMI 2023](https://arxiv.org/pdf/2309.14306)) both add LAX views specifically to constrain 3D motion. Yuan et al. need a pretrained ED shape prior plus test-time latent optimisation to recover 4D LV shape from sparse 10 mm slices ([ICCV 2023](https://ar5iv.labs.arxiv.org/html/2308.14083)); their ACDC Dice is 0.765.

**This matches our measurement [ours].** The oracle-transport probe (`tools/oracle_transport_probe.py`) gains **≤ ~1.4 dB over floor and collapses at ES (recov_frac 0.09)**. Its renderer B is literally template + deformation: observed slices are scattered to a phase-0 template with oracle DVFs, then the target is rendered by backward gather through φ_tt. So the template+warp formulation has already been measured, with *oracle* motion, in the one-frame regime. Caveat: the "oracle" DVF was elastix on gated SAX stacks, whose through-plane component is weakly constrained (see the bullet above). A true 3D oracle could do somewhat better, but the missing-content argument still holds [inference]. docs/19 reached the same conclusion: a perfectly optimised warp of real inputs tops out at ~21 dB vs 35 dB for perfect placement.

## 2. When warping *does* work: small phase gaps

- Learned cardiac motion estimators are accurate when displacement is small and the target content exists. Examples: Qin et al.'s joint motion+segmentation (Siamese recurrent STN, UK Biobank, [MICCAI 2018](https://arxiv.org/pdf/1806.04066)), CarMEN (3D unsupervised, [Rad:AI 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6677286)), DeepTag (consecutive-frame diffeomorphic fields composed into Lagrangian motion, [CVPR 2021](https://arxiv.org/pdf/2103.02772)), and groupwise MotionNet (EPE **0.94 ± 1.59 mm** vs 2.89 mm for classical registration, **< 1 s/phase vs ~9 min**, [PMC7586816](https://pmc.ncbi.nlm.nih.gov/articles/PMC7586816)).
- Large-gap registration is much weaker. VoxelMorph-family ACDC ED↔ES Dice is reported anywhere from **0.62 to 0.82**, depending on protocol ([2505.06527](https://arxiv.org/pdf/2505.06527); [Neural Phase Correlation](https://arxiv.org/pdf/2606.18496)), well below direct segmentation (~0.9+).
- **Implication for our regime [inference].** At N=60 per plane (≈ 5 beats, ~12 frames/beat), each target phase typically has frames within about ±½ of a 12-phase bin (tens of ms). Over that gap, mid-LV in-plane motion is small. Basal through-plane motion during rapid ejection or filling can still reach a few mm. That last figure is from typical tissue velocities I recall, **not verified**. This is the regime where bidirectional, motion-compensated interpolation between the *two bracketing real frames* is well-posed: the VFI setting with small motion and no disocclusion. Our writer's warp heads "barely move" (BRIEF), which fits: once the right frames are picked, the residual warp is small.

## 3. Template + deformation as an output form

**Literature forms.**
- Conditional deformable templates: a net synthesises a template and gives the deformation to any image ([Dalca, NeurIPS 2019](https://arxiv.org/abs/1908.02738)).
- 4D INR template + SIREN deformation, fitted per subject from 2D multi-slice data, with motion-dependent slice-profile quadrature ([SIMPLE-4D, arXiv 2607.17906](https://arxiv.org/pdf/2607.17906)).
- The classical cyclic 4D B-spline cardiac + 1D respiratory model, optimised jointly with the reference volume from free-breathing RT 2D slices ([Imperial, ICCSW 2012](https://drops.dagstuhl.de/entities/document/10.4230/OASIcs.ICCSW.2012.69)).
- Fetal 4D whole-heart cine from RT multi-planar 2D: rigid → cardiac sync → refinement + outlier rejection ([van Amerom et al., PMC6617816](https://pmc.ncbi.nlm.nih.gov/articles/PMC6617816)).
- Dynamic Gaussians for cardiac MRI: **~60 s fit, 0.5 ms/dynamic render**, 2D, OCMR, R≤32 ([Terpstra et al., arXiv 2603.21980](https://arxiv.org/pdf/2603.21980)).
- NeRP: a prior-embedded INR, then fine-tuned on sparse data ([Shen et al.](https://arxiv.org/abs/2108.10991v2)).

**Pros for us.**
- One encoding yields all 12 phases. That is the cine we actually need.
- Temporal consistency by construction.
- Explicit motion fields for trust and strain.
- Lagrangian label propagation, which gives a smooth VTC.

**Cons, several of them measured.**
1. **As the pixel source it loses to picking.** At N=60, the best real right-phase frame per plane reaches **37.5 dB** (oracle1), and the writer reaches 30.5 dB [ours]. A template warped to phase t replaces that existing real frame with transported other-phase content: exactly probe B, ≤ 1.4 dB over floor [ours].
2. **EF risk.** Smoothness-regularised fields under-track ES contraction. That is one reading of the ED↔ES Dice gap above [inference], and it is the same amplitude regression we saw as "flat EF ~48%" [ours, memory]. Direct segmentation of per-phase volumes should stay the EF route. Use φ_t to *check* consistency, not to propagate labels.
3. **Through-plane.** Without LAX views, the z-component of φ_t is mostly regulariser-driven (MulViMotion/DeepMesh rationale).
4. **Appearance terms.** Templates need per-time intensity terms (InnerGS colour/opacity). Those terms are generative, which undoes the "real pixels" goal.

## 4. Test-time per-subject fitting initialised by a feed-forward model

A real-time scan has its own forward model. Frame k is a slice of V(t_k) at plane z_k, shifted by breathing r_k and blurred by the slice PSF. A 4D representation with *latent* per-frame (t_k, r_k) can be fitted to all N·D frames. The latents are inferred from content, so this does not violate the contract [inference]. This is the Imperial 2012 / fetal-4D / CiNeVol route.

The feed-forward gate (phase embedding, rest score, rigid offset) is a natural initialiser, much as Learn2Reg pipelines put Adam instance-optimisation on top of a fast network ([Siebert 2021](https://arxiv.org/pdf/2112.03053); [gradient-projection IO, 2410.15767](https://arxiv.org/html/2410.15767v2)), and as Yuan ICCV'23 optimises shape/motion codes per sequence.

**Cost [paper + inference].**
- Feed-forward: < 1 s/phase.
- Instance optimisation: seconds to minutes.
- INR fits: minutes to hours. INRs are widely noted as slow, and SIMPLE-4D and the flow-guided INR report no runtime.
- Gaussian fits: ~1 min in 2D. A 3D+t fit would likely take several minutes (unverified).

The gain over feed-forward is not measured for our setting. What it buys for certain is a data-consistency residual per frame, which is exactly the trust output the CONVERGED plan wants.

## 5. Takeaways

1. **No phase-warp branch that transports arbitrary-phase frames.** It is measured (≤ 1.4 dB, collapses at ES, template+gather with oracle motion) and explained by physics: basal descent 7–13 mm ≈ one slice pitch, plus non-conserved appearance. Do not spend training on it.
2. **Yes to a bounded, bracketed residual warp inside the gather.** For a gated target phase, take the two nearest real frames per plane (before and after), warp each by a small predicted in-plane field plus the rigid breathing offset, and blend them by learned weights. Expect a small gain (the writer's warps already barely move). Priority is gating accuracy, not motion capacity. Cap displacement; frames that need a large warp should be dropped, not warped.
3. **Template + deformation as structure, not as pixel source.** Use a per-subject 4D motion field φ_t estimated once (shared encoding, all 12 phases) for:
   - (a) a cross-phase consistency / disagreement map;
   - (b) VTC temporal smoothing and sanity checks;
   - (c) flagged hole-filling where no right-phase frame exists.

   Keep output pixels = gated real frames. Keep EF = segmentation of per-phase volumes. Don't propagate ED labels through φ_t (ES under-tracking risk).
4. **Short windows (N ≤ 12, no rest frame).** Neither warping nor templates can recreate the missing cross-section. This is where latent-fusion synthesis legitimately wins (~3.1 dB, CONVERGED); it must be flagged.
5. **Optional later stage: per-subject 4D forward-model fit** (latent t_k, r_k; PSF-aware), initialised by the feed-forward gate. It costs minutes per subject. Its value is data-consistency proof and robustness on real (MIITT) data, not sim PSNR. It is also the honest classical baseline (CiNeVol / Imperial-2012 style).
6. **Realistic accuracy.**
   - In-plane motion: ~1 mm EPE between nearby phases with learned nets.
   - Through-plane: poorly constrained from SAX-only.
   - ED↔ES registration Dice: only 0.6–0.8.

   The biggest motion-model lever would be LAX frames in the RT protocol (MulViMotion/DeepMesh). That is an acquisition and contract decision, not a model one.
