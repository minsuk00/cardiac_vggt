# 144 — Breaking the own-error circularity: literature sweep (5 agents, 2026-12-03)

> **TL;DR & takeaway**
> - **Question (user):** the own error is circular (docs/142 §16b: the vote is built from the trusted frames, so a
>   shared mistake is invisible and the one exact-phase frame is flagged wrong). How do other fields avoid this? Would a
>   diffusion/latent model that outputs the volume (instead of moving pixels) avoid it?
> - **Generating the volume does not fix it by itself.** To compare a generated volume with the frames you still need a
>   per-frame deformation φ_i (render slice(φ_i(V), z_i) vs frame_i). That has an exact gauge: (V, φ_i) ≡ (V∘ψ, ψ⁻¹∘φ_i)
>   for any ψ — "any shape + matching warps", the same problem in a new form. It does remove one thing: off-target
>   frames no longer *vote* on V (each is explained by its own φ_i).
> - **Every field broke this the same way, never with the consistency loss itself:** (1) a **fixed anchor** that is
>   never rebuilt or re-scored (D-NeRF canonical = t=0, DUSt3R first-image frame, SVR fixed target stack, MoCo
>   reference respiratory bin, Wang & Tamir 2025 τ=0 motion-free state); (2) **restricted warps / priors** that make a
>   compensating warp expensive (elastic/rigidity, low-rank flow, B-splines, GT-trained population prior); (3) a
>   **held-out, independent judge** (Noise2Self/SSDU: the target is raw data through a known operator, independent of
>   the input) or a **mode/min instead of a mean** (Monodepth2 per-pixel min, RANSAC, SharpMean).
> - **Data splitting / leave-one-out fixes self-inclusion and noise, never a shared bias** (Noise2Self needs unbiased,
>   independent targets; our off-phase frames are biased samples of the target). Classical SVR robust weighting
>   (Kuklisova-Murgasova EM, NiftyMIC NCC) only removes minority outliers; it never fixes an error every slice shares.
>   Our drift to a blend is the groupwise "unbiased atlas" outcome — the right goal there, the wrong one here.
> - **In-premise, the only independent datum is the reference frame** (known target, known slice). Its limit: it pins
>   one 2D plane; parallel SAX planes share no pixels, so the gauge stays free off-plane unless warps are restricted —
>   and docs/142 §7/§13/§14 already measured that reference information barely transfers across planes (ρ 0.16).
> - **Cheapest gates (no training, from the saved maps `temp/owned1/iter3/errmaps30/` + a re-vote):** G1 project the
>   GT-optimal fix T onto per-frame rigid/breathing shifts — how much of +3.63 dB survives? G2 held-out reference
>   residual (V built without the reference) — does it track V's true error? G3 anchored forward-model residual
>   (φ_ref ≡ 0, smooth φ) — rerun the §16 information probe on it. NOT run; each needs the user's go.

## 1. Agents and scope

Five general-purpose agents (web search + paper reading; no GPU, no repo edits), each given the gating-free premise
and forbidden directions (no phase estimation, no self-gating/clustering, no extra target-phase reference frames, no
GT at inference) and docs/142 §15–16b:
1. generative priors + forward model (diffusion, INR/NeRF SVR, canonical + deformation);
2. self-supervised reconstruction (Noise2X, SSDU, ZS-SSL, SURE, equivariant imaging);
3. computer vision (dynamic NeRF/3DGS, groupwise atlases, self-supervised depth, DUSt3R/VGGT, cycle consistency);
4. medical SVR and motion-compensated reconstruction (fetal/cardiac SVR, deep SVR, MoCo);
5. ML / statistics theory (confirmation bias, mean vs mode, crowd wisdom, TTA collapse, DEQ/EqM).
Verification: agents opened arXiv abstracts/PDFs where marked; items marked *unverified* were seen only in search
results. Venues "from memory" were not checked.

## 2. Why the own error is uninformative (theory, agent 5)

Frames x_i = W_{φ_i,b_i}(S_{t_i}); R estimates V = Σ c_i W⁻¹x_i / Σ c_i (a weighted mean of a phase mixture).
- **No unique zero:** every phase-coherent volume (each phase, and blends) zeroes E for the frames that agree with it.
- **Biased judge:** Noise2Self Prop. 1 needs E[x|y] = y and independent noise; a frame at another phase is a biased
  sample of the target, so LOO fixes independence but not bias.
- **Mean of a majority-wrong mixture:** breakdown point 0 (mean), 50 % (median); off-target frames are the majority
  (trusted frames 27–110° off, §16b), so no consensus estimator, robust or not, finds the target unaided. Dawid–Skene
  needs conditionally independent errors (ours are shared); "surprisingly popular" needs a second-order signal.
- **Necessary conditions for an informative GT-free signal:** unique zero at the truth; an external unbiased anchor;
  judge independent of the judged; hypothesis-anchored mode, not a mean. An *un-anchored* mode would pick the phase the
  heart lingers in (diastasis), not the target (inference, not measured).

## 3. Mechanism table (agents 1–4)

| Setting | Circular / trivial solution | What broke it |
|---|---|---|
| Dynamic NeRF (D-NeRF, Nerfies, NR-NeRF, HyperNeRF, Dynamic/Deformable 3DGS) | canonical and warps trade off freely | anchor Ψ(x, t=0) = 0 (D-NeRF); elastic / rigidity / local-rigidity priors; coarse-to-fine |
| Groupwise atlas (Joshi 2004, Dalca 2019, SharpMean 2011) | blurry mean template is a fixed point | unbiased centrality (goal there), sharpness of the guiding mean |
| Self-supervised depth (Monodepth2) | static / co-moving solutions; mean over sources penalises correct pixels | per-pixel **min** over sources, auto-mask |
| DUSt3R global alignment / VGGT | arbitrary world frame, scale → 0 | first-image frame; gauge constraint ∏σ_e = 1 |
| Cycle consistency (Wang 2019; CycleGAN steganography) | a track that never moves is cycle-consistent | forced re-localisation, skip-cycles |
| Noise2Noise / Noise2Self / SSDU / ZS-SSL | self-inclusion, noise fitting | target = held-out raw data via a known operator; does **not** fix shared bias |
| Equivariant imaging / sensing theorems | nullspace of one operator is invisible | group invariance or several distinct known operators |
| Fetal SVR (Kuklisova-Murgasova 2012, Kainz 2015, NiftyMIC) | volume rebuilt from the slices it scores | fixed initial target stack; robust EM / NCC rejection (majority assumed right) |
| NeSVoR / SVoRT / SVRnet | volume & bias non-unique; misaligned minima | low-frequency priors; GT-trained canonical atlas frame |
| Fetal 4D (van Amerom 2019) | — | fixed target stack + **self-gated** phase (not allowed here) |
| MoCo (GRICS, iNAV PROST, XD-GRASP, 5D) | — | external motion signal or reference bin (gated; not allowed) |
| Diffusion inverse problems (DPS, DDRM, ΠGDM, Score-MRI) | — | prior × **known** operator (no gauge) |
| Wang & Tamir 2025 (non-rigid MoCo, coarse-to-fine diffusion; cardiac cine, 12 states) | motion-corrupted data biases the image to the current displacement (their words) | diffusion guided **only** by the τ = 0 anchor state; other states fit by smooth B-splines inside the reverse loop |
| DMoCo 2025 | template is free | reference template phase + low-rank diffeomorphic flow |
| TTA (TENT, SAR, RDumb) | entropy minimisation collapses | filter samples, flat minima, reset to pretrained weights |

## 4. Answer to "volume from a latent instead of moving pixels?" (agent 1)

- Still needs a per-frame φ_i (or per-frame latent, Gen-SToRM — close to implicit self-gating, excluded) to compare
  with frames; the comparison becomes forward rendering.
- Gauge (V∘ψ, ψ⁻¹∘φ_i) remains; three breakers are all needed: (a) hard anchor φ_ref ≡ 0 (the exact-phase frame can
  then never be flagged wrong, by construction); (b) regular / low-rank φ so ψ is not free off the anchored plane;
  (c) a learned prior p(V) of target-phase hearts. Caveat (inference): (c) pulls EF toward the cohort mean — the
  earlier flat-EF failure mode (memory: VGGT-MRI flat ~48 % EF).
- Practical risks: 3D diffusion on 628 training subjects; cost; through-plane φ ill-posed with parallel SAX planes.

## 5. Proposals collected (none run; premise flags noted)

| # | Idea | How circularity is broken | Main risk | Premise |
|---|---|---|---|---|
| P1 | Anchored canonical-at-target V + low-dim per-frame φ (φ_ref ≡ 0), GT-trained (agents 1, 3, 4) | V is never a frame average; the reference is matched exactly | off-plane gauge closed only by the φ regulariser; φ may absorb V's errors | OK |
| P2 | Diffusion prior over target-phase volumes guided by the reference only, frames as soft late guidance (agent 1, after Wang & Tamir) | prior + anchor fix the target | regression to cohort mean (flat EF); data size; cost | OK |
| P3 | Held-out reference loss: V built without the reference must reproduce it (agents 2, 3, 5; J-invariant variant masks reference pixels) | judge independent of judged, unique zero on that plane | one plane only; §14 says reference info transfers at ρ 0.16 | OK; using many mid-plane frames as references at test time changes the target — user's call |
| P4 | Rigid / breathing-only Δ refinement against a fixed reference (agents 3, 4) | few dof cannot absorb a phase blend | the shared error is phase *content*, not placement; through-plane unidentifiable | OK |
| P5 | Mode-seeking vote (mean shift / redescending M-estimator / per-voxel variance with a c budget) started from the reference (agents 3, 5) | picks ONE phase, not a blend | kernel width; drift away from mid; un-anchored → diastasis | **close to self-gating — user's call** |
| P6 | Sharpness / entropy autofocus of V + reference data term (agent 4) | objective is a property of V, not frame–V agreement | sharpest consistent volume = most populated phase | must not select frames by similarity to the reference |
| P7 | GT-trained critic that predicts each frame's true error from (frame, reference, neighbours), never seeing V (agent 5) | judge ≠ judged | may find no information off-mid (as §16 did for E) | OK |

Explicitly self-gating in disguise (agent 4): per-slice heart-rate phase offsets; thresholding frames by similarity to
the reference or a reference-propagated prediction; choosing the most frequent image cluster as the reference state;
soft cine-slot assignment, LV-area curves, regressed phase embeddings; acquisition order/timestamps.

## 6. Gates before building anything (not run)

- **G1 (P4):** project T (the GT-optimal per-frame fix, §16) onto per-frame rigid shifts and re-vote; fraction of
  +3.63 dB retained. Small → P4 dead.
- **G2 (P3):** re-vote without the reference frame; does |V_mid − ref| track V's true error across the 30 episodes,
  and how far off-plane does it correlate?
- **G3 (P1):** fit φ_i with φ_ref ≡ 0 + smoothness against the current V, form E_i = frame_i − slice(φ_i(V)), rerun
  the §16 probe (own vote 3 %, GT vote 35 %).
All three run from `temp/owned1/iter3/errmaps30/` (frames, Δ_R, c_R, GT, z) plus a GPU re-vote; no R forward needed.

## 6b. Training-side debate: how to make the FIRST pass better (5 agents, 2026-12-03; proposals, nothing run)

Measured context (30 val, saved maps `temp/owned1/iter3/errmaps30/`): R 30.0 dB; stacking R's top-confidence frame per
slice 26.6 dB (top frame median 46° off-phase, 97 % breathing-free); stacking the truly best frame per slice (≈ 4° off,
breath-free) with R's DVF 33.1 dB, with NO DVF 41.2 dB; oracle soft selection +6.6 dB; oracle DVF at R's c +3.6 dB.

- **Agreed diagnosis:** R's only signal is one volume L1 on the blend. (a) c never learns which frame was right (weak,
  indirect gradient through a softmax over 60 frames); (b) each frame's Δ receives the BLEND's residual
  (∂L/∂Δ_i ∝ w_i/W · sign(V − GT)), so correct frames are warped to compensate others (Jacobs et al. 1991 cooperative
  vs competitive error) — reasoning from the loss formula, not measured.
- **P-sel (debaters 1, 3; skeptic's test):** per-frame ranking/KL loss on c toward softmax(−e_i/τ), e_i = frame vs GT
  slice of its own plane after the best rigid breathing shift, NO Δ (V1 diverged in docs/138 because it scored
  post-warp on V0). Short t_ft-recipe fine-tune; gate off-reference phase ρ ≥ 0.45–0.55 (R 0.30). **Premise flag:** the
  target is GT-volume-derived but acts like a soft phase label (near the docs/142 §14 ban) — user's ruling needed.
- **P-dvf (debater 2):** Δ trained only by a per-frame loss weighted by detached vote weight, Σ sg(w_i)|I_i − GT(x+Δ_i)|
  (+ small λ≈0.1 blend term against holes), c trained by the volume loss with Δ detached; plus a "do-no-harm" hinge
  relu(e_warp − e_identity). Why gather (§10b) tied: unweighted (off-phase frames' impossible morphs dominate), blend
  gradient still on, weight 0.5. Premise-clean.
- **P-arch (debater 4):** splat is not the bottleneck (41.2 dB through the same splat). Per-plane token normalisation
  (frame relative to its own plane's 60 frames) before matching to the reference; whole-frame sparse selection with rigid
  shifts only.
- **P-tcc (debater 3):** GT-free cross-plane cycle-consistency on frame tokens; nearest the self-gating line; likely
  capped at the contraction-state ceiling (~+2 dB).
- **Skeptic (debater 5):** info vs learning limit undecided. Contraction state is likely learnable (global, visible on
  every slice; the reference slot already fixed EF; all negatives were frozen probes or added no new signal).
  Contracting vs filling may be absent from single frames. Decisive test: a standalone frame matcher (ResNet-18-sized)
  trained on the P-sel target, arms 628 / 100 / 20-overfit subjects, readout ρ, mass ±0.5 bin, mirror-confusion rate,
  then dB via `probe_anchor` reweighting; ~1 day + 3–6 GPU-h.
- **Free gates (saved maps, minutes):** G4 mirror check — are R's wrong top picks mostly same-LV-size / opposite
  direction? G5 DVF ceiling — re-vote at R's c with Δ_xy = 0 on oracle-right frames; < 0.3 dB ⇒ the DVF fix pays only
  after selection improves.

## 7. Papers (as reported; *u* = unverified, seen only via search)

Generative / inverse problems: DPS (Chung et al., ICLR 2023, arXiv 2209.14687); DDRM (Kawar et al. 2022, 2201.11793);
ΠGDM (Song et al., ICLR 2023); Score-MRI (Chung & Ye, 2110.05243); Levac et al. diffusion motion correction
(2211.00199); **Wang & Tamir, non-rigid MoCo via coarse-to-fine diffusion (arXiv 2505.15057)**; Gen-SToRM (Zou et al.,
TMI 2021, 2102.00034); DMoCo (Kettelkamp et al. 2025, 2505.03149); Qin et al. biomechanics motion prior (MedIA 2023,
2206.03830, *u*); Deep Image Prior (1711.10925).
Vision: D-NeRF (2011.13961); Nerfies (2011.12948); NR-NeRF (2012.12247); HyperNeRF (2106.13228); Dynamic 3DGS
(2308.09713); Deformable 3DGS (2309.13101); Joshi unbiased atlas (NeuroImage 2004); Dalca conditional templates
(NeurIPS 2019, 1908.02738); SharpMean (NeuroImage 2011, *u*); Huizinga PCA groupwise (MedIA 2016, *u*); Monodepth2
(1806.01260); DUSt3R (2312.14132); VGGT (2503.11651); Test3R (2506.13750); cycle-consistency of time (1903.07593);
CycleGAN steganography (1712.02950).
Self-supervised: Noise2Noise (1803.04189); Noise2Self (1901.11365); Noise2Void (1811.10980); SSDU (1910.09116);
multi-mask SSDU (2008.06029); ZS-SSL (ICLR 2022, 2102.07737); SURE-based (1805.10531); Equivariant Imaging (ICCV 2021,
2103.14756); Robust EI (CVPR 2022, 2111.12855); Sensing theorems (JMLR 2023, 2203.12513); Pan et al. unrolled MoCo
cine (2209.03671).
Medical SVR / MoCo: Kuklisova-Murgasova (MedIA 2012); Kainz (TMI 2015); NiftyMIC (NeuroImage 2020); SVoRT (MICCAI
2022, 2206.10802); NeSVoR (TMI 2023, PMC10287191); Hou SVRnet (TMI 2018, 1709.06341); van Amerom fetal 4D (MRM 2019,
1812.02249); Stolt-Ansó (2404.00767); GRICS (*u*); Batchelor matrix MoCo (*u*); Atkinson entropy focus (*u*).
Theory: Arazo pseudo-label confirmation bias (1908.02983); Mean Teacher (1703.01780); FixMatch (2001.07685); TENT
(2006.10726); SAR (2302.12400); RDumb (2306.05401); DEQ (1909.01377); Equilibrium Matching (2510.02300); Prelec
surprisingly popular (Nature 2017, *u*); Dawid–Skene, co-training, mean shift (*u*).
