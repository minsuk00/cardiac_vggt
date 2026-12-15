# Design debate brief — multi-frame real-time cardiac reconstruction (2026-10-16)

## The problem
Real-time (free-breathing, ungated) cardiac cine MRI acquires a short-axis STACK of D planes (D = 5–21, native
pitch ~8–12 mm) one plane at a time; each plane is imaged for a few seconds = N frames (60–190 in practice;
our test arms use 60 = 5 heartbeats ≈ 1 breath). Each frame is a 2D image at a known z, but at an UNKNOWN cardiac
phase and UNKNOWN breathing position. Goal: reconstruct the full 3D heart (D × 256 × 256) at ANY target cardiac
phase, and hence a 12-phase 3D cine → LV/RV volumes, EF, volume-time curve (VTC).

**Information contract (design stance):** the model may know only z per input frame. Input cardiac phase t and
respiratory position r are NOT inputs. The target phase is specified by a REFERENCE: one real frame of the
mid-ventricular plane at the target phase ("slot 0", marked by VGGT's camera/register token index 0). So the
model reconstructs "the heart at the phase shown in this reference frame".

**No real-time GT exists**, so training/eval are SIMULATED from gated cine (12 phases, breath-held): a 60-frame
stream per plane is synthesised from the 12 gated phases with heart-rate variability (hrv60) or atrial-
fibrillation-like rhythm (af60) and a respiratory motion sim (per-frame SI+AP rigid shift via deform-then-reslice;
off-level content = blend of neighbouring planes). Targets = the GATED, breath-held volume at the target phase
(end-expiration reference). Cohort: 628/90/180 subjects (ACDC, M&Ms, CMRxRecon 2023/24/25). Test = 20 subjects ×
{af60, hrv60} bundles, 12 targets each. Metrics: heart-ROI PSNR (main), EF / VTC from nnU-Net segmentation.

## Existing models and measured numbers (same af60/hrv60 test unless noted; heart PSNR, dB)
| model | what it is | PSNR (af60/hrv60) | EF MAE (pp) |
|---|---|---|---|
| frame (no model) | one frame per plane | 21.2–21.4 | ~41 (meaningless) |
| **CardioStitch** (paper model, `docs/` CLAUDE.md) | VGGT-1B aggregator (DINOv2 + 24 frame/global attention blocks), ONE frame per plane + reference; DPT head outputs per-pixel 3D displacement Δ; `world_points = scanner_coords + Δ`; **forward-splat the input intensities** into the volume (explicit motion field, real pixels) | 25.08 / 25.06 (1 random frame/plane) | 5.4 / 6.2 |
| selector (docs/130) | picks the best single frame per plane (phase + breathing), then CardioStitch | 25.98 (pooled) | 5.87 |
| **multi-frame writer** (docs/134, branch exp/multiframe-writer) | frozen CardioStitch on selector anchors (1/plane); ALL frames enter as frozen DINO tokens; writer predicts per-frame score + rigid offset + per-token residual warp; **softmax-splat REAL pixels** of top-16 candidates/plane (weight e^score) | **30.47** pooled | 3.97 (n.s. vs selector; slope 0.85) |
| oracle one-frame pick (knows true breathing) | upper reference for "pick one real frame" | 31.46 | — (curve NMAE best, 3.6%) |
| E1 (docs/135) | frozen CardioStitch 518 run once per frame-pass; **Fus3D-like head** (learned 64² latent/plane cross-attends all frames' tokens at layers 4/11/17/23 + 3D self-attn → CNN DECODER → image; no splat) | 29.56 / 29.49 (all 60 frames) | 4.4 / 4.3 |
| **latent fusion "trunk" (E2, docs/135)** | CardioStitch with ALL 24 global blocks replaced by: frame attn → per-plane latent WRITE (cross-attn from latent to all N·D frames) → latent 3D self-attn → gated READ; head = E1's decoder head (builds its own 64² latent from every frame's tokens + raw-pixel conv stem → CNN decoder). **Generative decode, no splat.** | 29.70 / 29.64 (224 px, all frames, rand-trained); seq-trained 29.07 / 29.17 | 3.4 / 3.2 (rand); 2.8 / 3.5 (seq) |

Val (30 subjects, simulated stream): 518 trunk 26.98/28.14/28.76/29.49 dB at N=4/8/16/60 vs E1 26.68/27.79/28.46/29.10;
gtae (inputs = GT target slices, decoder ceiling) 34.6; oracle1 (best single frame/plane, knows phase+breath) 37.5.
EF slope val N=60: 518 trunk 0.81, E1 0.89. PSNR improves with N for every subject (N=1→60: +4.0 dB, 20/20).

Cost (224, one volume = one target phase, D=15, L40S): latent fusion trunk+head 0.22 s (N=1), 1.16 s (N=8),
8.8 s (N=60), linear in N; CardioStitch 224 with global attention over all N·D frames: 0.11 / 1.50 / 34.3 s
(quadratic). 518 trunk N=60: 32.5 s/volume, 30 GB. A 12-phase cine = 12 volumes.

Running now (224 seq, 30k steps, val N=12): base (head reads per-frame tokens) 27.02 @14k; B (head decodes the
trunk's per-plane latent + per-pixel softmax over the plane's K raw frames) 25.41 @14k; C (trunk latent → plain
CNN + same pixel softmax) 24.66 @14k. Arm A (trunk latent only, no pixel path) failed gtae (21.6 dB).

## Hard-won findings (measured; cite them)
- Breathing costs ~5.6 dB with the right phase, and it is a CONTENT loss, not placement: a breathed frame images
  the wrong cross-section (55 mm instead of 50 mm); moving it cannot create the right image (docs/134 §1). The
  model's through-plane breathing EPE is already 0.90 mm.
- The writer's learned score is a breathing detector (Spearman 0.72 vs true |dz|; 92% of weight on rest frames);
  its warp heads barely move. Its gain = picking/blending the right REAL frames + hole filling.
- Writer gains do NOT carry to LV EF (n.s.); latent fusion has better EF than the writer (2.8–3.5 vs 3.97) but
  lower PSNR (−0.8 to −1.4 dB). Decoded volumes are visibly blurrier than GT, even at the reference plane.
- 88% of CardioStitch's in-distribution error is shared "appearance synthesis" (docs/44): the one-frame model must
  invent the target-phase appearance; placement fixes buy ~0.04 dB. Multi-frame input removes much of that wall
  because the right-phase frame often EXISTS among the N frames.
- Latents need explicit positional addressing (RoPE + |Δp|/|Δz| bias); unaddressed cross-attention → flat output.
- Random frame subsets are unphysiological; acquisition = consecutive frames per plane.
- The latent fusion trunk is frame-permutation invariant and N-agnostic, but cost is linear in N; 60 frames × D
  planes × 256 tokens (224) is the size.

## The user's ideas / concerns to debate
1. **ZPressor-style compression**: compress the N frames per plane to a few (anchor) frames BEFORE the expensive
   model → invariant to N and much faster? (Cost: which anchors? what is lost? ZPressor uses FPS on camera poses —
   we have no phase/breath labels for frames.)
2. **No generative decode — explicit motion field + splat**: for real impact, clinicians/reviewers distrust
   generated images. Output an explicit displacement field and splat REAL acquired pixels (CardioStitch already
   does this for 1 frame; the writer does it for many). Problem: "we don't know which information to splat and
   which not, which is necessary and which is not" — with N frames per plane at random phases/breathing, most
   frames are the WRONG phase for the target; splatting them all would blur/ghost; selecting needs phase knowledge
   the contract withholds.
3. Open to entirely new ideas.

## The three papers (full text: scratchpad/papers/{GALA-SVR,ZPressor,fus3d}.txt)
- **GaLA-SVR** (ICLR'27 sub.): feed-forward SVR for brain MRI stacks. Motion = dense patch-wise canonical-
  coordinate regression + analytic planar Kabsch → rigid slice pose. Reconstruction = **PSF-aware feature
  aggregation**: each 3D latent cell back-projects into each slice using the estimated pose, samples its 2D
  FEATURE, weights by the through-plane PSF (Gaussian of signed distance to the slice plane), top-K per stack →
  3D latent → sparse transformer → anisotropic 3D Gaussians → rendered volume. Argues intensity-splat-then-refine
  (FC-SVR, SVoRT) forces hallucination in sparse regions; feature aggregation beats forward-lifting (+1.7 dB) and
  uniform/nearest weighting. Rigid motion only; static anatomy (brain); no phase.
- **ZPressor** (NeurIPS'25): feed-forward 3DGS degrades with many views (representation overload). Split views
  into anchors (farthest-point sampling on camera position) and supports (assigned to nearest anchor); cross-
  attention support→anchor (+ self-attn, stacked) compresses to Z = anchor-view features; then the usual pixel-
  aligned Gaussian head on anchors only. Train with 12 views/6 anchors, test up to 36: +4.65 dB at 36 views,
  ~70% less time, ~80% less memory; gain grows with N; 'w/o fusion' (drop supports) −0.5 dB; more anchors help
  when scene content is larger. Needs a geometric distance to pick anchors/assign supports.
- **Fus3D** (2026): learned 3D canonical embeddings (16³ × 2048) cross-attend into VGGT intermediate features at 4
  depths, interleaved with 3D self-attn (×2), then a conv decoder → dense SDF. Beats predict-then-fuse (per-view
  heads + TSDF) on completeness and on scaling with views (trained ≤8, works at 24). This is essentially our E1
  head design (docs/135).

## Pointers (repo; read as needed)
- `/home/minsukc/vggt-latent-fusion/docs/135_latent_fusion.md` (E1/E2 full record), `.../latent/trunk.py`,
  `.../latent/model64.py`.
- `/home/minsukc/vggt-writer/docs/134_multiframe_writer_oracles.md` (writer: explicit splat of many frames).
- `/home/minsukc/vggt/docs/` (CardioStitch: docs/22, 24, 25, 33 reference slot & EF; docs/44 appearance wall;
  docs/38 metrics; docs/130 selector; docs/65 pipeline). `/home/minsukc/vggt/CLAUDE.md` = pipeline overview.
- Splat: `/home/minsukc/vggt/vggt/utils/splat.py` (differentiable trilinear forward splat, coverage-normalised).
