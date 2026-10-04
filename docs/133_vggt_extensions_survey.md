# 133 — VGGT extensions survey for the many-frames-per-slice problem

> **TL;DR & takeaway** (2026-10-02)
> - **Question.** Which VGGT extensions help CardioStitch take ALL ~96 real-time frames per slice, use only the necessary content (whole frames or parts), and fill holes?
> - **Method.** Open discovery (arXiv keyword search, Semantic Scholar citations, GitHub lists, two targeted searches), a completeness critic, then 10 full-text deep reads, with VGGT-Ω mandatory.
>   - The 357 catalogue one-liners are abstract-level and unverified.
>   - The deep reads report full text plus code where released.
> - **Main finding.** No extension does what we want end to end: all frames in, learned selection of phase-matched content, and writes of only that content. The pieces exist separately:
>   - cheap all-frame exchange: VGGT-Ω register attention, FlashVGGT compressed K/V, ZipMap test-time-training state;
>   - heuristic context retrieval: RetrieveVGGT;
>   - query-based volume decoders: Fus3D, IVGT, 4RC.
> - **Cost reality** (reported, then extrapolated by the agents, not measured here).
>   - With flash attention, memory is dominated by per-frame activations (~55–75 MB/frame at inference), not by global attention.
>   - D×96 ≈ 1150 frames at 518 px would not fit an A40 even with free cross-frame attention.
>   - So most frames must be processed with fewer tokens (lower resolution or descriptors), and only a subset at full depth.
> - **Closest relatives to our design** are Complet4R, V-DPM and 4RC. Each uses a target-time token taken from image content plus a per-pixel warp to the target, which independently confirms the reference-slot design. None models periodic or unknown phase, slice stacks, or selects which frames get written.
> - **Directions:**
>   - (1) A two-tier trunk: all frames on a cheap bus, a selected subset at full depth.
>   - (2) A target-phase 3D-query decoder instead of the splat. No holes and isotropic-ready, but every published decoder blurs.
>   - (3) Cheapest: train the unused confidence channel (aleatoric loss) and use it as the splat weight.
> - **Process note.** Earlier research rounds (docs/129, plus the raw outputs listed in §4) did not cover VGGT-Ω, because the briefs seeded specific extension names. This survey started from open discovery instead.

## 1. Deep reads (full text)

| Extension | Mechanism (vs VGGT) | Scaling / results | Relevance to us |
|---|---|---|---|
| **VGGT-Ω** https://arxiv.org/abs/2605.15195 | DINOv3. Each frame has 1 camera + 16 register tokens. In 5 of 24 global layers only those 17 tokens/frame attend across frames (a "register bus"), and the next frame-attention layer copies the update into the patches. Single dense head. | 25% register layers: −23% FLOPs, −16% memory, no loss. All-register: 1000 frames in 11.7 s vs 240 s, but accuracy drops to VGGT level. Memory ~75 MB/frame. Trained on N ≤ 24. Weights gated, non-commercial. | Cheap all-frame exchange; does not reduce per-frame memory. |
| **FlashVGGT** https://arxiv.org/abs/2512.01540 | Global K/V compressed to ~81 tokens/frame. Frame 0, special tokens and keyframes kept at full resolution. The code shows 13 global blocks turned into frame attention. | 1000 frames: 38 s vs 386 s (H800). Memory barely drops. Dropping full-resolution frame 0 doubles pose error. | Keep the reference slot at full resolution, compress the rest. |
| **RetrieveVGGT** https://arxiv.org/abs/2605.09644 | Training-free. Layer-0 mean Q·K dot-product scores pick 48 context frames by "segment sampling" (a threshold on the score curve, then spread over high runs), which beats top-K. | Constant attention per frame. | Segment sampling might pick one frame per heartbeat (hypothesis). Pretrained Q·K encodes view overlap, not phase. |
| **Co-Me** https://arxiv.org/abs/2511.14751 | A distilled confidence predictor merges low-confidence 3×3 token groups; merged tokens are copied back out before the head. | 1.4–2× over flash-attention VGGT. Merging is ~10× less harmful than dropping. | Merge background tokens. Merging across phases would blur. |
| **ZipMap** https://arxiv.org/abs/2603.04385 | Global attention replaced by a test-time-training MLP state with a per-token learned write strength η. Can decode novel views from the state. | Linear time: 750 frames in 10 s vs 200 s. Novel views blurry. | A soft per-token write strength is a form of learned selection. |
| **Complet4R** https://arxiv.org/abs/2603.27300 | VGGT plus target/other aggregation tokens. Every frame's pixels are moved to target time *a*; the result is the union. | Endpoint beats offset. Full global attention (256 frames, 28.6 GB). | Same architecture as our reference slot. Writes all frames. |
| **V-DPM** https://arxiv.org/abs/2601.09499 | Target time taken by gathering a token from the chosen input frame. A 4-block adaLN-Zero decoder outputs each frame at its own time and at the target time. | adaLN beats additive conditioning. | Content-derived target, like ours. Cheap re-query per target. |
| **4RC** https://arxiv.org/abs/2602.10094 (ICML 2026) | Encode all frames once; per-frame time tokens learned with no timestamp. Source→target cross-attention decoder outputs a displacement. | Displacement beats absolute points. | Blind-to-t matches our information contract. |
| **Fus3D** https://arxiv.org/abs/2603.25827 | A 16³ grid of learned 3D queries cross-attends to VGGT tokens (layers 4/11/17/23), then a conv decoder outputs an SDF. | Quality improves up to 24 views. Over-smoothed. | Query decoder: no holes, any resolution, blur risk. |
| **IVGT** https://arxiv.org/abs/2605.16258 | Each 3D point is projected into the views and their features summed, plus a ray-depth embedding, then an MLP. | Blurrier than the pixel head. | Pull-style decoder. |

Full deep-read details and the 357-item catalogue are in the raw output: `temp/framesel/vggt_extensions_survey_raw.json` (gitignored).

## 2. Gaps no extension covers

- Learned, differentiable frame or content selection on the **output** side.
- Periodic dynamics with unknown phase.
- Training with gradients at ~10³ frames: everyone trains at ≤ 48 frames.
- Sparse, anisotropic 2D slice stacks: through-plane motion of more than one slice, isotropic super-resolution.
- Intensity targets without GT correspondence.
- Selection signals that encode phase rather than view overlap.

## 3. Related open thread (this session, not yet acted on)

- **Hole filling by a solve instead of a normalized average.** SVoRT (https://arxiv.org/abs/2206.10802) uses learned per-slice weights plus a differentiable weighted least-squares volume solve with the slice-thickness PSF, run as K = 3 conjugate-gradient iterations. The same unrolling idea appears in MoDL (https://arxiv.org/abs/1712.02862) and VarNet (https://arxiv.org/abs/1704.00447). Verified from the papers.
- **Measured on frozen diff1000** (40 test subjects, selector rank-1 frame; `temp/framesel/hole_decomp.json`). Heart squared error by voxel coverage:

| Voxels | Share of heart voxels | Share of heart squared error |
|---|---|---|
| Truly empty | 0.5% | 5% |
| Thin coverage (< 0.5) | 6.6% | 20% |
| Well covered | 93% | 75% |

  This grid only has the acquired planes, so it cannot show the value of extra frames for isotropic output.

## 4. Raw outputs

All in `temp/framesel/`:
- `multiframe_fusion_debate_raw.json` (docs/129)
- `all_frames_debate_raw.json`
- `in_model_reduction_raw.json`
- `holes_research_raw.json`
- `part_level_research_raw.json`
- `vggt_extensions_survey_raw.json`
