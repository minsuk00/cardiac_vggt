# 135 — Latent fusion: a shared 3D latent instead of global attention (E1 bolt-on head, E2 latent fusion)

**Naming:** the model is called **latent fusion** in prose. In code, run dirs and arm names it is still "trunk"
(`latent/trunk*.py`, `train_trunk*.py`, `temp/owned1/e2/trunk*`, arms `trunk8`/`trunk60`, branch
`exp/latent-trunk`); "trunk" = backbone, i.e. CardioStitch's aggregator. Below, "trunk" in a path, arm name or
table row means latent fusion.

> **TL;DR & takeaway**
> (2026-10-08 → 10-16. E1 and E2 were developed in worktrees `../vggt-latent` (`exp/shared-latent`) and
> `../vggt-latent2` (`exp/latent-trunk`); since 2026-10-16 both live on ONE branch, **`exp/latent-fusion`**
> (worktree `../vggt-latent-fusion`; `../vggt-latent2` is a symlink to it, kept for the jobs submitted from
> there), based on `exp/multiframe-writer` (whose `writer/`, `frame_selector/`, `tools/writer/` the eval code
> imports). Older paths below that say `vggt-latent` or `vggt-latent2` mean this worktree. Outputs are under
> `temp/owned1/{e1,e2,logs,figs}` = `/gpfs/accounts/jjparkcv_owned_root/jjparkcv_owned1/minsukc/vggt_latent_temp/`.)
> **Question:** can CardioStitch use MANY frames per plane (not one) without the cost of global attention growing
> as (N·P)², by fusing all frames into ONE shared per-plane 3D latent that is decoded directly to the target-phase
> volume?
> 1. **Yes, it works.** The target design (E2 **latent fusion**: the 24 global blocks are replaced by latent
>    write → latent 3D self-attention → gated read, then a 64² latent CNN decoder) trains stably, is
>    frame-permutation invariant, and improves with every extra frame.
> 2. **Under a physiological acquisition** (each plane = N CONSECUTIVE frames; the reference plane = its own
>    window with only the target frame marked), the 224-px trunk scores **25.42 / 26.36 / 28.26 dB heart PSNR at
>    N = 6 / 12 / 60** (one frame: ~19.5–20.4). EF at N=60 is the **best of any model here: EF MAE 3.5 pp,
>    slope 0.90, r 0.97, VTC NMAE 6.2 %**; single frame 41 pp, oracle 1.4 pp. No ghosting.
> 3. **N=60 PSNR is 0.9 dB below the same 224 architecture trained on random frames** (28.26 vs 29.14, both
>    given all 60 frames/plane; the reference-plane input change explains only ~0.1 dB, measured at step 4000).
>    Hypothesis, untested: the seq model never trained on windows > 12 frames. (The original goal's bar,
>    "N=60 ≥ 29.1", was E1's random-regime number — a different model and reference input, not a fair bar for
>    the seq regime.) **Random-frame (unphysiological) regime:**
>    the 224 trunk ties E1 (29.14 vs 29.10 at N=60) but has a lower EF slope (0.77 vs 0.89). The comparison is
>    confounded: E1 sits on the 518 model (frozen, with global attention) and the trunk on a 224 model. **The
>    518 trunk (the fair comparison, §13.6) beats E1 at every N** (26.98 / 28.14 / 28.76 / **29.49** vs
>    26.68 / 27.79 / 28.46 / 29.10 at N = 4 / 8 / 16 / 60), no ghosting, but its **EF slope is 0.81 vs E1's 0.89**
>    (EF MAE 3.1 vs 2.5) → **goal gate FAIL on EF slope** (significance not tested). Never run in the seq regime.
> 4. **Key lessons:** (a) latents need explicit positional addressing (RoPE + |Δp|² + |Δz| bias); without it,
>    cross-attention is uniform and output is flat grey. (b) A 37² token grid caps decoding at ~26–28.5 dB; a
>    64² latent with a raw-pixel conv stem reaches 34.6 dB on autoencode. (c) A one-episode overfit does not prove
>    a model works; always gate on held-out autoencode (gtae) before submitting. (d) Random frame subsets are not
>    a physical acquisition; only consecutive windows (or all 60) are.
> 5. **af60/hrv60 test split (seq trunk, all 60 frames):** heart PSNR **29.07 / 29.17 dB**, EF MAE **2.8 / 3.5 pp**,
>    slope 1.03 / 0.95, VTC NMAE 5.8 / 5.9 % (af60 / hrv60); N=8 26.3 / 26.6; one frame 21.2 / 21.3. AF costs
>    nothing measurable. 1.35 dB below the docs/134 writer (30.47) on PSNR, 3.1 dB above the selector. §10.
>    In the rand protocol (§10.1, 224 rand trunk) all frames: **29.70 / 29.64 dB vs E1 29.56 / 29.49 vs
>    CardioStitch 25.08 / 25.06**; EF MAE 3.4 / 3.2 vs 4.4 / 4.3 vs 5.4 / 6.2.
> 6. **More frames help every subject** (§13.1): N=1 → all frames +4.0 dB on af60 and hrv60, 20/20 subjects,
>    p = 2e-6. **Cost is linear in N** (§13.2): 224 trunk 8.8 s/volume at N=60 vs CardioStitch 224 34.3 s
>    (quadratic global attention); at N ≤ 4 CardioStitch is as fast or faster.
> 7. **Caveat on every af60/hrv60 EF/VTC number** (§13.3): targets are every 5th of the 60 frames (12 irregular
>    phases) and GT EF/VTC are computed from those same 12 GT volumes, not from the full curve.
> 8. **Running (2026-10-16):** 30k-step seq jobs comparing the current head (base) with heads that decode the trunk
>    latent (B, C); base leads at the latest val (§13.5).

## 0. Glossary (read first)

| Name | What it is |
|---|---|
| **CardioStitch** | The paper model: VGGT-1B aggregator (24 frame + 24 global attention blocks) + DPT point head → per-pixel Δ → splat. ONE frame per plane; slot 0 = reference plane showing the target-phase frame, marked by `camera_token[0]`/`register_token[0]`. 518 ckpt `scratch/logs/210823094_final518_diff1000_curated898/ckpts/checkpoint_last.pt`; 224 ckpt `scratch/logs/210823345_burst1noreg224dmax15_curatedv2/ckpts/checkpoint_last.pt`. |
| **N / K** | Frames per plane given to the model (K in training, N at eval). |
| **E1** | **Frozen** 518 CardioStitch aggregator run **once per frame** (pass k = frame k of every plane, the paper's normal input; global attention mixes the D planes *within* a pass only). The tokens of all passes are fused by a trained head (Latent64). Only the head trains. |
| **Latent64** | E1's head (`latent/model64.py`): one 64×64×256 latent per plane, 4 stages of windowed cross-attention to every frame's token map → windowed 3D self-attention → MLP, then a plain CNN decoder 64→256 that outputs the plane's target-phase image directly (no Δ, no splat). |
| **E2 / latent fusion** (code: "trunk") | The target design: CardioStitch with **all 24 global blocks removed**; in every block the frames write into a shared per-plane latent, the latent self-attends in 3D, and the frames read back (zero-gated). One pass over all N×D frames. Head = Latent64 initialised from E1. |
| **gtae** | "GT autoencode": the input frames ARE the GT target slices (K=1). An upper bound on what the decoder path can carry; the held-out gtae gate (≥ 30 dB) is mandatory before any job. |
| **oracle1** | Per plane, the single frame closest to the target (phase + breathing score). Uses information the model may not have; a ceiling, not a baseline. |
| **frame / frame0** | One frame per plane, no model: the floor. |
| **rand regime** | K frames per plane drawn uniformly at random from the 60-frame stream; the reference plane gets K copies of the target frame. **Unphysiological** (see §8). |
| **seq regime** | Each plane gets K CONSECUTIVE frames from a random start; the reference plane's window contains the target frame, and only that frame is anchored. Physiological. |
| **EF MAE** | `|dEF|` column in `ef_eval score`: mean absolute EF error, percentage points. |
| **VTC NMAE** | `NMAE%` column: mean over 12 target phases of |pred LV vol − GT LV vol|, divided by GT EDV (max of GT curve) ×100 (`latent/ef_eval.py:196`). |

## 1. Motivation and design history (Phase 0)

The user asked (session start) whether "splatting" is a representation, rejected Gaussian splatting, and wanted
to "use all the input frame's information without scaling the compute by a lot". Several subagent debates
(Fus3D arXiv 2603.25827, 3DShape2VecSet arXiv 2301.11445, VGGT-Ω, FlashVGGT, ZipMap, FastVGGT, LiteVGGT, TurboVGGT)
converged, after user pushback, on **the user's design: a shared 3D latent replaces global attention**:

- The expensive part of VGGT on many frames is global attention, (N·P)². Latent write + read is ~2·M·N·P, linear in N.
- Per block: frame attention → latent WRITE (latent queries cross-attend all frames' tokens) → latent 3D
  self-attention → frame READ (frames cross-attend the latent). ×24.
- Rejected by the user: running VGGT once per chunk plus a cheap motion model ("isn't the whole point of
  cardiostitch that we have this powerful model to do the motion estimation??"); per-frame DPT/DVF + splat
  ("many dvf will probably lead to blurring", can still have holes); oracle "copy" of the best frames ("that
  goes against the goal … to use information from necessary frames, not just … pick 4 frames").
- Decode **from the latent itself** with a 2D per-plane CNN ("why can't we just use 3d cnn upsampler from the 3d
  shared latent itself??"). Native z only; isotropic output is future work. No token downsampling.
- Train on few frames per plane, infer on many (as VGGT does), with log-N attention scaling.
- Initialise from the CardioStitch aggft checkpoint (not raw VGGT); write/read from its global-attention weights;
  read zero-gated so the trunk equals CardioStitch's frame path at init.
- Reference: the anchor tokens, as in the paper. No auxiliary phase loss. No z-banding (breathing reaches ~26 mm).
- Workspace rule from the user: "make sure you don't touch, or edit or overwrite any important code/data. you
  should work inside temp/."

## 2. Training/val data: the simulated 60-frame episode (`latent/train.py`)

Train and val are simulated from the gated curated-v2 cine (train/val splits of the 518 paper run's config);
the 30 val episodes are fixed (`Subjects(..., 30, seeded=True)`, rng `777 + i`), so every model in this doc is
scored on identical episodes (confirmed: psnr_frame0 = 20.21 for E1, the 224 trunk and CardioStitch).

- **`hrv_positions(D, F=60, rng)`** (`train.py:43`): per plane an independent beat sequence, beat length
  ~ N(1, 0.15) R-R (`afb._iid_gauss`), uniform stretch (`afb.pos_compress`), random start; DT = 1/12 R-R, so
  60 frames ≈ 5 beats. Positions are fractional phases mod 12. A regular integer rhythm made the oracle frame
  identical to the GT (60 dB); with HRV the oracle frame is ~37.5–40 dB.
- **`render_frac`**: a fractional phase = linear blend of the two bracketing gated phases (blend-then-reslice).
  **The 5 beats replay the same gated cardiac cycle** — no beat-to-beat anatomical variation; beats differ only
  in length (so sampled phases shift) and in breathing position.
- **`fd.sample_breathing`** (`frame_selector/data.py:43`): one amplitude and one tilted SI+AP direction per
  subject; per-plane start phase r0; r advances DT/T_BREATH per frame with **T_BREATH = 5 beats** (one breath
  over the 60 frames); Lujan cos^2n displacement, deform-then-reslice. Every input frame is breathing-shifted.
- **Reference and GT:** `ref` = the dataset's slot-0 (mid) plane; `f_ref` = a random frame of that plane; GT =
  the **unbreathed** volume at cardiac position `pos[ref, f_ref]` (all planes).
- **Information contract:** the model sees only pixels, z per frame, and the anchor flag. No t, no r, no frame
  order or timestamps (the trunk is frame-permutation invariant within a plane). The target phase is shown
  (anchored frame), never stated.
- **Loss:** L1 + 0.5 · heart-ROI L1 on the 256² canonical grid, native z.

## 3. E1 v1: latent + DPT, frozen trunk, oracle frames — FAILED (positional bug)

Worktree `../vggt-latent`, branch `exp/shared-latent`. Eval tools copied from `exp/multiframe-writer`
(`tools/writer/oracle_probe.py`, `writer/*`, `frame_selector/*`); reproduce the writer's per-bundle numbers
(docs/134 in that branch, `oracle_probe_v2`) to ≤ 3.2e-7 dB.

- `latent/model.py` `LatentDecoder`: D·1369 latent tokens (dim 1024, learned `pe2d` + Fourier z), 4 stages of
  cross-attention to trunk depth j + 3D self-attention + MLP; arms **paint** (copy of the trained DPT head per
  plane), **copy** (per-pixel softmax over the plane's K frames' native pixels), **gtae**. Oracle top-4 frames.
- Overfit of one episode passed (paint 18.9→27.9, copy 48.7, gtae 16.7→26.7 dB), unit tests (shape-only)
  passed, prove-it found nothing blocking; jobs 63704397/8/9 (6000 steps) were submitted.
- **Result on af60/hrv60 (n=40): gtae 18.54, paint 18.68, copy 36.85 dB.** gtae/paint were **flat grey**.
- **Root cause:** the latent cross-attention had no positional addressing. VGGT tokens carry little absolute
  position (RoPE), so a learned additive `pe2d` could not address them. Probe: own-key attention mass 0.0001
  (chance 0.00007), effective keys 12–15,057 = uniform/sinks. The one-episode overfit had hidden it
  (memorisation). **Lesson saved to memory: gate on held-out gtae before submitting; never call degenerate arms
  done.** ~10 GPU-h wasted.
- copy (36.85) was rejected by the user as frame selection, not fusion; ignore it.

## 4. E1 fix and decoder diagnosis

**Positional fix** (`latent/model.py` `Attn`): VGGT `RotaryPositionEmbedding2D(frequency=100)` on the patch grid
+ fixed per-head xy bias −g_h·|Δp|² (g = logspace(0, −3, heads)) + learned −b_h·|Δz| (log_b init
linspace(log 100, log 1); the first init 30→0.3 failed the own-plane test). flex_attention + `score_mod`
(learned-slope gradients needed per-(head,key) expanded copies: 21 s → 0.34–0.85 s). Tests 7/7 incl. dense
match and a locality fault case (222× chance with bias, 1× RoPE only).

| Gate / run (held-out val, 30 episodes) | Result |
|---|---|
| Locality | PASS: own-key mass 800–4300× chance, all stages |
| gtae ≥ 30 dB (`gate_gtae_rope_s3000`) | **FAIL: 25.5 dB**, anatomy right but blurred (σ ≈ 2–4 px) |
| Control: DPT reading trunk tokens directly (`ctrl_dpt_direct_s3000`) | 27.8 |
| DPT-direct, trunk unfrozen lr 1e-5 (`diag_unfreeze_s3000b`) | 28.45 |
| Latent gtae, trainable trunk (`gtae_trunk_s3000`) | 26.1 |
| DPT-direct + zero-init raw-pixel skip (`diag_skip_s3000`) | 42.3 (copies the answer in gtae) |
| One fixed episode, DPT-direct (`diag_overfit_direct_s2000b`) | 45.0 |

**Diagnosis:** not a bug. Every path that decodes only from the **37² token grid** lands at 26–28.5 dB on
held-out data (an architecture can memorise one episode to 45 dB); freezing the trunk costs only ~0.6–0.7 dB.
Literature agrees: decoders from frozen DINO features reach ~19–28.5 dB on ImageNet unless a pixel/texture
branch is added (RAE 18.9, DINO-SAE 26.2 with a conv stem, DINO-Tok 28.5).
The user also pointed out (correctly) that E1 froze CardioStitch and bolted the latent on after it, so E1 never
tested the target design.

**FineLatent** (bolt-on 64² conv branch, `--fine`): gtae 34.8 dB, sharp — PASS, but "very complicated" (user).

## 5. E1 Latent64 (unified 64² latent) and E1 rand

`latent/model64.py` `Latent64(dim=256, heads=8, stages=4, window=4, log_n, n_ref=5)`, 10.4 M params:
- per frame: trunk tokens at DPT layers 4/11/17/23 (LayerNorm+Linear each, summed, bilinear 37→64) + conv stem
  on the frame's native 256² pixels (1→32→64→256, two stride-2) + z Fourier embedding = one 64² token map;
- per plane: a 64² latent = learned init + position + z embedding (**no reference/image input**);
- 4 stages: windowed cross-attention to all frames (±4 cells xy, any z; RoPE + |Δp|² + |Δz| bias; flex
  BlockMask) → windowed 3D self-attention → MLP; CNN decoder (2 res blocks, upsample 64→256).

| Run | Result |
|---|---|
| gtae `u64_gtae_s3000` | **34.59 dB**, sharp — PASS (this is the "gtae 34.6" reference) |
| paint, oracle top-4 `u64_paint_s3000` | 32.59 (oracle frame 37.55) — gate A FAIL; also breaks the info contract |
| one-volume overfit `u64_gtae_overfit_s2000` | 45.5 |

**E1 rand** (the non-oracle arm, `temp/owned1/e1/u64_rand_s10000`, local, 10k steps, ~3.6 s/step, 21.6 GB):
K ~ U{2..8} uniform random frames per plane, `cand[ref] = f_ref` (K copies), log-N write scaling
(logit × log(c·K)/log(c·n_ref), c = (2w+1)²). Frame-permutation invariance test with fault case passes; oracle
top-1 appears at chance rate (no oracle leak).

| N (random) | 4 | 8 | 16 | 60 |
|---|---|---|---|---|
| E1 rand heart PSNR | 26.68 | 27.79 (val) | 28.46 | **29.10** (29.7 s/vol, 24.4 GB) |

EF/VTC (`latent/ef_eval.py`; 30 val subjects, GT EF 58.7 %):

| Arm | EF | EF MAE | slope | r | bias | VTC NMAE % | Dice LV ED/ES |
|---|---|---|---|---|---|---|---|
| E1 rand8 | 56.8 | 4.1 | 0.84 | 0.88 | −0.9 | 5.9 | 0.928 / 0.897 |
| E1 rand16 | 59.4 | 3.1 | 0.91 | 0.94 | +0.8 | 6.1 | 0.933 / 0.907 |
| **E1 rand60** | 58.4 | **2.5** | **0.89** | 0.96 | −0.3 | **5.6** | 0.941 / 0.920 |
| frame (1 random) | 17.3 | 42.5 | 0.61 | 0.58 | −42.5 | 18.9 | 0.739 / 0.652 |
| oracle1 | 58.4 | 1.4 | 0.98 | 0.99 | −0.2 | 1.4 | 0.979 / 0.952 |

## 6. E2: latent fusion (target design)

Developed in worktree `/home/minsukc/vggt-latent2`, branch `exp/latent-trunk` (on main 6e6d6e6, untracked); now
committed on `exp/latent-fusion`, worktree `/home/minsukc/vggt-latent-fusion`.
Symlinks recreated by hand: `temp`, `scratch`, `data`, `evaluation/{volumes,checkpoints,comparison_figures}`.

### 6.1 Architecture (`latent/trunk.py` `LatentTrunk`; `trunk_opt.py` compiled; `trunk_g.py` any grid size)

- Start from the CardioStitch aggft ckpt; `global_blocks` → `self.mix`, global attention deleted.
- Per block i: **frame attention** (unchanged) → **WRITE**: per-plane latent (D × 37² × 1024 at 518; 16² at 224)
  cross-attends all N·D frames' patch tokens, using `mix[i]`'s norm1/qkv/q,k-norm/RoPE/proj/ls1, then
  norm2+MLP+ls2 → **latent 3D self-attention** (same weights) → **READ**: frames cross-attend the latent,
  residual × `gate[i]` (zero-init). Write/self/read share the global block's weights (no new params besides gates).
- Attention mask: xy window w=3 on the patch grid, any z; fixed per-head |Δz| slopes (geometric 100→1; a
  learned slope cost 33 % of step time); log-N scale on the write.
- Latent init: mean of each plane's frames' patch tokens + `lat0`.
- Reference: anchored frames get index-0 camera/register tokens (rand regime: all K frames of the reference
  plane; seq regime: only the target frame).
- Head: Latent64 initialised from `temp/owned1/e1/u64_rand_s10000/last.pt`, fed cat(frame_out, after_read)
  at layers 4/11/17/23 via its `proj[j]` (`head_kv`).
- Trainable: write/read/latent/head lr 2e-4; frame blocks 1e-5; patch_embed frozen. AdamW wd 0.05, OneCycle
  (pct_start 0.05). 615.2 M trainable at 518.
- Engineering: flex compiled with `dynamic=True`; bf16 between blocks; per-block activation checkpointing;
  chunked read and norm/RoPE for N=60; `torch._dynamo.reset()` after K>16 eval forwards (dynamo kept ~13 GB of
  traced tensors alive). `last.pt` (weights+optimizer+sched+rng, 7.4 GB) atomic save; SIGUSR1 → save → requeue.

### 6.2 Tests and gates (all pass before any job)

`tests/test_trunk.py` (6), `test_trunk_g.py` (9, incl. equality with `trunk.py` at grid 37),
`test_trunk_seq.py` (2), `test_latent.py`:
- shapes/grad (mix + frame blocks get grads; patch_embed and fixed slopes don't);
- read gate zero at init (< 1e-5 difference; gate=1 > 1e-3);
- frame-permutation invariance for K = 2, 3, 5 (fp32, atol 1e-4) with a cross-plane-swap fault case that fires;
- seq: single-anchor invariance with a moved-anchor fault case (needed `camera/register_token.normal_()`
  because fresh tokens have std 1e-6);
- no-oracle check on real data (oracle top-1 at chance rate).

| Gate | 518 | 224 | Required |
|---|---|---|---|
| One-episode overfit | 40.5 (`overfit_rand_k2_s1500`) | 37.2 (`g224_overfit_b`) | ≥ 35 |
| gtae held-out val | 36.2 (`gtae_s2000b`) | 33.5 (`g224_gtae`) | ≥ 30 |
| Cost D=20, K=8 | 97 s/step eager, 35 s compiled; 32–34 GB | 9.4 s/step, 13.2 GB | ≤ 44 GB |

### 6.3 Runs (all spgpu2, `--account=jjparkcv_owned1`, l40s, 5 cpu, 48g, requeue + SIGUSR1)

| Job | Script | Out (`temp/owned1/e2/`) | Res | Regime | s/step | Val (N=8 or 12) at 2k/4k/6k/8k/10k | Status |
|---|---|---|---|---|---|---|---|
| 63850358 | `e2_latent_trunk.sh` | `trunk_rand_s10000` | 518 eager | rand K∈2..8 | ~12.8 | 26.61 / 27.52 / 27.82 / 28.01 / – | running at 9150 on 2026-10-14 |
| 63890265 | `e2_latent_trunk_opt.sh` | `trunk_opt_rand_s10000` | 518 compiled | rand K∈2..8 | ~9.0 | 26.68 / 27.60 / 27.88 / 28.05 / **28.14** | done, evaluated (§13.6) |
| 63898498 | `e2_latent_trunk_224.sh` | `trunk224_rand_s10000` | 224 | rand K∈2..8 | ~2.8 | 25.96 / 26.90 / 27.16 / 27.52 / 27.66 | done, evaluated (§7) |
| 63929530 | `e2_latent_trunk_224seq.sh` | `trunk224seq_s10000` | 224 | **seq** K∈2..12 | ~3.6 | (N=12) 24.12 / 24.74 / 25.44 / 26.20 / 26.36 | done, evaluated (§9) |
| 64055938 | `latent/e2_latdec.sh` ARM=base | `seqbase_s30000` | 224 | seq, 30k steps | – | (N=12) §13.5 | running |
| 64057848 | `latent/e2_latdec.sh` ARM=B | `latdecB_s30000` | 224 | seq, 30k steps | – | (N=12) §13.5 | running |
| 64064401 | `latent/e2_latdec.sh` ARM=C | `cleanC_s30000` | 224 | seq, 30k steps | – | (N=12) §13.5 | running |
| 64068024 | `latent/e2_timing.sh` | log `temp/owned1/logs/slurm_e2_timing_64068024.log` | 224 | timing only | – | §13.2 | done |

Why 518 is slow: CardioStitch trains at 0.145 s/image; the trunk processes ~50 images/step (rand K̄ 4.7 ×
D̄ 10.9) at ~0.25 s/image (eager). The 224 model was the user's idea to make runs affordable. Without global
blocks the trunk forward alone is ~2× faster than CardioStitch's (D=20: 2.59 → 1.17 s).

## 7. Random-regime results (224 trunk vs E1 vs CardioStitch)

Same 30 val episodes; heart PSNR (dB):

| Model | N=1 | N=4 | N=8 | N=16 | N=60 | s/vol at N=60 |
|---|---|---|---|---|---|---|
| frame (no model) | 20.21 | | | | | |
| CardioStitch 518 (1 frame/plane + ref) | 23.48 | | | | | |
| CardioStitch 224 | 23.01 | | | | | |
| E1 rand (518 frozen + Latent64) | | 26.68 | 27.79 | 28.46 | 29.10 | 29.7 |
| **Trunk 224** | | 26.42 | 27.66 | 28.48 | **29.14** | **16.8** (20 GB) |
| **Trunk 518** (compiled, §13.6) | | **26.98** | **28.14** | **28.76** | **29.49** | 32.5 (30 GB) |
| gtae / oracle1 | | | | | 34.6 / 37.55 | |

EF (30 subjects):

| Model | EF MAE | slope | r | VTC NMAE % |
|---|---|---|---|---|
| CardioStitch 518 (1 frame/plane) | 6.1 | 0.87 | 0.91 | 8.5 |
| E1 rand8 / rand60 | 4.1 / **2.5** | 0.84 / **0.89** | 0.88 / 0.96 | 5.9 / 5.6 |
| Trunk 224 rand8 / rand16 / rand60 | 4.6 / 4.1 / 3.5 | 0.78 / 0.76 / 0.77 | 0.90 / 0.90 / 0.92 | 6.1 / 6.2 / 6.2 |
| **Trunk 518** rand8 / rand60 (§13.6) | 3.7 / 3.1 | 0.82 / 0.81 | 0.90 / 0.93 | 5.7 / 5.6 |

Goal gate (PSNR(N=60) ≥ 29.1 AND EF slope ≥ E1's AND no ghosting): 224 trunk **FAIL on EF slope**; PSNR ties E1;
no ghosting (`e2/figs/allz_N60_val{0,1}.png`). 518 trunk: also **FAIL on EF slope** (0.81 vs 0.89) with PSNR
+0.39 dB over E1 and no ghosting (§13.6).

**Fairness caveat (important):** trunk 224 vs E1 confounds the architecture with input resolution (224 vs 518;
CardioStitch alone loses ~0.5 dB from 518 → 224) and with global attention (E1 keeps the paper's frozen global
attention within each pass; the trunk has none). Trunk 518 vs E1 is nearly fair (same resolution, init, regime,
episodes, 10k steps; but the trunk's head starts from E1's trained head, ~20k vs 10k head steps). It beats E1 at
every N evaluated (§13.6).

## 8. Why the random regime is wrong, and the seq regime

The user identified (2026-10-14):
1. In the rand regime the reference plane got **K identical copies** of the target frame (`cand[ref] = f_ref`
   fills the row), while every frame — including the reference — is breathing-shifted, so its neighbours should
   be different frames.
2. Random frames from 5 beats are unphysiological: a scanner acquires **consecutive** frames per plane. The earlier
   claim "N ≈ scan time" was wrong for random draws; only N=60 (all frames) was physical.
3. The decoder only decodes the latent; the reference reaches it only through the anchored frame's tokens in
   the trunk (`trunk_g.py:140–143`). **Correction (2026-10-15):** the first half is wrong. The Latent64 head
   does NOT decode the trunk latent: it cross-attends every frame's tokens (cat(frame_out, after_read) at blocks
   4/11/17/23) plus a conv stem on every frame's raw pixels and builds its own 64² latent; the trunk latent
   reaches the output only through the gated read into those frame tokens. Arms A/B/C (§13.5) test decoding
   the trunk latent directly.

User decision: test the target design only (no further E1/CardioStitch comparisons), a separate 224 job, and do
not touch the running jobs. Window choice (user): **train K ~ U{2..12}, eval N = 6 / 12 / 60.**

`latent/train_trunk_seq.py` (monkeypatches `L.oracle_episode`, `TT.build_inputs`):
- each plane: `start ~ U[0, 60−K]`, `cand = start + arange(K)`;
- reference plane: start chosen so that the window contains f_ref (`tslot = f_ref − start`, asserted);
- `is_ref` = only frame `ref·K + tslot`. GT and everything else unchanged.
Data checks on 6 val subjects × K ∈ {2, 6, 12, 60}: contiguous windows, exactly one anchor equal to the target,
other reference-window frames differ, no oracle info. Overfit/gtae not re-run (architecture unchanged).

## 9. Seq-regime results (224 trunk, job 63929530, step 10000)

| N consecutive frames/plane | Heart PSNR | frame (1 frame/plane) | s/vol | GPU mem |
|---|---|---|---|---|
| 6 (half beat) | **25.42** | 20.40 | 1.35 | 7.4 GB |
| 12 (one beat) | **26.36** | 19.50 | 1.82 | 10.0 GB |
| 60 (five beats) | **28.26** | 19.74 | 16.3 | 20.1 GB |

**N=1 = exactly CardioStitch's input** (2026-10-15; `latent/scripts/eval_n1_csframes.py`: per plane the first
frame of the K=8 random draw, reference plane = f_ref, identical to `cs_val224`; single-frame floor 20.2119
matches exactly): **seq trunk 24.23 dB vs CardioStitch 224 23.01 (+1.2 dB)**, although the trunk never trained
on K=1. Mean of 30 only (no paired test); PSNR only, no EF. Out: `e2/trunk224seq_final_evalN1_csframes`.

Within-window oracle (best single frame inside each plane's window): K=6 22.29, K=12 23.13, K=60 37.55
(`latent/scripts/oracle_window.py`). At N ≤ 12 the model beats the best frame it could pick, i.e. it is
information-limited (one beat ≈ one breathing position). At step 4000, N=60 was only 26.15 (26.03 with the old
reference plane, so the reference handling was not the cause); it reached 28.26 by step 10000 — the gap was
mostly undertraining. Whether training on longer windows would help N=60 is untested.

EF/VTC (`latent/ef_eval_seq.py`: each non-reference plane has a fixed N-window; for each of 12 target phases the
reference window is centred on the target frame, only it anchored):

| Arm | EF | EF MAE | slope | r | bias | VTC NMAE % | Dice LV ED / ES | MYO ES |
|---|---|---|---|---|---|---|---|---|
| frame | 17.6–21.4 | 41–42 | 0.22–0.64 | 0.15–0.50 | −37…−41 | 17.6–18.8 | ~0.71 / ~0.67 | ~0.6 |
| trunk N=6 | 53.3 | 9.1 | 0.66 | 0.68 | −5.4 | 8.0 | 0.876 / 0.856 | 0.809 |
| trunk N=12 | 54.8 | 6.2 | 0.79 | 0.89 | −3.9 | 7.1 | 0.907 / 0.884 | 0.836 |
| **trunk N=60** | 56.3 | **3.5** | **0.90** | **0.97** | −2.4 | **6.2** | 0.932 / 0.916 | 0.890 |
| oracle1 | 58.4 | 1.4 | 0.98 | 0.99 | −0.2 | 1.4 | 0.979 / 0.952 | 0.947 |

**12-phase heart PSNR on the EF dumps** (30 subjects × 12 targets = 360 volumes, `in/psnr.json`; prefer these
over the 1-target val): frame ~20.0, trunk N=6 24.86, N=12 25.93, **N=60 27.38**, oracle1 35.7.

**Val subset composition (caveat for every val number in this doc):** the fixed 30-subject subset
(`Subjects(make_ds(cfg, "val"), 30, seeded=True)`) is 13 CMRx2023, 11 ACDC, 4 CMRx2025, 2 M&Ms, **0 CMRx2024,
0 MIITT** — not representative of the val split. EF/VTC GT = the gated cine (unbreathed) at the reference frame's
fractional position; inputs = the simulated 60-frame episode, not af60/hrv60.

Agreed checks (user, 2026-10-14): beats single frame ✅ (+5–8.5 dB); improves with N ✅; N=60 ≥ ~29.1 ❌
(28.26 — but 29.1 is E1's random-regime number, not comparable: E1 is 518 with frozen global attention and its
reference plane at N=60 was 60 copies of the target frame. The like-for-like gap is vs the rand-trained 224
trunk: 28.26 vs 29.14 on all-60 input, −0.9 dB); healthy EF ✅ (slope 0.90, best of all models here); no ghosting ✅
(`e2/figs/allz_seq_N60_val{0,1}.png`; slightly blurrier at basal planes than the rand trunk).

VTC observations (`ef_trunk224seq_final_n60/figs/vtc.png`; causes not checked): ~4 subjects (MNMs B2G5R2,
D4N6W6, CMRx23 P022, ACDC 060) contract ~1 phase early; ~6 have clipped ED peaks at N ≤ 12; ACDC_patient020
(low EF ~25 %) is wrong at every phase, possibly unreliable segmentation (guess).

## 10. Final test: af60 + hrv60 (test split) — seq trunk

`latent/eval_af60_seq.py` (new): 40 bundles (`scratch/interp/eval60/*_{af60,hrv60}/out/*`, 20 test subjects ×
2 rhythms), 12 targets = every 5th reference frame (as `tools/writer/oracle_probe.py`), mask = heart_pad10 &
content, `P.psnr`. Non-reference planes: a fixed 8-frame consecutive window (seed = manifest seed), or all 60;
reference plane: its window centred on t, only t anchored. Arms `frame`, `trunk8`, `trunkall`. Output
`temp/owned1/e2/af60seq_final`; EF via `run_seg.sh` + `ef_eval score --cohort-suffix {af60,hrv60}`. E1 and
CardioStitch were not run here (user: only the target design matters; `latent/eval_af60_rand.py` exists for them,
in the rand regime).

**Results (2026-10-15, n = 20 subjects per rhythm, all 40 bundles).** Heart PSNR (`psnr_summary.json`) and
EF/VTC (`score2_{af60,hrv60}/summary.txt`, figs `figs2_*/vtc.png`):

| rhythm | arm | heart PSNR | EF MAE (pp) | slope | r | bias | VTC NMAE % | Dice LV ES |
|---|---|---|---|---|---|---|---|---|
| af60 | frame | 21.19 | 40.8 | 0.19 | 0.23 | −40.7 | 19.8 | 0.646 |
| af60 | trunk8 | 26.28 | 7.4 | 0.87 | 0.88 | −5.5 | 7.8 | 0.876 |
| af60 | **trunkall** | **29.07** | **2.8** | **1.03** | **0.96** | −0.2 | **5.8** | **0.938** |
| hrv60 | frame | 21.30 | 41.3 | 0.07 | 0.21 | −40.9 | 18.4 | 0.669 |
| hrv60 | trunk8 | 26.59 | 6.2 | 0.87 | 0.89 | −4.6 | 7.1 | 0.864 |
| hrv60 | **trunkall** | **29.17** | **3.5** | **0.95** | **0.94** | −0.4 | **5.9** | **0.934** |

GT EF: af60 59.6 %, hrv60 58.3 %. `frame` = each plane's window-first frame (reference plane = t), i.e. scattered
phases, so its EF is meaningless (≈ flat curve); it is the "no fusion" floor.

- **af60 ≈ hrv60** (Δ ≤ 0.3 dB, EF MAE 2.8 vs 3.5): an irregular rhythm the model never trained on costs nothing
  measurable.
- **Improves with N** on both: +5.1 dB frame→8, +2.8 dB 8→60; EF MAE 7.4/6.2 → 2.8/3.5.
- VTC figure (`figs2_af60/vtc.png`, viewed): trunkall tracks GT over the 12 targets in 19/20 subjects. The failure
  is **ACDC_patient106** (dilated LV, GT EDV ~265 mL, small stroke): trunkall is flat ~260 mL, so its EF is ~0.
- **Ghosting check (test, viewed):** `af60seq_final/figs_allz/allz_*.png` (every z plane; GT / frame / trunk8 /
  trunkall / |trunkall−GT|) for acdc_af60 s000 t01, cmrx2023_af60 s009 t00, mnms_hrv60 s037 t01,
  cmrx2024_hrv60 s020 t02, rendered from the `ef_in` NIfTIs (`latent/scripts/allz_af60.py`). **No ghosting or double
  edges in trunkall**; it is mildly soft. trunk8 is heavily blurred on some planes (e.g. acdc z2–z3/z5, mnms z7–z8),
  presumably planes whose 8-frame window falls mid-breath (not measured). Residual error sits on edges, plus one
  LV-cavity-size miss (mnms z2).
- **vs writer/selector (docs/134, same bundles/targets/mask; NOT re-run here):** writer 30.47, selector 25.98,
  oracle pick 31.46 dB (pooled af60+hrv60). Latent fusion all-frames ≈ 29.12 pooled: **−1.35 dB vs the writer,
  +3.1 dB vs the selector**. EF MAE ≈ 3.2 pooled vs the writer's 3.97 (docs/134; I did not check that its EF
  protocol is identical, so treat this EF comparison as indicative only).
- Scoring gotcha: `eval_af60_rand.finalize`'s `ef_manifest.json` omits the `gt` arm, so `ef_eval score` crashes at
  the summary (`KeyError: 'gt'`, after `rows.json` is written). Scored with `latent/scripts/score_with_gt.py`
  (patches `json.load` to prepend `gt` to each subject's arms) into new dirs `score2_*`/`figs2_*`; the crashed
  `score_*` dirs are left as is.

### 10.1 Rand-protocol af60/hrv60 test: 224 rand trunk vs E1 rand vs CardioStitch (the goal's original final test)

`latent/scripts/af60rand.sh` → `latent/scripts/eval_af60_rand224.py --trunk temp/owned1/e2/trunk224_rand_s10000/best.pt --e1
temp/owned1/e1/u64_rand_s10000/last.pt --cs`; out `temp/owned1/e2/af60rand_final` (`psnr_summary.json`,
`score_{af60,hrv60}/summary.txt`). Same 40 bundles / 12 targets / mask as §10. Rand protocol: the reference plane
gets copies of the target frame (all anchored); non-reference planes N=8 random frames or all 60. CardioStitch =
518 paper model, 1 frame/plane + reference. E1 is 518; the trunk is 224 (resolution confound, §7).

| rhythm | arm | heart PSNR | EF MAE | slope | r | bias | VTC NMAE % | Dice LV ES |
|---|---|---|---|---|---|---|---|---|
| af60 | frame | 21.38 | 43.8 | 0.25 | 0.49 | −43.8 | 18.1 | 0.687 |
| af60 | CardioStitch | 25.08 | 5.4 | 0.84 | 0.88 | +0.1 | 6.2 | 0.868 |
| af60 | E1 N=8 | 28.55 | 3.6 (n=19) | 1.06 | 0.94 | +0.4 | 5.8 | 0.877 |
| af60 | trunk N=8 | 28.40 | 4.4 | 1.05 | 0.94 | −1.7 | 5.6 | 0.905 |
| af60 | E1 all | 29.56 | 4.4 | 1.09 | 0.95 | +3.0 | 5.3 | 0.923 |
| af60 | **trunk all** | **29.70** | **3.4** | 1.06 | 0.95 | +1.5 | 5.7 | **0.934** |
| hrv60 | frame | 21.46 | 40.5 | 0.26 | 0.55 | −40.5 | 17.5 | 0.694 |
| hrv60 | CardioStitch | 25.06 | 6.2 | 0.72 | 0.81 | +1.2 | 6.2 | 0.857 |
| hrv60 | E1 N=8 | 28.57 | 5.0 | 1.04 | 0.92 | −0.4 | 5.7 | 0.906 |
| hrv60 | trunk N=8 | 28.52 | 4.5 | 0.99 | 0.93 | −2.1 | 5.8 | 0.914 |
| hrv60 | E1 all | 29.49 | 4.3 | 1.09 | 0.95 | +2.6 | 5.4 | 0.917 |
| hrv60 | **trunk all** | **29.64** | **3.2** | 1.02 | 0.96 | +0.9 | 5.8 | **0.931** |

- Trunk ≈ E1 on PSNR (±0.15 dB), better EF MAE with all frames; both ≈ +4.5 dB over CardioStitch. af60 ≈ hrv60.
- On test the EF slopes are ≈ 1 for both (E1 slightly higher, with a +2.6–3.0 pp bias); the val EF-slope gap
  (§7) does not reappear as a worse EF MAE here. No significance tests.
- **518 trunk on this test: stopped at 4 of 40 bundles** (2026-10-16, user: not needed for the verdict; ~7 h at
  32 s/volume). Partial out `temp/owned1/e2/af60rand_518` (log `e2_af60rand518.log`, no scores). Mean of the 4
  ACDC af60 bundles (n = 4, indicative only), all frames: 518 trunk 26.41, 224 trunk 25.41, E1 25.46 dB.

## 11. Open items / next steps

1. ~~Evaluate the 518 trunk~~ — done 2026-10-15/16 (§13.6). Its af60/hrv60 test was stopped at 4/40 subjects
   (user: not needed). Job 63850358 (eager twin) status not rechecked.
2. A seq-regime trunk at 518 (needs a go; ~9 s/step compiled).
3. Longer training windows (K up to 60 or a mix) for N=60; the early-contraction timing in ~4 subjects.
4. Gated write (content-based per-frame bias; designed, never implemented); isotropic output (future).
5. Real beat-to-beat variability is not in the training sim (same cycle replayed); af60 / real RT data test it.
6. **Train on random subsets, infer on consecutive frames? (hypothesis, 2026-10-15 discussion).** At N=60 every
   non-reference plane gets the same 60 frames under both protocols, yet the seq-trained 224 trunk scores 28.26 vs
   the rand-trained 224 trunk's 29.14 (val). Differences: (a) training sampling, random subsets vs consecutive
   windows; (b) K range, 2..8 vs 2..12; (c) the eval reference plane (K copies of f_ref, all anchored, vs its
   real frames with only the target anchored), measured ≈ 0.1 dB at step 4000 (§8). So ≈ 0.8 dB is attributed
   to training. Proposed mechanism (unmeasured): ≤ 12 consecutive frames span ≤ 1 beat and ≈ 0.2 breath, so the
   seq model never sees one plane's frames at different breathing depths, while random subsets span the whole
   breath, which is closer to N=60. If true, random-subset (or long-window) training is the better recipe even for
   physiological (consecutive) inference. **Test (eval only, no training, ~2–3 h local):** the rand-trained 224
   trunk (`trunk224_rand_s10000/best.pt`) under the seq protocol (`latent/ef_eval_seq.py` / seq val: consecutive
   windows, real reference-plane frames, only the target anchored) at N = 6 / 12 / 60, vs 25.42 / 26.36 / 28.26.
   The af60/hrv60 rand-protocol test (`af60rand_final`) does not settle it: its reference plane gets copies of t.
7. **xy window size was never chosen deliberately or ablated.** The goal specified an xy window; the size w = 3
   (7×7 patches, `--window 3`) was the default carried over from `latent/trunk.py` / E1 and was not flagged to the
   user. In patch units it is ±29 mm at 518 (37² grid) but ±67 mm at 224 (16² grid, 7 of 16 patches), so the two
   resolutions differ physically. Full attention at 224 (`--window 16`) is estimated (not measured) at ~5× the
   write/read attention cost, ~1 s/volume at D=20, N=60 — affordable. Risk: with no window, locality rests on
   RoPE alone over ~300k keys (E1 showed unaddressed cross-attention goes uniform → flat output). User decision
   (2026-10-15): keep w = 3 for now.

**Invalid / superseded outputs (do not cite):** E1 v1 gtae/paint/copy (positional bug); `u64_paint_s12000`
(stopped at step 675); `diag_unfreeze_s3000` (killed); `gtae_s2000` (OOM); `g224_overfit` (wrong `--eval-n`);
all `smoke_*`.

## 12. How to reproduce (from `/home/minsukc/vggt-latent-fusion`, svr env, on a GPU node)

```bash
# tests
python -m pytest tests/test_latent.py tests/test_trunk.py tests/test_trunk_g.py tests/test_trunk_seq.py
# train (seq, 224) — submit from the worktree root, account explicit
unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 sbatch/e2_latent_trunk_224seq.sh
# eval PSNR at N (copy ckpt + args.json to /tmp first; ef dumps need args.json next to the ckpt)
python -m latent.train_trunk_seq --arm rand --eval-ckpt /tmp/x/best.pt --eval-n 60 --out temp/owned1/e2/<new>
# EF/VTC
python -m latent.ef_eval_seq --ckpt /tmp/x/best.pt --ns 6,12 --out <dir>/in
bash evaluation/src/engine/run_seg.sh <dir>/in <dir>/seg
python -m latent.ef_eval score --inp <dir>/in --seg <dir>/seg --out <dir>/score --figs <dir>/figs
# af60/hrv60
python -m latent.eval_af60_seq --trunk /tmp/x/best.pt --out <dir>; python -m latent.eval_af60_seq --finalize --out <dir>
```
Gotchas: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for N=60 (fragmentation OOM); `--steps` ≥ 60
(OneCycle); overfit runs need `--eval-n` = K; never wait on jobs with `pgrep -f`; `squeue` can time out —
use `sacct` and treat empty output as "still running".

## 13. 2026-10-15/16 additions

### 13.1 N=1 on af60/hrv60 and paired per-subject check (seq 224 trunk)

N=1 (`latent.eval_af60_seq --n 1 --skip-all`, `latent/scripts/af60seq_nsweep.sh`; out `temp/owned1/e2/af60seq_N1`):
one consecutive-window frame per non-reference plane, reference plane = t. Same model, only N differs.

| N | heart PSNR af60 / hrv60 | EF MAE | slope | VTC NMAE % |
|---|---|---|---|---|
| 1 | 25.00 / 25.14 | 8.6 / 9.7 | 0.87 / 0.78 | 9.5 / 8.6 |
| 8 | 26.28 / 26.59 | 7.4 / 6.2 | 0.87 / 0.87 | 7.8 / 7.1 |
| all (60) | 29.07 / 29.17 | 2.8 / 3.5 | 1.03 / 0.95 | 5.8 / 5.9 |

(`frame` at N=1 = 21.35 / 21.54: no-model floor; N=8/all rows = §10.)

Paired per subject (`latent/scripts/paired_nsweep.py`, Wilcoxon signed-rank, n = 20 per rhythm):
- PSNR N=1 → all: **+4.07 (af60) / +4.03 (hrv60) dB, 20/20 subjects improve on both**, smallest gain +2.45 dB,
  p = 2e-6.
- |dEF| N=1 → all: better in 16/20 (af60) and 15/20 (hrv60).
- |dEF| N=1 → 8: not significant on af60 (9/20 better, p = 0.6).

Figure: `temp/owned1/figs/table_latent_fusion_nsweep_af60_v3.png` (af60 only: N, PSNR, EF MAE, VTC NMAE,
inference s/volume; `latent/scripts/table_nsweep.py`). `_v1`/`_v2` are superseded (EF slope column / contaminated
timing).

### 13.2 Inference time vs N (224, idle L40S, job 64068024)

`latent/time_nsweep.py` (trunk on the largest val subject, D=15; trunk and head timed separately; median of 3
after warm-up) and `latent/time_cs.py` (CardioStitch 224 forward on synthetic inputs of the same shape, bf16),
run by `latent/e2_timing.sh`. Seconds per volume (= one target phase; a 12-phase cine ≈ 12×):

| N | latent fusion (trunk + head) | CardioStitch 224 |
|---|---|---|
| 1 | 0.22 (4.5 GB) | 0.11 (4.1 GB) |
| 2 | 0.34 | 0.24 |
| 4 | 0.61 | 0.59 |
| 8 | 1.16 | 1.50 |
| 16 | 2.27 | 4.00 |
| 30 | 4.32 | 10.75 |
| 60 | **8.83** (21.3 GB) | **34.31** (19.0 GB) |

Latent fusion is ≈ linear in N (all attention is frame-local or windowed against a fixed-size latent);
CardioStitch's global attention over all N·D frames is quadratic. The first local timing run was contaminated by a
concurrent nnU-Net job on the same GPU (discarded). The `s/vol` columns in §7/§9 come from the eval loop (not an
idle GPU, includes overhead), e.g. 16.8 s vs 8.83 s here for the 224 trunk at N=60; use this table for scaling.
CardioStitch 518 for reference (docs/120): ~0.68 s/volume at N=1.

### 13.3 Caveat: every-5th-frame targets and EF ground truth (all af60/hrv60 numbers)

The af60/hrv60 protocol (inherited from `tools/writer/oracle_probe.py`, `--step 5`) reconstructs 12 targets =
every 5th reference-plane frame of the 60-frame stream, i.e. 12 irregular cardiac phases, not the 12 gated phases.
GT EF/VTC are computed (nnU-Net) from the 12 GT volumes at those same frames; ED/ES = argmax/argmin of that sampled
curve. GT EF is therefore approximate (ED/ES can be missed between samples), and the same sampling is applied to
every arm (comparisons between arms remain like-for-like). Not checked: EF against the gated cine's true EF,
or all 60 targets (`--step 1`).

### 13.4 Visuals (all viewed)

- **Gated 12-phase cine, CMRx23_Test_P005 (hrv60 bundle), seq 224 trunk** — `latent/scripts/cine12_gif.py`, out
  `temp/owned1/e2/cine12_P005_v2/{vols.npz,psnr.json}`, GIF `temp/owned1/figs/gif_cine12/CMRx23_Test_P005_cine12.gif`
  (+ `_first.png`). Uses the bundle's `breath` (12 gated phases with breathing) as inputs and `gt` (12 phases):
  per non-reference plane N cyclic consecutive phases from a random start (manifest seed); reference plane window
  centred on t, only t anchored. Mean heart PSNR over 12 phases: **N=1 26.18, N=6 26.99, N=12 27.51 dB**. All
  reconstructions are visibly blurrier than GT, including at the reference plane. (`cine12_P005` holds a truncated
  npz from an interrupted run — ignore.)
- `temp/owned1/figs/gif_nsweep4/*.gif`: 10 subjects, every-5th targets (§13.3), N sweep.
- `temp/owned1/e2/gif_step1_n8all`: partial, stopped (superseded by the gated cine).

### 13.5 Head decodes the trunk latent: arms A / B / C (after the §8 correction)

Arms in `latent/e2_latdec.sh` (seq 224 recipe, K~U{2..12}, 30k steps, val every 2000 at N=12):
- **A** (`latent/train_trunk_latdec.py`, `LATDEC_FINE=0`): head reads ONE map per plane = proj(trunk latent at
  blocks 4/11/17/23), upsampled 16² → 64²; no per-frame tokens.
- **B** (`LATDEC_FINE=1`): A + per-plane pixel fine path (per 64² cell, softmax over that plane's K frames of
  raw-pixel conv features, zero-init output projection; B == A at init).
- **C** (`latent/train_trunk_clean.py`): trunk latent (block 23) → linear + same pixel softmax fine path → plain
  CNN decoder; no head attention.
- **base** (`latent/train_trunk_seq.py`): the current design (head reads per-frame tokens), length control.

Held-out gtae gate (500 steps, 30 val): **A 21.6 dB (FAIL, not submitted)**, B 36.3, C 35.9
(`latdecA_gtae500`, `latdecB_gtae500`, `clean_gtae500`). Read-gate-zero probe on the seq 224 trunk
(`latent/scripts/eval_gate0.py`, learned gates |g| ≤ 0.05, all forced to 0 at eval): N=6 24.13 (vs 25.42), N=12 24.59 (vs 26.36)
→ the trunk latent's read path carries 1.3–1.8 dB (`seq_gate0_evalN{6,12}`).

Val heart PSNR at N=12 (running, 2026-10-16):

| step | 2k | 4k | 6k | 8k | 10k | 12k | 14k | 16k |
|---|---|---|---|---|---|---|---|---|
| base (64055938) | 25.07 | 25.37 | 26.00 | 26.31 | 26.51 | **26.80** | | |
| B (64057848) | 24.11 | 24.35 | 24.41 | 24.65 | 25.07 | 25.38 | 25.41 | |
| C (64064401) | 23.40 | 23.67 | 23.98 | 23.90 | 24.20 | 24.53 | 24.66 | 24.71 |

So far the current per-frame-token head leads by ~1.4 dB (B) and ~2 dB (C) at equal steps. Final verdict pending.

**Final (2026-10-16):** B and C finished 30k steps: **B 26.10** (best = step 30000), **C 25.32**; base at step 24000
= **27.52** (still running; its 30k checkpoint is the decode control C2 of docs/138). At every matched step base leads
B by 1.4–1.9 dB and C by 1.7–2.3 dB. **Verdict: decoding the trunk latent (B, C) loses to the per-frame-token head;
keep base.** No test eval of B/C (not needed for this verdict).

### 13.6 518 trunk final eval (the goal's fair comparison vs E1) — verdict: FAIL on EF slope

Ckpt `temp/owned1/e2/trunk_opt_rand_s10000/best.pt` (job 63890265, sacct COMPLETED 23:24:24). Same 30 val
episodes, rand protocol; wrappers `latent/ef_eval_opt.py`, `latent/eval_af60_rand_opt.py` (import
`latent.train_trunk_opt` to swap in the compiled class; ckpts interchange with `trunk.py`). Chain:
`latent/scripts/e518_chain.sh`.

| N | 518 trunk | E1 rand | 224 trunk | eval-loop s/vol, mem (518) |
|---|---|---|---|---|
| 4 | **26.98** | 26.68 | 26.42 | 2.6, 7.2 GB |
| 8 | **28.14** | 27.79 | 27.66 | – |
| 16 | **28.76** | 28.46 | 28.48 | 7.5, 13.7 GB |
| 60 | **29.49** | 29.10 | 29.14 | 32.5, 30.3 GB |

(`trunk518_s10000_evalN{4,16,60}/eval.json`.) EF/VTC (`ef_trunk518_s10000/score/summary.txt`, 30 subjects):

| arm | EF | EF MAE | slope | r | bias | VTC NMAE % | Dice LV ED / ES |
|---|---|---|---|---|---|---|---|
| 518 trunk N=8 | 58.9 | 3.7 | 0.82 | 0.90 | +0.3 | 5.7 | 0.936 / 0.909 |
| 518 trunk N=60 | 58.4 | 3.1 | 0.81 | 0.93 | −0.2 | 5.6 | 0.947 / 0.931 |
| E1 rand8 / rand60 | 56.8 / 58.4 | 4.1 / 2.5 | 0.84 / **0.89** | 0.88 / 0.96 | −0.9 / −0.3 | 5.9 / 5.6 | 0.928, 0.941 / 0.897, 0.920 |

All-z figures at N=60 (`e2/figs/allz_518_N60_val{0,1}.png`, `latent/scripts/allz_val.py`, viewed; 11 and 10 planes):
pred matches GT closely, error on edges and at basal planes, **no ghosting**.

**Gate:** PSNR(N=60) 29.49 ≥ 29.1 ✅; no ghosting ✅; EF slope 0.81 < E1's 0.89 ❌ → **FAIL** (significance of the
slope gap on n = 30 not tested). The trunk regresses EF toward the cohort mean more than E1, with ~zero bias.
The goal was cleared by the user on 2026-10-16 with this verdict; the 518 af60/hrv60 test was stopped (§10.1).
