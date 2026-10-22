# Debater B: "The latent is the target; it fetches real pixels"

## One sentence
**Each output pixel is a softmax-weighted average of real acquired pixels. Every frame of its own plane and the two neighbouring planes contributes a pixel, read at a small predicted offset. The weights and offsets come from per-frame tokens that have read the shared latent, which already contains the reference.**

## What is output, for which frames
- Keep the latent-fusion trunk (docs/135) as it is. After the trunk, every frame f has its own token map, and that map has read the per-plane latent through the gated read. The latent includes the marked reference frame.
- Run one shared DPT head on every frame's tokens. The head is CardioStitch's head, which already outputs 4 channels: Δ (3) + conf (1, currently unused). Reinterpret the two outputs:
  - In-plane Δxy(p) is a **backward** offset. Target pixel p fetches I_f(p + Δxy(p)) by bilinear sampling of the raw 256² frame.
  - conf(p) becomes a logit s_f(p).
  - Δz(p) is the frame pixel's estimated true level (the breathing estimate CardioStitch already makes, EPE 0.90 mm). It enters a GaLA-SVR-style through-plane PSF term.
- Output: V(z,p) = Σ_{f ∈ planes z−1..z+1} softmax_f[ s_f(p) − (z_f + Δz_f(p) − z)² / σ² ] · I_f(p + Δxy_f(p)), with σ learned.
- No decoder. No selection stage. No K.
- Output artefacts: the volume, plus per-pixel provenance (which frames, which weights) and a spread map (weighted variance of the fetched values).

## How wrong-phase and deep-breath frames are kept out, without gating
- **Wrong phase.** The logit comes from tokens that have *read the latent*, which the reference wrote, so the score is comparative. Debate 1 found per-frame scores learn only under that condition (burst SR, softmax splatting). Wrong-phase pixels get ≈ 0 weight. This is continuous weighting learned from the L1 loss alone: no phase estimate, bin or top-k.
- **Deep breath.** The frame's own Δz says "this pixel is really 5 mm basal", and the PSF term moves its weight to the neighbouring target plane. This is the one mechanism that recovers breathing's *content* loss with real pixels; the probe below measures it.

## Any N and permutation invariance
The softmax runs over a set, and the set size is 3·N_plane, different for each plane. No hyperparameter encodes N. The trunk is already permutation invariant (fault-case test, docs/135). Every frame, including the reference, goes through the identical trunk → DPT → fetch path; the reference is only marked by camera_token[0]. At the mid plane the reference's own pixels are in the pool, so the reference plane can copy exactly.

## Generated vs real (provenance)
**Every output value is a convex combination of acquired intensities.** Provenance is exact: an argmax-frame map, an entropy map and the offsets, so a reviewer can click any voxel and see the frames it came from. Honest limit: a blend of two bracketing-phase frames is still "real pixels", but it is an interpolation. In our simulator it is exact (`render_frac` blends linearly); on real data it is not.

## Stress tests
**Resolution (a 16² or 37² latent vs 256² output).** Coarse cells never paint pixels. They decide *who* and *where*, and those are low-frequency fields: the breathing shift is rigid per frame, and phase membership is smooth across space. The high frequencies come from the fetched pixels themselves. Evidence:
- Every decode-from-tokens path caps at 26–28.5 dB gtae (E1 §4), and decoded volumes are "visibly blurrier than GT, even at the reference plane".
- Real-pixel paths stay sharp: the writer's softmax-splat reaches 30.47 dB, and E1's oracle "copy" (a zero-offset per-pixel softmax over native pixels) reaches 36.85.
- Literature agrees: token-warping (arXiv 2604.02870) finds backward fetching beats forward warping, and nearest-fetch already performs about as well as the more elaborate adaptive fetch.

**Where no frame has the right content (N ≤ 12).** Pure fetch cannot invent it. That is the price of trust, and I accept it rather than add a residual decoder. I measured the cap (below). It is roughly at latent-fusion level for own-plane frames only. Neighbour planes add about 2 dB of real information. The spread map flags the voxels where every candidate disagrees.

**Does softmax averaging blur?** Only if the weight spreads over *misaligned* candidates. With HRV, near-target frames from different beats are near-identical, so averaging them denoises. The writer's score put 92 % of its mass on rest frames, and its output was sharp. At short N, where no frame is good, the weight may spread (hypothesis): measure weight entropy against N.

**How the reference conditions the fetch.** Only through the trunk: the reference is written into the latent, and the latent is read back into every frame's tokens. Debate-1 premise 3 is kept.

**Cost.** Linear in N: the trunk (8.8 s/volume at N=60, 224) plus one DPT pass per frame. The fetch is about 1.8e8 gathers at N=60, which is negligible. This head is cheaper than Latent64's 4 attention stages.

## Why arms B and C trail base, and whether this fixes it
| arm | at 14k steps |
|---|---|
| B | 25.41 |
| C | 24.66 |
| base | 27.02 |

Reading `latent/train_trunk_latdec.py` (`Fine`) and `train_trunk_clean.py` (`CleanHead`), B and C differ from my design in four ways:
1. **Keys are shallow conv-stem features of each frame** (raw pixels → 4× strided conv). The query is the upsampled 16² plane latent. A 4×4-pixel local feature cannot tell whether its frame is at the reference's phase. Per-frame trunk tokens can, and only base reads them.
2. **Zero offset.** Fetching from the same cell gives no breathing or in-plane correction.
3. **Values are features, then a CNN decoder.** The softmax output is still decoded, so it is generation. It does not deliver the copy-sharpness of real pixels.
4. **A's 21.6 dB gtae** shows the 16² plane latent is a bottleneck. B and C route everything through it except one shallow-feature softmax.

My design fixes 1–3 (trunk-token logits and offsets, real pixels at an offset, no decoder), and 4 drops out because the latent no longer carries appearance. **Hypothesis, unmeasured:** B's weights are near-uniform or uncorrelated with the oracle score. Checkable on its checkpoint without training: Spearman correlation against the oracle score, as for the writer (0.72).

## Measured: the fetch ceiling (CPU probe, no training)
Setup:
- Script: `scratchpad/debate2/fetch_ceiling.py`. It uses the seq val episodes exactly as `oracle_window.py` / `seq_episode` build them, for 6 subjects.
- Each 8×8 patch takes its pixels from ONE candidate frame, chosen by oracle (minimum L2 to GT).
- This is an optimistic upper bound for hard-softmax fetch.
- Heart PSNR, dB:

| candidates | K=12 | K=60 |
|---|---|---|
| best single frame per plane (GT-SSE oracle) | 26.01 | 41.53 |
| own-plane frames, zero offset | **27.12** | **42.77** |
| own plane + neighbour planes | 31.39 | 42.84 |
| own, ±3 px offset | 29.75 | 43.41 |
| own + neighbours + offset | 34.88 | 43.63 |

**Control for collage flexibility** (`fetch_control.py`). I scored the same candidates against plane z+3's GT, a wrong level about 30 mm away:

| candidates | wrong-level score |
|---|---|
| own plane | 18.79 |
| own + neighbours | 21.06 |
| own + neighbours + offset | 23.80 |

So offset search alone buys about 2.7 dB of pure collage even against the wrong anatomy. The genuine neighbour-plane gain is about +2 dB (+4.3 against the true GT vs +2.3 against the wrong level). A second control, scoring against the wrong phase (+6), changed nothing (34.29). That is expected: a 12-frame window covers a whole beat.

Reading:
- **At N=60, real pixels are not the limit.** The own-plane zero-offset fetch ceiling is 42.8, far above the writer (30.47) and latent fusion (29.5). The gap is entirely *learning which pixels to take*.
- **At N=12** the honest fetch ceiling is about 27 (own plane) to about 29 (with neighbours). That is about equal to base (27.02) and latent fusion (26.36), and it is an oracle bound. At short N, pure fetch will likely trail decoding by 0–2 dB.
- Caveats: n = 6; patch-oracle selection is optimistic.

## Biggest risk and expected numbers
**Risk:** the logits fail to learn sharp, comparative selection without a selector. The weights then spread, and the result is ghosting at long N and blur at short N. The writer needed a separate selector to reach 30.47.

**Expected numbers (hypotheses):**
- af60/hrv60 at N=60: 29.5–31 dB. That is roughly the writer's level, with no selector, no K and no anchor branch.
- N ≤ 12: 0–2 dB below latent fusion.
- EF: no better than latent fusion (writer gains did not carry to EF).

## Cheapest falsifying experiments
1. **Done, no training:** the ceiling above. It passes at N=60 and is marginal at N=12.
2. **No training:** on the frozen seq-224 trunk, compute the Spearman correlation between each frame's token similarity to its plane's read-latent and the oracle score. If it is ≈ 0, the trunk tokens carry no comparative signal and the design is dead.
3. **One training arm:** seq-224 trunk + DPT fetch head (CardioStitch head init, conf → logit), 10k steps. Compare with base at N=12 and N=60. **Kill it if N=60 is below 29.5.**
