# Debate 2 brief: a genuinely ITERATIVE (ENS / SVoRT-style) all-frames CardioStitch

## Why a second debate (user feedback on debate 1, docs/139 in /home/minsukc/vggt-latent-fusion)
Debate 1 concluded "ENS not viable; at most a hand-set confidence reweight c' = c − λr²". The user rejects that framing:
1. **Only the ALL-FRAMES regime matters.** We are extending to "every frame of every slice" (test bundles have
   60 frames/plane = af60/hrv60; real RT has ~60–190). Ignore N ≤ 24 entirely — arguments about short windows
   being information-limited are irrelevant.
2. **The surviving proposal was just confidence weighting again — not iterative.** A hand-set reweight is what c
   already does. The question is a TRAINED network that is run several times, each time seeing its own current
   estimate, and correcting it.
3. **Debate 1 judged iteration by untrained / pointwise probes** (hand-set loops, ridge corrector on CPU). Those
   do not test a trained iterative network. Do not re-use them as evidence against iteration; at most as weak priors.
4. "No residual is zero at the truth" is not obviously fatal: in ENS and SVoRT the residual/feedback is an INPUT
   the network learns to interpret, not a quantity to minimise. Our frames legitimately differ from the
   target-phase volume, but the network already knows how to read cardiac state from the reference
   (docs/126) — it may learn to read "this frame differs because of phase" vs "because my estimate is wrong".

## Reference 1: ENS (arXiv 2606.27354) — summary in debate-1 brief
`/tmp/claude-114459240/-home-minsukc-vggt/43e44394-a450-4b8d-b429-d986a6077fe5/scratchpad/ens_debate/brief.md`.
Corrector C(u_k, r_k, inputs) → δu, u_{k+1} = u_k + β δu; unroll K=5, detach per step, loss on every iterate;
inference runs more steps than training.

## Reference 2: SVoRT (Xu et al., MICCAI 2022, arXiv 2206.10802) — full text:
`/tmp/claude-114459240/-home-minsukc-vggt/43e44394-a450-4b8d-b429-d986a6077fe5/scratchpad/ens_debate2/svort.txt`
(read §2 Methods and Table 1). Key points:
- Slice-to-volume registration of fetal brain stacks. State = (per-slice rigid transforms T, volume x).
- Iteration k: (1) Transform update ΔT_k = SVT_T(y, T_{k−1}, x_{k−1}): the current volume is re-sliced at each slice's
  current pose through the forward model (PSF blur + sampling) → "simulated slices" ŷ; ŷ is CONCATENATED with the
  real slice y as image channels (the difference ŷ−y is "a proxy indicator of registration accuracy"); current
  T is fed as positional embedding; transformer over all slices regresses ΔT. (2) Volume estimation: a second
  SVT predicts slice weights w∈[0,1] (quality / outlier rejection) from (y, T_k, PSF recon), then x_k =
  argmin Σ w_i‖DB T_i x − y_i‖² by differentiable conjugate gradient.
- Initial T_0 = identity, x_0 = 0. K = 3. Separate weights per iteration (SVT^k). Loss = Σ_k (anchor-point L2 on
  T_k + λ·L1(x_k, x_gt)), λ=1e3, summed over all iterations; trained end-to-end (no detach mentioned).
- Ablation (Table 1): K=1 → K=2 → K=3: transform error 5.99 → 5.65 → 4.35 mm; volume PSNR 22.57 → 22.64 →
  23.32 dB. Removing the volume feedback (w/o Vol): 5.09 mm / 22.89 dB. So feeding back the estimate + iterating
  is worth ~1.6 mm and ~0.75 dB there.
- Difference from us: SVoRT's slices all image ONE static object, so at the true pose ŷ ≈ y. Ours image a beating,
  breathing heart; most frames should differ from the target-phase volume.

## Our current all-frames model (read: docs/138 §1, §7, §8; code latent/splat_v0.py, latent/train_splat.py)
Worktree `/home/minsukc/vggt-latent-fusion`. Vote arm L/R: latent-fusion trunk (224 px; 24 global blocks replaced
by latent write → 3-D latent self-attn → gated read) reads all N·D frames + z + the anchored target-phase reference;
shared DPT head → per frame-pixel Δ (displacement) and confidence c; volume = coverage-normalised forward splat of
REAL pixels with weights e^c. N=60 result: heart PSNR 30.3–30.5 dB, |dEF| 3.0–3.2 pp, slope ≈1, VTC NMAE 5.3 %,
0 holes. Oracle weights at N=60 reach ~35.7–38.5 dB (docs/138 §2/§3) → a large selection/placement gap remains.
Decode C2 (same trunk, generated volume) 30.08 dB / |dEF| 2.38 at N=60. Costs: trunk step 22.4 s / 37.9 GB at
K=36 frames-per-plane on L40S, OOM at K=48 (docs/138 §3); inference ~5 s/volume at N=60.
Project context: `/home/minsukc/vggt/CLAUDE.md`; docs index `docs/README.md` in both trees; docs/126 (how the model
reads cardiac state: reference heart tokens, global layer 3), docs/134 (writer; its UNTRAINED 2-pass anchor
re-choice hurt −0.94 dB — not a trained iteration), docs/135 (latent fusion), docs/137 (design premises).

## BINDING PREMISES
1. GATING-FREE: per input frame only image + z; target phase only via the one reference slice in slot 0. No
   phase/breathing labels or explicit gating/selection stage at inference. Simulation labels may supervise TRAINING.
2. All frames, any N (60…~190), permutation invariant over frames, no top-K, one path for every frame.
3. Real pixels with provenance (vote) are preferred; a generative decode is allowed but its content is
   unverifiable. Primary metrics EF |dEF| / slope / VTC NMAE, then heart/motion PSNR, holes.
4. Simple; no per-subject hand tuning.

## The question
Design the iterative version and say whether it is worth building. Specifically:
- **What is fed back** each iteration (e.g. the current volume V_k re-sliced at every frame's current position
  Δ_k → "simulated frame" concatenated with the real frame, à la SVoRT; the current Δ_k, c_k as embeddings;
  the latent)? What is updated (Δ, c, both; the latent)? Through which part of the network (full trunk re-run,
  only the head, a light corrector)?
- **How to train**: initialise from L/R; unroll K (2–5); shared vs per-iteration weights; detach (ENS) vs full
  backprop (SVoRT); loss on every iterate; memory / time on L40S 48 GB at N=60, D ≤ 21 (gradient checkpointing,
  frozen trunk, cached tokens, random frame subsets during training?). Initialisation of the corrector so K=1 ≡
  current model.
- **Why it might fail here** specifically (moving heart; c already near-hard; trunk already globally attends all
  frames — what does a second pass add that one pass with the same compute cannot?). Controls: K=1 with the same
  parameters/compute (e.g. a deeper head), and K>1 with zeroed feedback (SVoRT's "w/o Vol", ENS's zero-field).
- **Cheapest decisive experiment** with a go/no-go threshold. A short training run is acceptable (it IS the right
  test of a trained iteration); estimate its GPU-hours.

## Rules
- Read-only on repos; no edits, no git, no sbatch/scancel, no GPU jobs. CPU probes allowed; scripts/outputs under
  `/tmp/claude-114459240/-home-minsukc-vggt/43e44394-a450-4b8d-b429-d986a6077fe5/scratchpad/ens_debate2/<letter>/`.
  Use the Write tool for files, not heredocs.
- Label every number MEASURED (you, with file/command), CITED (doc § / paper table) or UNVERIFIED.
- Output ≤ 900 words: verdict (worth building / maybe / no), the iterative design, training recipe + cost, the
  decisive experiment + thresholds, strongest argument against your own position. Also write it to
  `<letter>/position.md`.
