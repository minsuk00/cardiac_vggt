# D — Training / systems position

**Verdict: MAYBE → worth ONE short decisive run (~45 GPU-h), in a frozen-trunk form trained at N=60. Not worth the trunk-in-the-loop version until that passes.**

## Facts the recipe rests on
- R (the model to beat) trained 30k steps in **74,344 s = 20.7 GPU-h** (2.45 s/step incl. val); mean frames/plane **6.98**, mean D **10.45**, max D 20, peak **20.3 GB** — MEASURED (`temp/owned1/vote/R_v2/log.jsonl`).
- R val N=60: 26.1 (2k) → 28.3 (6k) → 29.5 (8k) → 29.9 (18k) → 30.0 (30k) — MEASURED (same log). Plateaued: +0.1 dB over the last 12k steps.
- Train step at D=20 is linear in frames: 7.1 s / 20.1 GB at 240 frames → 22.4 s / 37.9 GB at 720; OOM at 960 — CITED docs/138 §3. Slope ≈ 32 ms and 37 MB per frame; fixed ≈ 11 GB (derived).
- So a full N=60, D=21 step (1260 frames) **cannot train with trunk grad even for one pass** (≈58 GB, derived). R never trained above 12 frames/plane.
- Inference N=60, D=14: 6.4 s, 10.3 GB — CITED docs/138 §6.

## Design (systems-feasible version)
- **Trunk frozen** (R's), run once per step under `no_grad`. Its 4 DPT-depth token maps are kept in memory (≈4.2 MB/frame bf16 → 5.3 GB at 1260 frames, derived).
- **Corrector = copy of R's DPT head.** Its extra input is a zero-init conv stem on [I_f, Ŝ_f, I_f−Ŝ_f, c_k, Δ_k]. Ŝ_f = V_k sampled at scanner_f+Δ_k (`sample_volume`, SVoRT's "simulated slice"). The stem's output is added to the head's high-res fusion features.
- Output is (δΔ, δc): Δ_{k+1}=Δ_k+δΔ, c_{k+1}=c_k+δc, then re-vote. Last conv is zero-init, so **K_it=1 ≡ R exactly**.
- Cross-frame information enters only through V_k. That is the point: one pass never shows the per-frame head the *realised* pixel-level vote; the latent is 16×16 tokens per plane.
- Self-inclusion trap: a winning frame dominates V_k, so its residual is ~0 by construction. Give the corrector a **leave-one-out** Ŝ: (acc − w_f·I_f)/(wsum − w_f), sampled from the splat accumulators. Cheap; UNVERIFIED that it is exact under Δ≠0.

## Training recipe
| knob | choice | why |
|---|---|---|
| unroll | K_it=3 train, test 3–5 | SVoRT K=3 (CITED Table 1) |
| weights | shared over iterates | inference can extrapolate K; no ×K params |
| gradient | **ENS detach per iterate**; loss + backward after each iterate | peak = one iterate. Full SVoRT backprop needs ×3 head/splat memory → OOM at N=60 |
| trunk | frozen, no cache on disk | on-disk cache ≈2.6 GB/episode × 628 subjects ≈ 1.6 TB (derived); episodes are random anyway |
| frames | **all 60 per plane forward; grad through a random 16/plane** (recompute those with grad, splice into the no-grad c/Δ) | softmax stays over all 60 (train = test regime); grad memory ≈ K=16 |
| checkpointing | head per-chunk (already in `VoteHead`) | |
| lr | head 1e-5 (CITED docs/138 §3: 2e-4 → Δ ran away) | |
| loss | vol L1 + 0.5 heart L1, every iterate incl. k=0 | |

**Estimated cost (L40S).** D=21: ≈ 25–35 GB, fits; D≈10 mean: ≈ 15 GB. Step time at mean D: trunk no-grad ≈ 3 s, plus ≈ 2.4 s per iterate, so **≈ 10 s/step (×2 uncertainty)**. All UNVERIFIED: the head-vs-trunk time split is unmeasured. **Step 0 = a 20-min `mem_vote.py` variant** (trunk `no_grad`, K=60, D=21, K_it=3) before anything else.

Variants, for reference (derived from the docs/138 slope):
- **Trunk-in-the-loop, ENS detach.** Feedback goes into the latent and the trunk is trained. Must train at ≤36 frames/plane: 3 × 15–22 s ≈ 45–67 s/step.
- **The same with SVoRT full backprop.** Fits only ≈12 frames/plane (≈3×7 s ≈ 21 s/step). That is the K≤12 regime, which is not the all-frames regime.

## Decisive experiment (a): 3 arms × 4k steps from R, on spgpu2
1. **ITER**: feedback Ŝ on, K_it=3.
2. **ZERO**: same corrector and compute, Ŝ and the residual zeroed (SVoRT "w/o Vol").
3. **FT60**: R's head fine-tuned for the same GPU-hours at N=60, K_it=1.
   - This is the key confound: R never trained at N=60, so ITER could gain just from training at 60.

Cost: ≈ 11 h × 3 = 33 GPU-h of training. Evaluation: val all-90 at N=60 plus EF on 10 test subjects × 60 targets (≈ 10 GPU-h incl. nnU-Net). **≈ 45 GPU-h, about 1 wall-day.**

**GO** requires all of:
- ITER − ZERO ≥ +0.5 dB heart PSNR at N=60 (val all-90).
- ITER − FT60 ≥ +0.3 dB.
- |dEF| no worse than +0.3 pp.
- Per-iterate PSNR monotone k=0<1<2<3, and k=4,5 at test not worse than k=3.

Calibration for +0.5 dB: R−C2 = +0.34 was already significant (p=0.015, n=20; CITED docs/138 §6), and SVoRT gained ≈0.75 dB.

**NO-GO** if ITER − max(ZERO, FT60) < +0.2 dB.

## Full run (b), only on GO
- Frozen-trunk ITER: 20k steps ≈ 55 GPU-h, plus matched ZERO 55, plus full test eval (≈ 10 GPU-h per model, as in docs/138 §6). **≈ 130 GPU-h.**
- Then, optionally, trunk-in-the-loop (latent sees V_k): 15k × ≈50 s ≈ 210 GPU-h per arm, **≈ 450 GPU-h with its matched control.** This is only justified if the frozen version shows the effect but saturates.

## Strongest argument against my position
- c is already near-hard. logc_std is 3.8 at step 30k (MEASURED, log), and the latent already gives every frame global consensus: read gates are ≈0.044 (MEASURED).
- Under that view, ITER's gain is mostly "train the head at N=60 for more steps", which FT60 would match. The leave-one-out residual of a moving heart mostly encodes phase, not error, and a frozen trunk cannot re-route attention, so the corrector can only re-weight what R already ranks.
- My counter: this is exactly what the FT60 and ZERO arms decide, and the run costs ≈2× one R training run. Without FT60, any positive result is uninterpretable.

**TL;DR:** The cheapest trustworthy test is a frozen-trunk, shared-weight, ENS-detached DPT-head corrector fed the leave-one-out re-sliced vote. Train it at all 60 frames with grad on 16/plane, ~10 s/step UNVERIFIED. Run ITER vs ZERO-feedback vs N=60-head-fine-tune, 4k steps each, ≈45 GPU-h. GO only if ITER beats both by ≥0.5 / ≥0.3 dB with EF no worse.
