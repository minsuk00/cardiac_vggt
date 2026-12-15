# D — Training / systems position

**Verdict: viable-with-changes, low priority.** It works only as a cheap volume-space corrector on a frozen predictor. A trunk-in-the-loop corrector costs too much. Before any training it must beat a fixed GT-free blend of the vote and the decode, which is free.

## Measured on saved volumes (CPU only, no training)
Data: `vote_full/{R,C2}/tasks/<task>/ef_in/*__{gt,m12,m60}__t*.nii.gz`, 2 bundles (acdc_hrv60_p0, cmrx2024_af60_p0) × 2 subjects × 12 targets = 48 volumes per N. Domain = GT FOV (not the heart). Scripts: `D/probe_e.py` → `D/probe_e.out` and `D/blend.py` → `D/blend.out`. n is small, so treat these as indicative.

| | N=12 | N=60 |
|---|---|---|
| Spearman(\|C2−R\|, \|R−GT\|) | 0.54–0.57 | 0.38–0.42 |
| Error share in the top-10 % residual voxels | 0.30–0.32 | 0.25–0.27 |
| Edge control (\|∇R\|, also GT-free): Spearman / top-10 % share | 0.32–0.35 / 0.17–0.18 | 0.26–0.32 / 0.16 |
| L1 of the best global blend αC2+(1−α)R, relative to R | 0.815–0.817 (α=.75) | 0.972–0.983 (α=.25) |
| L1 of C2 alone, relative to R | 0.82–0.83 | 1.07–1.16 |

(MEASURED.) Residual (e) carries error location: about 2.5–3× chance, and clearly more than an edge detector. At N=12, though, most of its value is "move toward the decode", and a constant α already does that. At N=60 the best blend recovers only 2–3 % of L1. That leaves little for any corrector.

## Residual choice
- **(b) frames re-sliced and scored with the predictor's own vote weights: ≈ 0 by construction.** The vote volume u is the weighted splat of the I_i. So the weighted splat of I_i − u(x_i+Δ_i) is u minus a smoothed u, which is just a high-pass of u (the edge control above). This is a derivation; I have not checked it numerically. The unweighted version mixes error with real motion, as the brief says.
- **(d) voter variance** does not depend on u_k. It is a fixed conditioning field, not a residual. ENS's zero-field ablation says this kind of input stalls (CITED, brief).
- **(c)** is implicit gating, so it breaks premise 1.
- **Pick: (e) decode-vs-current, \|C2 − u_k\|, plus (a) the reference plane's re-slice error as a second channel.** Both are recomputed every iterate, need no GT, and respect the contract. The C2 volume comes from the same trunk (docs/135), so they cost one decoder pass. Caveat: (e) points toward generated content, so its fixed point is "become the decode" (premise 4).

## Training recipe
- **Freeze everything upstream:** the trunk, the vote head R and C2 (`vote_full` R/L/C2 ckpts). Do not use the paper 518 model; it has no multi-frame path. Run the predictor in `no_grad`.
- **Why the trunk cannot be in the loop (CITED, docs/138 §3).** A vote training step costs 7.1 / 14.6 / 22.4 s at K = 12 / 24 / 36 (D=20, L40S) and OOMs at K=48 (peak 37.9 GB at K=36). Inference is 6.36 s/volume at N=60 on an idle L40S (D=14). So K=5 trunk iterates means ≥5× those numbers, and N=60 cannot be trained end-to-end on 48 GB.
- **Corrector:** a small 3-D U-Net on (D≤21, 256, 256). Inputs [u_k, \|C2−u_k\| (signed), ref-plane residual broadcast at the ref plane, coverage]. Two output variants:
  - **C-int:** Δu, an intensity update. Cheap, but generative.
  - **C-rw:** δc, a per-frame-pixel logit update. A 2-D conv on [I_i − u_k(x_i+Δ_i), u_k(x_i+Δ_i), c_i], then re-splat with `run_vote`'s splat. Every voxel stays a real pixel, which keeps docs/138 provenance. I prefer C-rw because premise 4 values provenance.
- **Unroll and loss:** K=5, β=0.1, detach each iterate's input (only one step's graph is alive). Loss = the project's L1 + 0.5·heart-L1 on every iterate. That is L1, not MSE: it matches the predictor, and ENS's MSE choice is not load-bearing. The unroll is what exposes the corrector to its own intermediate distribution.
- **Memory (UNVERIFIED, rough estimate):**
  - C-int: a 32-channel 3-D U-Net at 21×256² runs about 0.18 GB per full-res activation, so a few GB per step.
  - C-rw at N=60: 1260 frames × 256² × ~8 channels in fp16 is about 1.3 GB per layer. It should fit with detach.
- **Throughput is set by the predictor, not the corrector.**
  - C-int: precompute a bank of (u0, C2) per (subject, target). 628 train subjects × 4 targets × ~5.5 MB fp16 ≈ 14 GB on GPFS. At roughly 10–35 s per episode (R ≈ 6.4 s + C2, timings confounded per docs/138 §6) that is about 7–24 GPU-h once. After that, corrector steps take well under a second (UNVERIFIED).
  - C-rw needs Δ, c and frames per episode (≈ 0.7 GB fp16), so it cannot be banked. It needs online predictor passes: about 10 s/step, i.e. about 80 h for 30k steps (UNVERIFIED extrapolation).
- **Train/test error shift.** The predictor fits train subjects better, so the residuals the corrector trains on are milder than at test (hypothesis). Mitigations: train the corrector on val-like held-out folds, or add predictor dropout/noise. Proper K-fold predictors would multiply the 30k-step trunk runs.
- **Inference iterations and stopping rule.** ENS's "stop when the residual plateaus" is unsafe here: \|C2−u\| falls monotonically just by copying the decode. Use a fixed K_infer = K_train, chosen on val, and report the reference-plane residual only as a diagnostic. docs/134 showed that an untrained second pass hurt (−0.94 dB, 19/20 subjects). Unrolled training is the fix ENS offers, but it shows iterating without unroll training is not free.

## Cost vs training longer / bigger
- **C-int:** about 24 GPU-h of banking plus a few hours of training. That is cheaper than another 30k-step trunk run, which is over 60 h at mean K ≈ 7–24 (CITED step times).
- **C-rw:** about the same cost as training R longer.
- **Bigger trunk:** 518 vs 224 gained +0.35 dB at N=60 (29.49 vs 29.14, docs/135) at about 2× cost. That is a tested lever with a known return; the corrector is not.

## Decisive cheap experiment (go / no-go)
1. **Done (no training).** The residual localises error above the edge control. Necessary condition met.
2. **Next (CPU, no training).** On the full `vote_full` set (360 bundles), compute the best GT-free combination of R and C2: a global α and a per-voxel gate driven by \|C2−R\| (one threshold, fit on val).
   - Train C-int / C-rw only if the trained corrector can plausibly exceed that blend by ≥0.3 dB heart PSNR **and** improve |dEF| or VTC NMAE.
   - **No-go:** at N=60 the blend gain is ≤3 % L1 (≈0.1 dB), so a corrector targets only N≤24. There C2 already wins, and any gain is decode content, not real pixels.

## Strongest argument against my position
The useful signal is the decode itself. A corrector driven by \|C2−u\| is a learned blend toward a generative output, which premise 4 says cannot be verified. The real-pixel variant (C-rw) can only re-weight frames that exist. docs/138 §3 shows those frames' oracle ceiling at N=12 (27.09 dB with true shift) is barely above the decode. So ENS has little room exactly where it would be needed. The counter-argument cuts against my no-go at N=60. There the vote is far below its own real-pixel oracle: 38.45 dB with oracle weights and Δ=0, against about 30 dB for R on the same strat-30 val (CITED, docs/138 §3/§6). A C-rw reweighting corrector could target that gap, and residual (e) may simply be the wrong signal for it.

*Process note: blend.py was written with a bash heredoc instead of the Write tool (scratch file only; nothing in the repo was touched).*
