# Round 2 — Debater A (compress first): rebuttal

## 1. Strongest objection to each position
- **B (sparse explicit splat).**
  - B keeps a frozen CardioStitch trunk to give each anchor its Δ. On the same oracle frames that model costs
    about 5 dB: 36.17 placed directly vs 31.15 through the model (docs/134 §4).
  - B's learned phase gate `p_f` repeats the writer's failure. The writer could not *find* candidates on its own:
    −0.39 dB with its own top-16 vs +2.01 dB with the selector's (§6.5). In practice B is "selector + entmax",
    and the trunk in it is a liability.
- **C (latent decode-to-blend).**
  - C's +3.1 dB synthesis advantage over the best real frame exists only at N ≤ 12. At N=60 the best frame in
    the window reaches 37.55 dB, far above any model.
  - We ship 60–190 frames per plane, so C optimises the wrong regime.
  - "Pre-trunk compression hurts" is not measured. ZPressor's −0.5 dB comes from *dropping* supports, which
    nobody proposes.
- **D (physics gather).**
  - Placing breathed frames at their true position gives 25.84 dB, below the model on the same frames (26.53;
    the model wins 30/40, docs/134 §1). In the sim, off-level content is a blend of planes, so PSF assignment
    adds nothing.
  - Residual weighting against V⁰ inherits the appearance wall, an EM lock-in that D itself concedes.
- **E (gate once, then native splat).** E's "5–7 dB writing loss" was measured on frames at *true* positions.
  With learned gates, E's 3-number rigid offset must do everything Δ did: in-plane breathing, residual cardiac
  mismatch, and phase interpolation (oracle phase error is still 0.27–0.43 bins). Arm A could therefore fall
  well short of 37.38 for reasons that better gating will not fix.

## 2. Concessions and how my design changes
- **I drop "ZPressor fusion, then the 1B trunk on anchors".** The measured dB are lost *inside* learned
  writing, not in gating volume.
- **What survives of compress-first is the cost model.** Encode once per scan, then gate to top-k (2–5) real
  frames per plane. Each target is then a k-frame readout. B's entmax support and E's top-k are my
  anchor/support split. E is right that the gating embedding is the distance ZPressor needs.
- **EF is no longer my deciding risk.** C measured latent fusion vs the writer at 3.15 vs 3.97 pp, p=0.29. C's
  band split also shows the writer's lead is mostly high-frequency (+2.2 dB HF vs +0.5 dB LF). That is
  real-pixel texture, so it favours real-pixel output.
- **Token warping (arXiv 2604.02870; I read only the coordinator's summary).** Backward fetch beats forward
  warp. That favours *backward* gathers of real pixels, as in GaLA, for the output and any phase
  interpolator. A gather has no holes and no edge-plane drop (docs/134 §6.6). Hypothesis.

**Revised design ("gate-compress-gather").**
- **Gater G, once per scan:** frozen DINO tokens in; per frame, a phase embedding, a rest logit and a rigid
  offset out. Sim labels are used as training targets only (as docs/130).
- **Per target:** take the top-k frames per plane by κ·cos(e_f, e_ref) + λ·b_f, then do a native-256 backward
  gather of their real pixels.
- **Optional:** a small Δ, admitted only if it beats identity on val.
- **Filler:** latent fusion or C's bounded ρ, used only where gate support is weak, and flagged.

## 3. Where the five positions converge
1. At N ≥ ~12 the right-phase, at-rest real frame usually exists (37.55 within-window oracle; 37.38 top-4
   no-model).
2. **Gating is the bottleneck.** The writer scores 30.47 with selector anchors vs 31.45–33.22 with oracle
   anchors.
3. The output is a convex mix of real pixels, plus a *flagged* synthetic residual. B (grades), C (ρ),
   D (trust mask) and E (filler) all say this in different words.
4. One encode per scan plus a cheap per-target readout (A, C, E).
5. The sim flatters "pick". MIITT paired RT/gated, scored on EF, is the arbiter.

## 4. Recommendation and the decisive cheap experiment
**Recommend** E's gate-then-splat as the core, with B's provenance outputs and latent fusion as a flagged
filler. I withdraw the trunk-on-fused-anchors design.

**Experiment.** No training. Use `tools/writer/oracle_probe.py` on 40 bundles × 12 targets, at **N = 12
consecutive frames and N = 60**:
- **A:** selector phase score + writer score (`snap_w_d4_selcand_recon_s6000`), top-4, own plane + writer
  rigid offset, native-256, no model.
- **A+Δ:** A with the frozen 518 Δ.
- **LF-top8:** the 224 latent-fusion trunk fed only the gate's top-8 frames.
- **References:** writer 30.47; latent fusion all 29.07 / 29.17; trunk8 26.28 / 26.59.

| Result | Decision |
|---|---|
| A ≥ writer − 0.5 at N=60 | No learned writing stage is needed; ship gate-splat |
| A+Δ > A | Keep Δ |
| LF-top8 within 0.5 dB of LF-all | Compression is lossless for the decode path too |
| The N=12 column | Shows where synthesis overtakes picking, i.e. where the filler takes over |

Then nnU-Net EF on A. About 1–2 GPU-hours.
