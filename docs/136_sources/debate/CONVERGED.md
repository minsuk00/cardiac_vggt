# Debate outcome (2 rounds, 5 agents; papers r1_*.md, r2_*.md in this dir)

Converged design direction ("gate, then write real pixels"):
1. Encode every frame ONCE per scan (frozen DINO / trunk tokens), reuse for all 12 target phases.
2. GATING is the core problem: per target phase (given only the reference frame), pick/weight the frames of each
   plane that show the right cardiac phase at rest breathing. One gater per subject (phase embedding + rest score
   + rigid offset per frame), sparse weights (entmax/top-k) so wrong-phase frames get exactly zero weight.
3. WRITE real pixels: backward gather (per voxel, fetch from selected frames; PSF/through-plane weighting) on the
   native 256 grid, bounded explicit motion (rigid breathing offset; small residual warp), NOT through the full
   learned Δ head (measured loss on correct frames: no-model splat 37–39 dB vs frozen CardioStitch 32.1 vs
   oracle-anchored writer 33.2).
4. Outputs for trust: motion fields, per-voxel provenance (frame id/time/weight), gating trace, disagreement /
   forward-residual (data-consistency) map, coverage grade. Holes / short-window cases: flagged fallback
   (latent-fusion decode) — "never generate silently".
5. Arbiter: real paired data (MIITT real-time vs gated), because the sim flatters picking (a right-phase rest frame
   IS the GT slice in the sim).

Disputed / open:
- At short windows (N ≤ 12, < 1 breath) latent fusion beats the best in-window real frame by ~3.1 dB (no rest frame
  exists) — synthesis may be unavoidable there. At N=60 the best single real frame/plane reaches 37.55 dB.
- EF does not separate the writer and latent fusion (3.97 vs 3.15 pp, p=0.29, n=40 bundles, reported by debater C).
- Per cohort (reported by C): latent fusion loses −2.7 to −3.0 dB to the writer on CMRx2024 (absent from val),
  wins low-frequency anatomy on M&Ms (+1.0–1.5 dB), ties ACDC/CMRx2025.
- ZPressor-style "compress then run the big trunk" was withdrawn by its own advocate; surviving form = gate to the
  top 2–5 real frames then a cheap per-target gather.
- Whether a learned gate can FIND the right frames (the writer could use good candidates but not find them: −0.39
  vs +2.01 dB) is the key risk.

Decisive no-training experiment proposed by all: on the 40 af60/hrv60 test bundles, untrained gate-then-splat
(existing selector/writer scores → no-model native splat) vs writer vs latent fusion vs oracle pick, at N=12 and
N=60, PSNR split low/high frequency, EF slope, per cohort.
