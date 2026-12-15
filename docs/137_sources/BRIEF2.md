# Debate 2 brief — a SIMPLE, CLEAN, GATING-FREE multi-frame design (2026-10-16)

Read the first brief for background and all measured numbers:
/tmp/claude-114459240/-home-minsukc-vggt/a34798af-aeef-4bc1-a1e9-1a774a8d4db5/scratchpad/debate/BRIEF.md
(problem, simulation, models, numbers, the three papers). Debate 1 (docs/136) FAILED: it ignored the premises
below and re-invented gating + top-k splat = the existing writer. Do not repeat that.

## NON-NEGOTIABLE PREMISES (violating any = disqualified)
1. **Gating-free.** The model knows ONLY: each frame's image and its plane z, plus ONE reference frame (mid plane,
   at the target cardiac phase). No cardiac phase, breathing, ECG, frame timestamps or acquisition ORDER as inputs;
   no explicit self-gating / phase estimation / binning / frame-selection stage. Self-gating is what the classical
   baselines do; being gating-free IS the novelty. Whatever "selection" happens must be implicit, learned end to end
   from the reconstruction loss.
2. **Any N.** The number of frames per plane varies (1 … 190) and differs between planes. No fixed K ("top-16"),
   no hand-set anchors count, no hyperparameter that encodes N. Frame order must not matter (permutation invariant
   within a plane). Quality should improve (or at least not degrade) as N grows.
3. **Uniform treatment.** Every frame goes through the SAME path. No "one anchor frame through CardioStitch and the
   others through a different cheap branch (breathing shift + per-patch offset)". The reference frame may be marked
   (as CardioStitch marks slot 0) but is otherwise processed like the others.
4. **Simple, clean, intuitive.** The user's words: "I want the idea to be simple, clean, intuitive." Few moving
   parts, no arbitrary engineering choices, a one-sentence description a reviewer remembers.

## The user's critique of the existing multi-frame writer (docs/134) — what NOT to build
"There are many engineering and many arbitrary choices — that was the problem. The number of input frames might
differ, and we can't just say '16' top frames. And running 1 in CardioStitch and the others just breathing +
per-patch offset is not clean." (The writer: a separate frame selector picks candidates; one anchor per plane runs
through frozen CardioStitch; the other frames get a learned rigid breathing shift + per-patch residual; softmax
splat with e^score over the selector's top-16.)

## Desiderata (rank-ordered; argue trade-offs explicitly)
1. Gating-free, any N, uniform, simple (above).
2. Trust: the user prefers an EXPLICIT motion/displacement field + splatting REAL acquired pixels over a generated
   (decoded) image, because clinicians/reviewers distrust generation. But be honest where real pixels cannot exist
   (breathing = content loss: the right cross-section may be in no frame; short windows N ≤ 12 have no rest frame —
   latent fusion beats the best in-window real frame by ~3.1 dB there).
3. Quality: heart PSNR and EF on af60/hrv60 (writer 30.47, latent fusion 29.1–29.7, oracle one-frame pick 31.46;
   real-pixel ceilings: no-model splat of correct frames 37–39 dB; decoder GT-autoencode ceiling 34.6).
4. Cost: linear in N or better; the latent-fusion trunk is linear in N (8.8 s/volume at N=60, 224; 32.5 s at 518).

## Assets you can build on
- **CardioStitch** (the paper model, CLAUDE.md "Volume pipeline"): VGGT aggregator; per-pixel Δ from a DPT head;
  `world_points = scanner_coords + Δ`; differentiable forward trilinear SPLAT of the input intensities into the
  volume, normalised by accumulated coverage (`vggt/utils/splat.py`, supports a per-point `weight`). One frame/plane.
  Its output IS "explicit motion field + real pixels" — for one frame.
- **Latent-fusion trunk** (docs/135): CardioStitch with its 24 global blocks replaced by per-plane latent write →
  3D latent self-attn → gated read. Reads ALL N·D frames in one pass, permutation invariant, any N, linear cost.
  After the trunk, EVERY frame has its own token map (frame tokens updated by reading the shared latent). Currently
  a Latent64 head DECODES an image (generation). Measured: improves with N for every subject.
- Debate-1 findings still valid: compression is a speed tool only; warping wrong-phase frames to the target phase is
  a dead end (through-plane motion ~13 mm ED→ES); per-frame scores learn well only when they can compare a frame
  to a reference/guide (burst SR, softmax splatting), not from the frame alone; paired real data = Zenodo 10117943.

## Questions every position must answer
- One-sentence description. What exactly is output (motion field? weights? image?) and for which frames.
- How does a wrong-phase or deep-breath frame end up NOT corrupting the target — without any gating stage?
- How is it N-agnostic and permutation invariant, with no K?
- What is generated vs real, and how is that shown (provenance)?
- What does it reuse from existing code/checkpoints; cheapest falsifying experiment (no training preferred).
- Biggest risk, and the expected number vs writer 30.47 / latent fusion 29.1–29.7.
