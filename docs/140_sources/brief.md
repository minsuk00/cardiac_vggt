# Debate brief: is ENS-style iterative error correction viable for CardioStitch?

## The paper (arXiv 2606.27354, "Error-Conditioned Neural Solvers", Jiang, ..., Seungryong Kim, ..., Jeong Joon Park)
Full text: https://arxiv.org/html/2606.27354 (read it yourself; this is a summary).
- Predictor P gives u0 in one pass. Corrector C takes (u_k, r_k, f, g) concatenated and outputs delta u_k;
  u_{k+1} = u_k + beta * delta u_k (beta fixed, 0.03-0.1).
- r_k = F(u_k; f) is the PDE RESIDUAL, recomputed every step. It is computable at test time WITHOUT ground truth.
  The residual is an INPUT to the network, not an optimisation target.
- Training: unroll K=5 steps, detach the input of each step (no gradient across iterations), MSE vs GT on every
  intermediate iterate. A residual loss term did not help. Inference runs more steps than training (5-120) and
  stops when the residual plateaus; reconstruction error can rise after its minimum.
- Ablations: zero-field input instead of the residual stalls; conditioning on the residual GRADIENT lowers the
  residual but stalls reconstruction; residual minimisation (TTOP) reaches low residual but high error. Gains are
  largest in ill-conditioned problems.

## Our project (read before arguing)
- Main repo `/home/minsukc/vggt` — `CLAUDE.md` first, then `docs/README.md` index. Key: docs/04, docs/65
  (information contract), docs/22-25 + 33 (reference slice, EF), docs/126 (how the model reads cardiac state),
  docs/38 (ship metrics), docs/88/92 (EF bias), docs/20/21/34 (motion), docs/46 (appearance wall),
  docs/71-ish oracle transport (grep "oracle transport").
- Worktree `/home/minsukc/vggt-latent-fusion` (branch exp/latent-fusion) holds the newest work, docs 134-138:
  docs/134 multi-frame writer (note: its 2-pass anchor iteration HURT, -0.94 dB), docs/135 latent fusion trunk
  + decode C2, docs/137 gating-free design debate, **docs/138 "every frame votes"** = the current end-state
  candidate (latent trunk reads all N frames; shared head gives every pixel a confidence + Δ; volume = weighted
  splat of REAL pixels only; works from N≈24, degrades N≤12; decode C2 is better at short N but generates).
  Code: `latent/` (splat_v0.py, train_splat.py, eval_vote_full.py), `writer/`, `frame_selector/`.
  Saved outputs: `/home/minsukc/vggt-latent-fusion/temp/owned1/` (vote_full, vote_eval, e2, gate0 ...).
- Paper model (CardioStitch, ckpt `final518_diff1000`): one frame per slice, `world_points = scanner + Δ`,
  splat, full-volume L1 against the target-phase GT volume.

## BINDING PREMISES (violating these voids your recommendation — this already happened once, docs/136)
1. GATING-FREE. Per input frame the model knows only its image and its z. Cardiac phase t and respiratory state r
   of input frames are UNKNOWN and must not be inputs, labels at inference, or inferred by an explicit
   gating/self-gating/selection stage. The target phase is given ONLY by the one target-phase reference slice in
   slot 0 (mid-ventricular). No extra target-phase reference frames.
2. Any N frames per slice (1..~190), permutation invariant, no top-K, one uniform path for every frame.
3. Training data is gated cine + simulated breathing/rhythm (no real-time GT exists). Simulation labels (true t,
   true breathing shift) MAY be used as TRAINING supervision only, never as test-time inputs.
4. Primary metrics: EF |dEF| / slope and VTC NMAE; then motion/heart PSNR; holes. A real-pixel volume with
   provenance (docs/138) is valued; a generative decode is allowed but its extra content is unverifiable.
5. Simple. No extra stages that need hand-tuning per subject.

## The crux you must address
ENS needs a residual r = F(u) computable WITHOUT GT that exposes the spatial structure of the current error.
What is our F? Candidates to evaluate (add your own): re-slice the current target-phase estimate at every
acquired plane and compare with (a) the reference slice only (exact, but one plane), (b) every acquired frame
(but those are at unknown phase/breathing — most frames SHOULD differ from the target volume, so the residual
mixes error with legitimate motion), (c) predict the whole 4-D cycle and compare each frame with its best-matching
phase (is that implicit gating? does it violate premise 1?), (d) self-consistency between frames / coverage /
the vote's per-voxel disagreement (variance of the voters), (e) the decode-vs-vote difference. For each: is it
computable at test time, does it carry error information, does it break the contract, and is the problem
ill-conditioned in the way where ENS helps most?

Then: how would we train it (predictor = existing trunk/vote/C2 or the paper model? corrector architecture and
what it outputs — Δ updates, confidence updates, or intensity updates? unroll K, detach, beta, loss on every
iterate, memory/cost on A40/L40S at N=60, D up to 21), and what is the cheapest decisive experiment (prefer one
that needs NO training: e.g. does residual (x) correlate spatially with the true error on saved volumes?).

## Rules
- Read-only on the repos. No edits, no git operations, no sbatch/scancel, no GPU jobs. Light CPU probes on saved
  outputs are welcome; put any script/output under
  `/tmp/claude-114459240/-home-minsukc-vggt/43e44394-a450-4b8d-b429-d986a6077fe5/scratchpad/ens_debate/<your letter>/`.
  Label every number as MEASURED (by you, with the command/file) or CITED (doc + section) or UNVERIFIED.
- Never assert without evidence. Distinguish hypothesis from measured fact.
- Output (≤ 900 words): verdict (viable / viable-with-changes / not viable), your residual choice and why,
  training recipe, the decisive cheap experiment with a go/no-go threshold, and the strongest argument against
  your own position.
