# 145 — Target-phase query (φ) instead of a reference frame: design debate

> **TL;DR & takeaway** (2026-12-08; 5 agents × 2 rounds + 3 agents × 1 round; CPU probes only, nothing trained)
> - **Proposal (user):** drop the marked reference frame. Condition and supervise the all-phase vote (arm R, N=60)
>   on a ground-truth target-phase scalar normalised so that 0–1 means the same cardiac state for every subject.
>   Query φ=0 for ED, φ=0.5 for ES, or sweep φ for a cine.
> - **Verdict: a sound replacement candidate, not only a diagnostic.** All debaters converged on: replace R with P if
>   P is non-inferior under the pre-registered rule (§6). P is simpler and more deployable: R needs someone to pick
>   the mid-plane frame at the wanted state, which is itself an inference-time input-phase label. P stays inside the
>   contract (docs/04): only the target is labelled; input frames stay unlabelled.
> - **The headroom is real and sits in what P changes (MEASURED, 30 val, saved maps):** with breathing handled R's
>   way (R's c and Δ), a perfect per-frame phase prior on R's weights gives **+6.7 dB, 30/30 subjects**
>   (36.70 vs 30.00 dB). Phase ranking off the reference plane is weak even with breathing controlled (partial
>   Spearman 0.41). P only names the target, so the model must still infer each input frame's state from content;
>   P ≈ R is the most likely single outcome, P > R is plausible.
> - **Coordinate (MEASURED on all 898 subjects):** circular, landmark-warped φ per subject from its own LV curve:
>   ED = 0, ES = 0.5, LV refilled to 80 % = 0.895, linear in cine position between anchors, fed as Fourier
>   (cos, sin 2πkφ). Across-subject SD of normalised LV volume: stored index 0.188 → R-R time 0.174 → ED/ES
>   anchors 0.126 → ED/ES/D anchors 0.094. Raw LV-volume % is rejected as the condition: it is 2-to-1 (systole and
>   diastole share values) and R's misses are already mostly systole↔diastole confusions (16/19).
> - **Why 0.5, not 1:** φ is a circle, so ED is both 0 and 1. ES must be interior. The value is a convention
>   (0.35 and 0.5 give identical per-leg spread); 0.5 matches the measured cohort mean ES position 0.479. The cycle
>   is not symmetric (systole ≈ 546 − 2.1·HR ms, Weissler 1968), so each subject's own ED and ES are anchored.
> - **AF / representative cycle (real-time input):** each RT plane holds ~5 beats, and different planes hold
>   different beats, so in real AF "the heart at φ" is necessarily a combination over beats. R is no different off
>   its reference plane (it already mixes beats there). Real-time AF practice measures per beat and averages the
>   numbers (Yin 2022; echo: ≥ 5 beats or index beat); the open risk is that a beat-blended volume's EF ≠ the mean
>   per-beat EF. Our simulator cannot test this (AF changes timing only, docs/110). (The gated-cine pooling point in
>   §3.6 concerns only our training GT, not the target acquisition, which is real-time.)
> - **Comparison:** full test (180 × af60/hrv60) at N=60, inputs byte-identical to R, same GT per target, paired
>   per-subject bootstrap (refclean_gate style). Headline: EDV / ESV error, EF bias and slope, then |ΔEF|, VTC NMAE,
>   heart PSNR. |ΔEF| alone is not enough: docs/143 showed it can improve through error cancellation.
> - **Next (not run, needs a go):** new worktree branched after vggt-iter2's uncommitted Rclean work is committed
>   (R_rerun and the gate script depend on it); reproduce R_rerun's step-25 loss; add P as a default-off flag;
>   train P_φ (~25 GPU-h L40S incl. eval).

Everything below is the agent-facing record.

## 1. Setting and premise

- Task: reconstruct the volume at a target cardiac state from all-phase input (N = 60 consecutive frames per SAX
  plane, simulated from gated cine + breathing + af60/hrv60 rhythm arms). Current model: the every-frame vote,
  arm R (docs/138): per-frame Δ + confidence c, splat real pixels; N=60 |ΔEF| ≈ 3 pp, heart PSNR ≈ 30 dB.
- Current conditioning (READ `latent/trunk_g.py:140-143`): one frame — the target frame of the reference plane —
  gets `camera_token[0]`/`register_token[0]`; every other frame index 1. That frame also votes and carries ~75 % of
  its plane's heart weight (MEASURED, saved maps).
- Bottleneck (docs/144 §6b): frame selection. Best true frame per plane, no Δ: 41.2 dB vs R 30.0 dB.
- Contract (docs/04): the model knows only z per input frame; input t and r are unknown; the target is a free
  query. Labelling input frames (ECG, self-gating, LV-area curves, clustering) is forbidden.
- History: docs/24/25 — a content-free `target_t` index (k/12 of R-R) caused timing drift and flat EF in the
  ONE-frame-per-slice regime. With N = 60 every plane sees ED and ES, so amplitude is observable; linear R-R time
  is still a bad coordinate (ES falls 2–10 bins after ED across 898 subjects).

## 2. Agents and rounds

- Round 1 (5): classical SVR literature, coordinate design, implementation + controls, skeptic, deep-learning
  literature.
- Round 2 (same 5): user's pushback (AF "target phase is not beat-averaged"; "replacement, not diagnostic";
  "train subjects already have LV segs" — MEASURED true). Roles: skeptic, advocate, clinical AF definition,
  coordinate finalisation (measured), implementation re-measure.
- Round 3 (3): user's questions (why ES = 0.5 not 1, symmetry, evidence; beat-to-beat variation; "all methods
  average"; EF as the endpoint; how to compare; how to normalise). Roles: physiology evidence, normalisation
  (measured, figures), comparison protocol + worktree base.

Evidence marks: MEASURED (run this session), READ (file:line or paper; web sources mostly abstract/snippet level),
RECALLED (unverified), INFER.

## 3. Findings

### 3.1 Precedent
- Classical SVR / 4D cine reconstruct per normalised R-R phase (XD-GRASP, 5D free-running Di Sopra 2019, fetal 4D
  van Amerom 2019 arXiv 1812.02249, CiNeVol with Feinstein's bilinear systole rule), **but always by labelling the
  inputs** (ECG or self-gating). READ abstract-level. That part is forbidden here.
- No precedent found for a scalar target query over unlabelled inputs (two independent sweeps; absence not
  proven). Label-free manifold methods (SToRM, Gen-SToRM) reconstruct every frame, not a queried phase.
- PhaseFlow3D (arXiv 2610.09185, READ abstract): ED/ES-anchored piecewise-linear phase beats linear time
  (RMSE 3.8 vs 6.2 % of cycle). Atlas convention ED→0, ES→0.35 (READ snippet).
- The user's claim "traditional SVR all do this" is half right: they condition the output on a normalised phase,
  but get it by labelling the inputs.

### 3.2 Simulation facts (READ)
- Every GT target and every input frame is `render_phase(gt, pos)`, pos ∈ [0, 12) on the subject's own 12-phase
  cine (`evaluation/src/engine/build_af_bundle.py:280-290, 365`; `latent/train.py:83-89`). AF/HRV change timing,
  never what a phase looks like (docs/110:154-160).
- ⇒ a φ that is a bijection of pos loses no target information in this benchmark; the benchmark also cannot show
  what φ gives up in real AF.
- Per-frame metadata exists: `rhythm.pos_per_plane`, `ref_pos`, `beat_per_plane` in bundle manifests.

### 3.3 Labels (MEASURED, 898/898)
- Every curated-v2 subject has `sax/heart_seg.nii.gz` with 12 phases (nnU-Net Task114, docs/39; EF vs ACDC manual
  r = 0.962), plus `heart_seg_canonical.nii.gz` and `scratch/data/whs/cardiac_phase.csv`. Native vs canonical:
  |ΔEF| mean 0.35 pp, max 2.6 pp.
- Seg argmax/argmin = cardiac_phase.csv ED/ES 898/898 (same source, consistency only).
- **Do not use manifest `ed`/`es`:** `ed` = seg argmax in 745/898; `es` matches 180/305.
- Flag for review: 20 subjects with ED→ES length outside [3, 9] bins (possible seg/ED failures).

### 3.4 Coordinate (MEASURED; figure `temp/phasecond_figs/phase_normalization.png`)

| coordinate | across-subject SD of normalised LV volume |
|---|---|
| stored phase index | 0.188 |
| k/12 from ED (R-R time) | 0.174 |
| φ, ED/ES anchors | 0.126 |
| φ, ED/ES/D anchors | **0.094** |

SD is zero at anchors by construction; the independent RV check still improves (diastolic RV SD 0.180 → 0.149).

- ES anchor value is a convention: per leg, 0.35 and 0.5 give identical SD (systole LV 0.094, diastole 0.157).
  Per-cohort ES anchors are worse (0.146). Choose 0.5 (≈ cohort mean, keeps φ close to time).
- Systole share of the cycle (`temp/phasecond_figs/systole_fraction_by_source.png`): mean 0.479 ± 0.113;
  ACDC 0.416, M&Ms 0.414, CMRx23 0.502, CMRx24 0.486, CMRx25 0.540. No HR/R-R metadata exists to test against
  heart rate. Consistent with Weissler (ES ≈ 0.37–0.54 of R-R at 50–90 bpm; INFER from the equation).
- User's (LV-volume %, branch) ψ: best diastolic alignment (RV SD 0.133) but ~1.6 bins near ED collapse to one
  label and 7.8 % of subjects are non-monotone. Kept as a diagnostic arm only; its volume logic survives as the
  80 %-refill anchor D.
- ES = 1 alternatives: the two-leg coordinate (ED 0 → ES 1 → ED 2) is φ × 2, same information. Volume % with
  ES = 1 loses the branch.

Label recipe:
```
v[0..11] = LV volume per stored phase (heart_seg label 1)
ed, es   = argmax(v), argmin(v)                     # not manifest ed/es
f        = (v - v.min()) / (v.max() - v.min())
Ls       = (es - ed) % 12                           # flag if not in [3, 9]
uD       = first u >= Ls with f(ed + u) >= 0.8      # linear interp, cyclic
phi(pos): u = (pos - ed) % 12
          u < Ls -> 0.5 * u / Ls
          u < uD -> 0.5 + 0.395 * (u - Ls) / (uD - Ls)
          else   -> 0.895 + 0.105 * (u - uD) / (12 - uD)
cond     = [cos 2πkφ, sin 2πkφ], k = 1..K
```

### 3.5 Headroom (MEASURED, 30 val, `temp/owned1/iter3/errmaps30/`; re-vote with R's c and Δ reproduces 30.00 dB)

| selection | heart PSNR | vs R | better than R |
|---|---|---|---|
| R | 30.00 | — | — |
| nearest-phase top-1, no Δ | 23.58 | −6.43 | 1/30 |
| nearest-phase top-1, rigid true-breathing shift | 25.97 | −4.03 | 5/30 |
| phase-only soft weights σ=0.5, R's Δ | 30.27 | +0.27 | 17/30 |
| **R's c + perfect phase prior, R's Δ** | **36.70** | **+6.69** | **30/30** |
| phase + breathing oracle top-1, R's Δ | 32.40 | +2.39 | 19/30 |
| phase + breathing oracle top-1, no Δ | 41.04 | +11.0 | 30/30 |

- Round 1's "phase-only top-1 < R ⇒ P cannot help" compared a hard pick with R's soft fusion; retracted.
- R's c carries mostly breathing: Spearman with breathing quietness 0.66 (partial 0.72) vs phase closeness 0.31
  (partial 0.41), 274 non-reference heart planes.
- Implied target phase from R's weights: median error 1.44/12 cycle; misses mostly iso-volume systole↔diastole
  (16/19).
- The +6.7 dB ceiling uses each INPUT frame's phase (forbidden at inference) and is the same for R and P. Direct
  supervision of c toward phase ranking earlier moved ρ only 0.25 → 0.39, ≤ +0.09 dB (lf docs/143 §6.3).

### 3.6 AF and the representative cycle
- Gated segmented cine pools k-space over ~8–16 beats (RECALLED); our GT is a representative cycle.
- Segmented cine, 5D, fetal 4D SVR, CiNeVol: all output a multi-beat cycle. Exception: clinical real-time CMR in
  AF measures volumes per beat, then averages the numbers (Yin 2022, Front CVM 10.3389/fcvm.2022.896816, READ abs).
- Echo in AF: average ≥ 5 beats (ASE/EACVI, consensus) or the index beat (RATE-AF, Heart 2021, PMID 33692093;
  LVEF CoV 32 % index vs 51 % 5-beat).
- Beat-to-beat EF variation: small in sinus rhythm (a few pp; INFER), large in AF (Yin 2022).
- SCMR 2020 (PMC7066763): segmented cine in arrhythmia overestimates ESV, underestimates EF — the risk for any
  data-averaging method, P included.
- R is beat-specific only on its reference plane (lf docs/142: beat information enters only there; other planes
  hold fixed ~1.5 s windows). Its off-plane output is a cross-beat composite. R reproduced the AF patient's
  per-beat EF 48/40/46 % on real MIITT RT; P cannot express that.

## 4. Implementation (READ, not built)
- Data: `oracle_episode` returns φ(target pos) from the subject's LV curve.
- Model: `is_ref` all False; `cam += phi_emb(φ)` on every frame's camera token; `phi_emb` = Linear(Fourier k=1..8),
  zero-initialised last layer, lr 2e-4 group; `cond` in `ARM_KEYS`.
- Reference frame kept present but unmarked ⇒ N=60 inputs byte-identical to R.
- Tests: same seed ⇒ `images`/`frames` byte-equal between R and P; `is_ref` differs at exactly one index; P at init
  equals R with the marker off.
- Base: R_rerun was trained from vggt-iter2's working tree; P touches uncommitted files there (`latent/train.py`,
  `train_splat.py`, `eval_vote.py`, `train_trunk_seq.py`; untracked `latent/scripts/refclean_gate.py`,
  `latent/test_ref_clean.py`). Commit that work first, branch from it, reproduce R_rerun's step-25 loss
  0.028987540 before adding P.

## 5. Comparison protocol
- Test: full 180 × af60/hrv60 via `latent/vote_eval_full.sh` → `eval_vote_full.py`, N ∈ {1, 6, 12, 24, 60};
  headline N=60, N=12 secondary. 20-subject eval60 as a fast gate.
- Targets: each of the 60 reference-plane frames t; GT = `gt/gt_t{t}` (`eval_vote.py:170-175`). P is queried with
  φ(`rhythm.ref_pos[t]`) — uses GT timing (a timing leak, not a volume leak); label it.
- EF estimators: (i) matched — LV curve over the same 60 targets, `ef_of` = (max − min)/max (`ef_dice.py:227`),
  VTC NMAE (`ef_eval.py:196`), Dice at GT ED/ES; for R this is also its deployable estimator. (ii) P deployable —
  24-value φ sweep, EF from that curve. Report EDV/ESV separately (60-target max/min is biased outward vs a sweep).
- Metrics in order: EDV error, ESV error (signed, ml); EF bias and slope per rhythm; |ΔEF|; VTC NMAE; heart PSNR,
  holes, LV Dice.
- Stats: subject is the unit (af60/hrv60 averaged), paired mean/median, 10k bootstrap CI, fraction improved
  (`latent/scripts/refclean_gate.py`).
- Controls: R_rerun (full-test eval to be confirmed/run, ~5–10 GPU-h) and R seed 1 (`vote_full/R_seed1` in
  vggt-latent-fusion). Second P seed if any margin < 0.3 pp EF or < 0.5 NMAE.
- MIITT real RT (n = 3, `eval_miitt_rt.py`): descriptive; P gives one φ-sweep EF, R beat-resolved EF.
- Mechanism check after training: re-dump error maps for P; if off-reference partial ρ of c vs Δφ is not above
  R's 0.41, a P gain is not from better matching.

## 6. Pre-registered decision rule (consensus)
P replaces R if, paired per subject (2 seeds when a margin is small), all hold:
1. EDV and ESV error each not worse by more than ~2 ml.
2. |EF bias| not worse by more than 0.5 pp; EF slope within 0.05; |ΔEF| (both estimators) not worse by more than
   0.5 pp.
3. VTC NMAE not worse by more than 0.5 pp.
4. Matched-target heart PSNR ≥ R − 0.2 dB; heart holes not increased.
5. MIITT: periodic VTC, 0 heart holes, EF within 7 pp of gated on all 3 subjects; the AF patient's sweep EF inside
   R's per-beat range (40–48 %).
6. The user accepts losing per-beat output (or ships a condition-dropout hybrid later).

Superiority ("the reference encoder was the limit") additionally needs off-reference phase ρ ≥ R + 0.10 and heart
PSNR ≥ +0.3 dB on ≥ 60 % of subjects. P ≈ R alone would show only that neither conditioning solves input-state
matching.

## 7. Arms and order
1. P_φ (3-anchor φ, reference present but unmarked) vs R_rerun + R seed 1. ~25 GPU-h.
2. Cheap side tests (~1 GPU-h, eval-only on frozen R): move the marker to other mid-plane frames with known φ;
   linear probe of R's frame tokens for each frame's branch (contracting vs filling) — decides whether single
   frames reveal their branch (the skeptic's crux).
3. Only if P_φ is close to R: PR (φ + marker), then a CFG-style condition-dropout model (ref-only / φ-only / both).
4. Dropped: P_vol as the main arm (2-to-1). Later: a beat-varying AF simulator, the only way to test §3.6.

## 8. Scripts and figures (scratch, not committed)
- `/tmp/claude-114459240/s/936775784616/scratchpad/curves.py`, `anchor.py`, `extra.py`, `r3.py` — LV curves and
  coordinate analysis (898 subjects).
- `/tmp/claude-114459240/s/936775784616/scratchpad/phase_diag.py`, `phase_diag2.py` — headroom table §3.5.
- Figures: `temp/phasecond_figs/phase_normalization.png`, `temp/phasecond_figs/systole_fraction_by_source.png`.
- Move the scripts into `latent/scripts/` when the new worktree is created (provenance for §3.4–3.5).
- Round 4: `scratchpad/legs/legs.py`, `summ.py`, `all.json`; `scratchpad/spec/labels.py`, `out.txt`; figure
  `temp/phasecond_figs/legs_cross_vs_same.png`.

## 8b. Round 4 — folded ED=0/ES=1 label vs leg-aware (3 agents)
Question (user): label on 0–1 with ED=0, ES=1; must ED→ES and ES→ED be distinguished?
- MEASURED (898 subj, gated GT cine + heart_seg): at matched LV fraction (|Δf|≈0.04), systolic vs diastolic
  phase PSNR in the heart bbox 23.6 dB vs same-leg matched-|Δf| 28.4 dB; paired −4.6 dB [−5.6, −3.6], worse in
  99.0% of subjects, every source. Worse than adjacent phases (26.8 dB). RV Δvol 11% vs 6% of range; MYO Dice
  0.85 vs 0.92. Caveat: cross-leg pairs are ~4–5 frames apart vs 1 for the control.
- MEASURED (labels.py): within one label bin, same-subject RV range 0.216 (folded, time) / 0.175 (folded, LV vol)
  vs 0.05 for every leg-aware variant (bin-width floor). Across-subject LV SD: leg_time3 0.096.
- LITERATURE: LV nearly retraces longitudinally at matched volume (Kerstens 2023 IJC 378:144, uncoupling
  0.05 ± 1.14 %-strain vs ~18% GLS, VERIFIED); thin torsion–volume loop (Schiros 2014 JCMR 16:70, VERIFIED);
  atria differ by leg (Maceira 2016 JCMR 18:64, LA reservoir 44 / conduit 27 / booster 18 mL, VERIFIED);
  atrial kick and diastasis exist only in diastole. Amplitude-only binning in 4D-CT is split by direction
  because of hysteresis (RECALLED). No paper tests a folded cardiac label.
- Verdict: folding is enough to read EF (ED, ES are shared endpoints) but maps different volumes to one
  training target, so the L1 loss learns their average. Keep the leg. Training label = leg_time3 φ (§3.4
  recipe, ED=0≡1, ES=0.5, 80% refill=0.895, Fourier k=1..8); the user's ED=0→ES=1 scale is its readout
  s = 2φ (systole), 2−2φ (diastole) plus leg bit = (φ ≥ 0.5). Raw s + bit as model input is rejected: it is
  discontinuous at ES.

## 8c. Round 5 — where the anchors come from; is D (80 % refill) defensible (3 agents)
- MEASURED (898, `scratchpad/fill/fill.py`, `extra.py`; fig `temp/phasecond_figs/fill_phases.png`):
  - Systole is front-loaded, not linear: f at mid-systole 0.38 [0.31–0.48] (CMRx 0.33–0.37; ACDC/M&Ms ~0.47,
    sigmoid). Last quarter is a slow tail (f@75% 0.11).
  - Diastolic timing varies widely per subject: time to 80 % refill = 0.83 of diastole, SD 0.15, range
    0.24–0.97. Classic rapid-fill / plateau / atrial-kick shape clear in ACDC/M&Ms only; CMRx25 fills late
    (median f = 0.51 one frame before ED; cause unchecked).
  - Threshold sweep, RV diastolic SD (independent check): ED+ES only 0.180; D90 0.161; D80 0.149; D70 0.139;
    D60 0.132; best ≈ 0.40 (0.128), flat 0.30–0.55. 80 % is on the slope, not optimal. Second anchor adds ≤ 0.004.
  - 47 % of 80 % crossings lie in the last interval before ED (CMRx25 78 %): D is pure interpolation there.
- LITERATURE: piecewise-linear landmark time warping is standard (Duchateau STIA 2012; Sanchez-Martinez MedIA
  2017 — QRS, valve events, P-wave; VERIFIED). ES at a fixed cohort-typical value has precedent (Medrano-Gracia,
  ES = 0.35, RECALLED). No source uses 80 % refill; fractional-recovery times are precedented at 50 % (Wu JCMR
  2014 DSVRT50, 40–80 % tested; VERIFIED). Atrial share of filling rises with age (~20 % → ~50 %, RECALLED), so
  80 % falls inside atrial systole in older hearts; diastasis vanishes at high HR (Chung 2004, VERIFIED).
- REVIEWER: D is the highest-cost, unproven part (EF uses only ED/ES). Bigger risks: EF from label prior (needs
  counterfactual-input + EF-tertile slope test), GT-timing leak in matched-target eval (headline sweep-only),
  missing plain-time arm (P_time k/12).
- Verdict: main design = ED/ES-only φ (ED = 0, ES = 0.5). If a diastolic anchor is used, use 50 % refill
  (data-optimal plateau 0.30–0.55, DSVRT50 precedent, resolvable at 12 phases), not 80 %, as an ablation arm.
  (Superseded by §8d.)

## 8d. Round 6 — time (T), time + 50 % anchor (T+D50), volume fraction (V), hybrid (H) (5 agents)
Scripts: `scratchpad/r6/{vol,time,seg,img}/`. Brief: `scratchpad/brief_r6.md`. D50 = first post-ES f ≥ 0.5,
mapped to cohort-mean 0.784 (all 898 have it). Votes: vol → T+D50; time → T+D50; img → T+D50; seg → H(0.7);
judge → T.
- RV SD, the only LV-independent alignment check (MEASURED, two scripts agree): T 0.161 (dia 0.181);
  T+D50 0.136–0.138 (dia 0.130–0.132); H(0.5) 0.135; H(0.7) 0.132–0.134; V 0.137–0.138. T+D50 ≈ V.
- Within-subject collapse (unresolvable; L1 learns the mean), labels within 0.05 at the 12 GT phases: T 1.9 % of
  phases, T+D50 12 % (adjacent late-diastole frames only), H(0.7) 44 %, V 55.5 % (gaps up to 6 frames).
  Collapsed pairs are ~27–29 dB apart (as different as adjacent phases). At ε = 0.02: T, T+D50 0 %; V 28 %.
- Seg noise: nnU-Net vs manual (out-of-sample ACDC / M&Ms test) LV volume error ED 4–6 %, ES 7–10 %; ED/ES frame
  differs from manual in 30–45 % but mostly at near-ties (gap 3–4 % of SV). At σ = 2–3 % per frame, mean label
  shift < ¼ frame for all four; T/T+D50 have heavier tails (ED/ES flip 14–22 % → whole leg shifts); V/H thinner.
  Not decisive. ES argmin near-tie (2nd lowest within 1 % EDV) in 32 % of subjects.
- Resolvability of T's across-subject spread from visible features (EF, EDV, RVEF, source): CV R² 0.44 for d50;
  explains ~30–38 % of diastolic LV variance (lower bound; the network sees images).
- Literature: PhaseFlow (arXiv 2610.09397) used a cumulative |ΔLV area| phase (V-like); the same group's
  PhaseFlow3D (arXiv 2610.09185) switched to piecewise-linear ED→0, ES→π (T) (VERIFIED, no reason given).
  Amplitude-only binning fails on plateaus/hysteresis (4D-CT; VERIFIED abstracts). V also makes the VTC
  degenerate (predicted LV linear in φ by construction) and needs each GT phase segmented to form its query.
- Decision: main = T+D50 (ED 0, ES 0.5, LV 50 % refill 0.784, linear in time between). Ablation/fallback = T.
  Implemented with the D50 anchor at 0.75 instead of 0.784 (user decision 2026-12-10): a common monotone
  relabel of every subject, so which states share a label — the alignment and the ambiguity — is unchanged.
  The user also asked to train V (P_vol) as an arm alongside T (P_time2) and T+D50 (P_time3); see docs/146.
  V and H rejected (within-subject collapse, circular VTC). Open hardening: sub-frame ED/ES (parabolic argmin) to
  reduce near-tie flips — untested.

## 9. Key references
van Amerom 2019 (arXiv 1812.02249); Di Sopra 2019 (MRM 82:2118); Feng XD-GRASP 2016; Weissler 1968 (Circulation
37:149); PhaseFlow3D (arXiv 2610.09185); Perperidis 2005 (MedIA 9:441); SToRM (TMI 2016), Gen-SToRM (arXiv
2102.00034); NISF (arXiv 2309.08643); ASE/EACVI chamber quantification (Lang 2015); RATE-AF index beat (PMID
33692093); SCMR post-processing 2020 (PMC7066763); Yin 2022 (10.3389/fcvm.2022.896816); CFG (arXiv 2207.12598);
FiLM (arXiv 1709.07871). Most read at abstract/snippet level only.
