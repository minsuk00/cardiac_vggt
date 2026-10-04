# 133 — Refactor verification: the 2026-09-30/10-01 cleanup vs the paper's diff1000 model

> **TL;DR & takeaway**
> (2026-10-02 → 10-04. All runs in a node-local `/tmp` from read-only clones; no repo/data file was changed by the
> runs. Results + scripts: `temp/refactor_verify_20261003/results/` (gitignored, GPFS).)
> 1. **The refactor changed no behaviour.** HEAD `0263022` vs the pre-cleanup `49b3303` vs the paper commit `77f968d`:
>    **bit-identical** training (4+ epochs, 16k metric rows incl. grad norms) and paper-checkpoint val (all 180×40
>    cells, EF, all 360 prediction NIfTIs) in fully-deterministic mode; in normal compiled mode the inductor kernels
>    are the **same program** (64/65 files identical, the 65th differs only in argument order/names).
> 2. **The paper checkpoint reproduces its test numbers through HEAD's eval harness** (af12 test, n=180):
>    EF MAE **7.4886 %** vs stored **7.4903 %**, VTC error **7.2581 %** vs **7.2582 %**. Per-subject gaps equal the
>    paper-era harness's own rerun noise.
> 3. **Retrains: HEAD and paper code are statistically indistinguishable** (4 per arm, from base, paper recipe,
>    epoch 100, test set): EF MAE HEAD 14.17±1.52 vs paper code 18.88±7.56 (p=0.30; one paper-code outlier,
>    without it 15.29±2.88, p=0.59), VTC 10.66±0.36 vs 12.40±2.59 (p=0.27). The paper's own run at epoch 100:
>    14.01 / 10.14. With n=4 the CIs only exclude large differences; the equivalence claim rests on (1).
> 4. **Training this recipe is noisy in a specific way:** EF is learned in an abrupt switch whose onset varies by
>    run (paper run ≈ epoch 44, 8 reruns ≈ 48–68, both code versions). Around it, one checkpoint can be 10–20 EF
>    points off; at fixed LR, single epochs also swing (paper run: 18 → 50 → 23 % val EF MAE at epochs 64–68).
>    Do not compare models by a single mid-training checkpoint.
> 5. **No code can reproduce the paper's training log bit-for-bit** — not even its own commit (compiled-mode
>    nondeterminism; the commit re-run on the paper's node differed at step 0 by up to 6e-3 rel). The data
>    pipeline does reproduce it exactly (step-0 sampling/respiratory metrics, identity baseline 1661/1668).
> 6. **Open (extension running):** 4 HEAD retrains resumed epoch 100 → 300 (`r300_new_1..4`, verified to continue
>    at the paper's exact LR); final EF MAE / VTC vs the paper's 7.49 / 7.26 lands ~2026-10-07 in
>    `temp/refactor_verify_20261003/resume300/`. Update §6 when in.

## 1. What was verified and how

Code versions (read-only `git clone` each, run from `/tmp`): paper `77f968d` (run `210823094_final518_diff1000_curated898`,
launched from a dirty tree), pre-cleanup `49b3303`, HEAD `0263022`. Env identical to the paper run (torch 2.13.0+cu130,
L40S; no package changed after 2026-08-20). Runner: `scripts/run.py` calls each version's `launch.main()` in-process.

**Deterministic mode** (`--fulldet`): `torch.use_deterministic_algorithms(True)` (strict), eager attention, and a
pure-torch trilinear stand-in for 5-D `F.grid_sample` on the autograd path (`scripts/detpatch.py`; the CUDA
`grid_sampler_3d_backward` uses atomics). Same patch for every version; matches the CUDA kernel to float precision
(fwd 2e-7, grad 6e-5 abs at |g|≈500). Two HEAD runs on different nodes: bit-identical (150/150 rows).

| Check | Result |
|---|---|
| Resolved config (`run_meta.jsonl`) | `49b3303` == paper run (only paths/names); HEAD differs only by deliberate restructuring + val-visual cadences |
| Paper ckpt → full val, deterministic, 3 versions | bit-identical: 40/40 cols × 180 rows, 171 val rows, EF, 360 NIfTIs (md5) |
| Paper ckpt → val, compiled, vs logged epoch 299 | bbox 25.0221 vs 25.0222, motion 21.0522 vs 21.0522, EF slope 0.932 vs 0.933 |
| Training from base, deterministic, 3 versions | bit-identical through 4+ epochs (16,189 rows, per-epoch reseeds, epoch-3 visual-cadence difference) |
| Compiled kernels paper vs HEAD | 64/65 identical; 65th = arg order / symbol names only |
| Removed TV loss | 0.0 on all 37,680 paper train rows |

## 2. Paper key metrics: checkpoint through HEAD's harness

Protocol = the paper's (`provenance.txt`: `run_vggt.py --split test --arms breath --input scatter`, then
`score/run.py`, `ef_dice.py dump` → nnU-Net Task114 3d_fullres → `ef_dice.py score`). Inputs copied (not linked) into
a `/tmp` clone's `evaluation/volumes` (bundle dirs + GT-seg cache only).

| | EF MAE % | VTC err % |
|---|---|---|
| stored (`evaluation/metric_results/test/*_af12/ef/vggt_final518_diff1000_ep300.json`) | 7.4903 | 7.2582 |
| HEAD harness | 7.4886 | 7.2581 |
| paper-era harness `3fa420a` (control) | 7.4894 | n/a (no VTC in that scorer) |

Recons differ from the stored ones by ≤1e-6 (2,160 volumes; splat atomics); that occasionally flips an nnU-Net voxel:
per-subject EF |Δ| max 0.083 for both HEAD and the control. The stored results were written from an uncommitted tree
(`bcc0318` in provenance lacks `*_af12`; first committed in `3fa420a`).

## 3. Retrains: paper code vs HEAD

From base, paper recipe with `max_epochs=300` (LR/seeds identical to the paper log — measured), stopped after epoch
100, 48 GB jobs, 4 per arm, eval in-job with HEAD's harness. Test set, n=180:

| | EF MAE % (ep 100) | VTC % (ep 100) | EF MAE % (ep 50) | VTC % (ep 50) |
|---|---|---|---|---|
| paper's original run | 14.01 | 10.14 | 30.44 | 16.27 |
| HEAD (4; ep 50 n=5) | 14.17 ± 1.52 | 10.66 ± 0.36 | 37.51 ± 5.57 | 18.28 ± 1.67 |
| paper code (4; ep 50 n=5) | 18.88 ± 7.56 | 12.40 ± 2.59 | 40.55 ± 0.79 | 19.07 ± 0.16 |
| HEAD − paper (95 % CI, Welch p) | −4.7 [−16.5, +7.1], 0.30 | −1.7 [−5.8, +2.3], 0.27 | −3.0 [−9.9, +3.8], 0.29 | −0.8 [−2.9, +1.3], 0.35 |

Per-run epoch 100: HEAD 12.01/14.53/15.57/14.56; paper code 15.99/**29.65**/17.76/12.12. The outlier's val EF MAE
one epoch earlier was 18.6 % (checkpoint_N is saved after epoch index N) → likely a single-epoch swing (not proven).
Without it: 15.29 ± 2.88, p = 0.59. Exact permutation p for the mean gap (70 splits) = 0.26; variance test p = 0.22.

## 4. The EF-learning transition

Val EF MAE sits at ~51–54 % until EF "switches on", then drops to ~20–30 % within ~10 epochs:

| run | onset |
|---|---|
| paper's original run | ≈ 44 |
| HEAD reruns (4) | ≈ 48, 48, 64, 68 |
| paper-code reruns (4) | ≈ 62, 64, 64, 64 (the 2 pmL runs, one per arm: not by epoch 50) |

No difference was found between the original run and its committed code that explains its earlier onset (same metric
names, config, LR, no `.py` changes during the run); chance or the uncommitted launch edits.

## 5. Gotchas found (for future verification work)

- Each SLURM job's `/tmp` is **private**: separate jobs can't share it; `srun --jobid=<id> --overlap` steps can.
- GPUs are in **exclusive compute mode**: a SIGSTOPped training process still holds the device.
- `nnUNet_predict` writes `training_log_*.txt` into the **model-weights folder** on every load (removed afterwards).
- `pkill -f <pattern>` in a job kills same-command processes of **other jobs on the node** — scope kills with
  `scontrol listpids $SLURM_JOB_ID`.
- `checkpoint_N.pt` holds the state after epoch index N (N+1 epochs).

## 6. Extension: 300-epoch resumes (pending)

`r300_new_1..4` = `rt100_new_1..4` checkpoint_100 (full state) → epoch 299, HEAD, launched 2026-10-04 11:34.
Resume verified: epoch 101, step 63430, LR 3.9584661968877147e-05 = paper log at the same step. Results →
`temp/refactor_verify_20261003/resume300/rt100_new_<i>/ef_ep300.json`. Compare with 7.49 / 7.26.
