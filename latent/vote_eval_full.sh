#!/bin/bash
# docs/138 §8: N sweep (1, 6, 12, 24, 60) of ONE model on the full test split (latent/eval_vote_full.py).
# Array task i = (cohort i // 3, part i % 3): 10 cohorts (5 sources x af60/hrv60) x 3 parts = 30 tasks.
# Per task: test (every frame a target) -> ef manifest -> CineMA-acdc seg (evaluation/src/engine/run_seg.sh)
# -> EF/VTC/Dice score. Seg masks + inputs end packed in <task>/ef_nifti.tar (GPFS). Resumable: finished subjects are
# skipped, the manifest is kept when unchanged, existing segs are skipped. Merge after all tasks:
#   python -m latent.eval_vote_full merge --out $OUT
# Submit from the worktree root (bundles must be built and checked first):
#   unset ${!SLURM_@}; CKPT=temp/owned1/vote/R_v2/best.pt OUT=temp/owned1/vote_full/R \
#     sbatch -J vfull_R --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/vote_eval_full.sh
#SBATCH --job-name=vote_full
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=1-00:00:00
#SBATCH --array=0-29%5
#SBATCH --gpu_cmode=shared
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${CKPT:?set CKPT}" "${OUT:?set OUT}"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
I=$SLURM_ARRAY_TASK_ID
echo "[sbatch] $(hostname) CKPT=$CKPT OUT=$OUT task=$I"
TD="$OUT/tasks/$($PY -c "from latent.eval_vote_full import task_of; c, k = task_of($I, 3); print(f'{c}_p{k}')")"
[ -f "$TD/ef_nifti.tar" ] && { echo "[sbatch] $TD already scored + packed"; exit 0; }
$PY -u -m latent.eval_vote_full test --ckpt "$CKPT" --out "$OUT" --task $I --ns "${NS:-1,6,12,24,60}" ${ROOT:+--root "$ROOT"}
$PY -u -m latent.eval_vote_full manifest --out "$OUT" --task $I ${ROOT:+--root "$ROOT"}
# CineMA-acdc, in its own dirs so it never mixes with the older Task114 ef_seg/ and ef/
export SEG_CFG=cinema_acdc SFX=_cinema_acdc CINEMA_ROI_ROOTS="${ROOT:-temp/owned1/eval60_full}"
bash evaluation/src/engine/run_seg.sh "$TD/ef_in" "$TD/ef_seg$SFX"
$PY -u -m latent.ef_score_gt score --inp "$TD/ef_in" --seg "$TD/ef_seg$SFX" --out "$TD/ef$SFX" --figs "$TD/ef$SFX"
$PY -u -m latent.eval_vote_full sweep --out "$OUT" --task $I        # arm P's q60 LV curves, before the segs are packed
bash latent/scripts/pack_ef.sh "$TD"         # ~10k NIfTIs -> 1 tar: the owned1 fileset is inode-capped (docs/139 §3)
echo "[sbatch] done"
