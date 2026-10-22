#!/bin/bash
# docs/138 §8: build af60 / hrv60 bundles for all 180 test subjects (latent/build_eval60_full.py), one task per
# source. CPU only; measured ~50 s per subject-arm (MNMs_A1K2P5, D=14) -> mnms (49 x 2) ~1.4 h. Re-runs / requeues
# skip built subjects (build() returns "skipped" when a manifest exists). Output: temp/owned1/eval60_full.
# Submit from the worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv98 latent/build_eval60_full.sh
# then the bit-identity check (probe set + af24/hrv24 prefix) as a dependent job:
#   sbatch --account=jjparkcv98 --dependency=afterok:<array id> --array=0 --job-name=check_e60full \
#     --export=ALL,CHECK=1 latent/build_eval60_full.sh
#SBATCH --account=jjparkcv98
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --time=6:00:00
#SBATCH --array=0-4
#SBATCH --job-name=build_e60full
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTHONPATH=.
SOURCES=(acdc cmrx2023 cmrx2024 cmrx2025 mnms)
echo "[sbatch] $(hostname) task=$SLURM_ARRAY_TASK_ID CHECK=${CHECK:-0}"
if [ "${CHECK:-0}" = 1 ]; then
  $PY -u -m latent.build_eval60_full check
else
  $PY -u -m latent.build_eval60_full build --sources "${SOURCES[$SLURM_ARRAY_TASK_ID]}"
fi
echo "[sbatch] done"
