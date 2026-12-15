#!/bin/bash
# Multi-frame writer training on a frozen CardioStitch trunk (docs/134). One run per job.
# Submit from the vggt-writer worktree root, e.g.:
#   unset ${!SLURM_@}; NAME=w_d4 ARGS="--depth 4" sbatch --account=jjparkcv_owned1 --partition=spgpu2 \
#       --job-name=writer_w_d4 sbatch/writer_train.sh
#SBATCH --partition=spgpu2
#SBATCH --account=jjparkcv_owned1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=14:00:00
#SBATCH --output=slurm_logs/writer_train_%x_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT=scratch/writer/runs/${NAME:?set NAME}
/home/minsukc/micromamba/envs/svr/bin/python -u -m writer.train --out "$OUT" ${ARGS:-}
