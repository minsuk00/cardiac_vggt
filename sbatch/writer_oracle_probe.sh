#!/bin/bash
# Multi-frame writer study, step 3: no-training oracle probe on af60/hrv60, sharded over a job array.
# Submit from the vggt-writer worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 sbatch/writer_oracle_probe.sh
#SBATCH --job-name=writer_oracle
#SBATCH --partition=spgpu2
#SBATCH --account=jjparkcv_owned1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48g
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=slurm_logs/writer_oracle_%A_%a.log

set -euo pipefail
sleep $((SLURM_ARRAY_TASK_ID * 15))
cd "$SLURM_SUBMIT_DIR"
OUT=${OUT:-temp/writer/oracle_probe_v2}
/home/minsukc/micromamba/envs/svr/bin/python -u tools/writer/oracle_probe.py \
    --shard "$SLURM_ARRAY_TASK_ID" --nshard 4 --out "$OUT"
