#!/bin/bash
# Inference time + peak memory vs N at 224 / 336 / 518, latent fusion vote model vs CardioStitch, D = 15,
# one idle L40S (latent/time_res.py). Submit from the worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/time_res.sh
#SBATCH --job-name=time_res
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=0-03:00:00
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
OUT=temp/owned1/timing_res
echo "[sbatch] $(hostname)"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
for m in lf cs; do
  for r in 224 336 518; do
    $PY -u -m latent.time_res --model $m --img $r --out $OUT/${m}${r}.json
  done
done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo DONE
