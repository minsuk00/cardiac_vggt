#!/bin/bash
# Inference timing on an idle L40S: latent fusion 224 (seq ckpt) vs CardioStitch 224, N = 1..60 frames/plane, D = 15.
# Submit from the vggt-latent2 worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/e2_timing.sh
#SBATCH --job-name=e2_timing
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=0-01:30:00
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
echo "[sbatch] $(hostname)"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
$PY -u -m latent.time_nsweep temp/owned1/e2/trunk224seq_s10000/best.pt
$PY -u -m latent.time_cs
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo DONE
