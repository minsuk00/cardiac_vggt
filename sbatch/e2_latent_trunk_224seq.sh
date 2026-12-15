#!/bin/bash
# E2 at 224, physiological acquisition: latent.train_trunk_seq (per plane K~U{2..12} CONSECUTIVE frames;
# reference plane = its own K-frame window with only the target frame anchored). Val at N=12.
# Requeue-safe: SIGUSR1 600 s before the limit -> save last.pt -> requeue -> resume.
# Submit from the vggt-latent2 worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 sbatch/e2_latent_trunk_224seq.sh
#SBATCH --job-name=e2_trunk_224seq
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=14-00:00:00
#SBATCH --gpu_cmode=shared
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT=${OUT:-temp/owned1/e2/trunk224seq_s10000}
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -u -m latent.train_trunk_seq --arm rand --steps 10000 --val-every 2000 --eval-n 12 --k-range 2,12 --ckpt-every 1000 --out "$OUT" &
PID=$!
trap 'echo "[sbatch] USR1 -> trainer"; kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID
