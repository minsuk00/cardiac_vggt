#!/bin/bash
# E2: train the latent trunk (latent/train_trunk.py), rand arm. Requeue-safe: SIGUSR1 (600 s before
# the limit; a last.pt with optimizer is 7.4 GB and took ~5 min to write to GPFS) -> the trainer saves
# last.pt at the next step boundary and exits -> the job requeues and resumes from it.
# Submit from the vggt-latent2 worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 sbatch/e2_latent_trunk.sh
#SBATCH --job-name=e2_trunk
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
OUT=${OUT:-temp/owned1/e2/trunk_rand_s10000}
PY=/home/minsukc/micromamba/envs/svr/bin/python
$PY -u -m latent.train_trunk --arm rand --steps 10000 --val-every 2000 --eval-n 8 --k-range ${KRANGE:-2,8} --ckpt-every 500 --out "$OUT" &
PID=$!
trap 'echo "[sbatch] USR1 -> trainer"; kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID
