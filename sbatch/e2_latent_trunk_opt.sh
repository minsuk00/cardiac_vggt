#!/bin/bash
# E2 (compiled trunk): sbatch/e2_latent_trunk.sh with latent.train_trunk_opt (latent/trunk_opt.py:
# same math, torch.compile'd blocks; fp32-equivalent to latent/trunk.py, ~30-35% faster per step).
# Requeue-safe: SIGUSR1 600 s before the limit -> save last.pt -> requeue -> resume.
# Submit from the vggt-latent2 worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 sbatch/e2_latent_trunk_opt.sh
#SBATCH --job-name=e2_trunk_opt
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
OUT=${OUT:-temp/owned1/e2/trunk_opt_rand_s10000}
PY=/home/minsukc/micromamba/envs/svr/bin/python
$PY -u -m latent.train_trunk_opt --arm rand --steps 10000 --val-every 2000 --eval-n 8 --k-range ${KRANGE:-2,8} --ckpt-every 500 --out "$OUT" &
PID=$!
trap 'echo "[sbatch] USR1 -> trainer"; kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID
