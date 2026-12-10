#!/bin/bash
# In-trunk feedback arms (latent/train_trunk_iter.py, docs/141 §6). One job per arm, frozen base = arm R.
#   iter    GT-free feedback re-attended by blocks 12-23     zero    same, feedback zeroed
#   oracle  feedback from the GT volume (diagnostic)         ft      blocks 12-23 + head fine-tuned, no loop
# Requeue-safe: SIGUSR1 1800 s before the limit -> save last.pt -> requeue -> resume.
# Submit from the worktree root (48g, 5 cpus, 1 L40S):
#   unset ${!SLURM_@}; ARM=iter OUT=temp/owned1/iter2/t_iter sbatch --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/trunk_train.sh
#SBATCH --job-name=trunk
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=3-00:00:00
#SBATCH --gpu_cmode=shared
#SBATCH --requeue
#SBATCH --signal=B:USR1@1800
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${ARM:?set ARM=iter|zero|oracle|ft}" "${OUT:?set OUT}"
STEPS=${STEPS:-4000}
EXTRA=${EXTRA:-}
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
echo "[sbatch] $(hostname) ARM=$ARM STEPS=$STEPS EXTRA=$EXTRA OUT=$OUT"
$PY -u -m latent.train_trunk_iter --arm "$ARM" --steps "$STEPS" --max-d 15 $EXTRA --out "$OUT" &
PID=$!
trap 'echo "[sbatch] USR1 -> trainer"; kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID
