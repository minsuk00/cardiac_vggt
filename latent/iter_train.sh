#!/bin/bash
# Iterative-corrector arms (latent/train_iter.py, docs/141). One job per arm, frozen base = arm R.
#   iter    corrector, 3 iterations, leave-one-out feedback     zero    same, feedback zeroed
#   oracle  1 iteration, feedback = GT volume (diagnostic)      ft60    R's head fine-tuned at N=60, no corrector
# Requeue-safe: SIGUSR1 1800 s before the limit -> save last.pt -> requeue -> resume.
# Submit from the worktree root (resources = latent/vote_train.sh: 48g, 5 cpus, 1 L40S):
#   unset ${!SLURM_@}; ARM=iter OUT=temp/owned1/iter/iter sbatch --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/iter_train.sh
#SBATCH --job-name=iter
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
: "${ARM:?set ARM=iter|zero|oracle|ft60}" "${OUT:?set OUT}"
STEPS=${STEPS:-4000}
EXTRA=${EXTRA:-}
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[sbatch] $(hostname) ARM=$ARM STEPS=$STEPS EXTRA=$EXTRA OUT=$OUT"
$PY -u -m latent.train_iter --arm "$ARM" --steps "$STEPS" $EXTRA --out "$OUT" &
PID=$!
trap 'echo "[sbatch] USR1 -> trainer"; kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID
