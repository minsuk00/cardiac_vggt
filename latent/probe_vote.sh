#!/bin/bash
# docs/143 item 1: eval-only probes (latent/probe_vote.py) of arm R on the strat-30 val, N = 12 and 60.
# Submit from the worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/probe_vote.sh
#SBATCH --job-name=probe_vote
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=0-08:00:00
#SBATCH --gpu_cmode=shared
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
echo "[sbatch] $(hostname)"
$PY -u -m latent.probe_vote --ckpt "${CKPT:-temp/owned1/vote/R_v2/best.pt}" --out "${OUT:-temp/owned1/round4/probe}"
echo DONE
