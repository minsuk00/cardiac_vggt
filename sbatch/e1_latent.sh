#!/bin/bash
# E1 (shared-latent decoder on oracle frames): train one arm, then score its best.pt on the
# af60/hrv60 test bundles. Everything is written under temp/ (a GPFS symlink). Submit from the
# vggt-latent worktree root, e.g.:
#   unset ${!SLURM_@}; ARM=paint sbatch --account=jjparkcv_owned1 --partition=spgpu2 \
#       --job-name=e1_paint sbatch/e1_latent.sh
#SBATCH --partition=spgpu2
#SBATCH --account=jjparkcv_owned1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=14:00:00
#SBATCH --output=temp/logs/slurm_%x_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
RUN=temp/e1/${ARM:?set ARM}_s${STEPS:=6000}
PY=/home/minsukc/micromamba/envs/svr/bin/python
$PY -u -m latent.train --arm "$ARM" --steps "$STEPS" --out "$RUN" ${ARGS:-}
$PY -u -m latent.eval_af60 --run "$RUN" --ckpt best.pt --out "$RUN/eval_af60"
