#!/bin/bash
# Final writer evaluation (tools/writer/eval_writer2.py) on the 40 af60/hrv60 bundles, one GPU.
# Submit from the vggt-writer worktree root, e.g.:
#   unset ${!SLURM_@}; RUN=temp/writer/snap_<run>_s6000 CTRL=temp/writer/snap_selcand_dup_ctrl_s6000 \
#       OUT=temp/writer/eval2_<tag> sbatch --account=jjparkcv_owned1 --partition=spgpu2 \
#       --job-name=writer_eval2_<tag> sbatch/writer_eval2.sh
#SBATCH --partition=spgpu2
#SBATCH --account=jjparkcv_owned1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/writer_eval2_%x_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/home/minsukc/micromamba/envs/svr/bin/python -u tools/writer/eval_writer2.py \
    --run "${RUN:?set RUN}" --control-run "${CTRL:?set CTRL}" --out "${OUT:?set OUT}" ${ARGS:-}
