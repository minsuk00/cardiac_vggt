#!/bin/bash
# nnU-Net Task114 segmentation of one tools/writer/ef_dump.py shard via the untouched
# evaluation/src/engine/run_seg.sh (3d_fullres, nnUNetTrainerV2_MMS). Submit from the worktree root:
#   unset ${!SLURM_@}; IN=scratch/writer/ef_final/in/shard1 SEG=scratch/writer/ef_final/seg/shard1 \
#       sbatch --account=jjparkcv_owned1 --partition=spgpu2 --job-name=writer_efseg1 sbatch/writer_ef_seg.sh
#SBATCH --partition=spgpu2
#SBATCH --account=jjparkcv_owned1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/writer_efseg_%x_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
bash evaluation/src/engine/run_seg.sh "${IN:?set IN}" "${SEG:?set SEG}"
