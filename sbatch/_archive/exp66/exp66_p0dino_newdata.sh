#!/bin/bash
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=4-00:00:00
#SBATCH --mail-user=minsukc@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT
#SBATCH --gpu_cmode=shared

# ============================================================================================
# ARM P0-DINO: FAITHFUL 4WOK RECIPE + DINOv2 PATCH-EMBED ALSO TRAINED (docs/66 campaign).
#
# Identical to the RUNNING exp66_p0_faithful4wok.sh (job 56779009): same worktree @8f7b94c,
# same TODAY'S post-fix data (`scratch/data/CMRxRecon2024/Cine_combined`), same config, seed
# 8400, 1000-step epochs, 200-epoch schedule, same prefixed split. ONE change:
#     optim.frozen_module_names: ["*patch_embed*"]  ->  []   (nothing frozen)
# so the DINOv2 patch embedding trains too, on top of the aggregator finetune.
#
# WHY: every run in this campaign — 4wok included — freezes `*patch_embed*`, so the frozen
# DINOv2 stem is a shared, never-tested constant. If the sparse-12mm cardiac signal needs the
# stem to adapt (MRI is far off DINOv2's natural-image distribution), no aggft-only arm could
# ever bootstrap it, which would explain why C0/A2/P0 all sit at amp_ratio ~0.12-0.15.
#   bootstraps -> the frozen stem is the blocker; the fix is outside doc 66's diff table
#   flat       -> the stem is cleared as the cause
# COST: ~304M more trainable params (~941M total). Expect higher VRAM and a slower step; L40S
# 46GB has headroom over the ~27GB the frozen-stem run uses.
# ============================================================================================
CONFIG="mri_volume_diffusion"
WORKTREE=/home/minsukc/vggt-oldcode-p0

if [ -z "$SLURM_JOB_ID" ]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    JOB_NAME="vggt_exp66_p0dino_newdata"
    mkdir -p /home/minsukc/vggt/slurm_logs/
    echo "Submitting: $JOB_NAME"
    sbatch --job-name="$JOB_NAME" \
           --output="/home/minsukc/vggt/slurm_logs/${TIMESTAMP}_${JOB_NAME}_%j.log" "$0"
    exit
fi

export MAMBA_EXE='/home/minsukc/.local/bin/micromamba'
export MAMBA_ROOT_PREFIX='/home/minsukc/micromamba'
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"
micromamba activate svr
cd "$WORKTREE"
export WANDB_MODE=online

REV_TS=$((2000000000 - $(date +%s)))
EXP_NAME="${REV_TS}_mri_volume_diffusion_exp66_p0dino_dynamic_axial_Cine_combined"
# `optim.frozen_module_names=[]` — Hydra list-clear syntax; verified to resolve to an empty list.
OVERRIDES="exp_name=${EXP_NAME} max_epochs=200 checkpoint.save_freq=5 \
optim.frozen_module_names=[] \
split_file=training/splits/random_8_1_1_prefixed.txt"

echo "Running from $WORKTREE (8f7b94c), TODAY'S data, DINOv2 patch_embed UNFROZEN"
echo "  overrides: $OVERRIDES"

export PYTHONPATH=training:.
torchrun --nproc_per_node=1 --master_port=29534 \
    training/launch.py --config $CONFIG $OVERRIDES
