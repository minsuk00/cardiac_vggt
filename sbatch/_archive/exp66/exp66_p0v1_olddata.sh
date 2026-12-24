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
# ARM P0-V1: FAITHFUL 4WOK RECIPE ON THE **ORIGINAL PRE-FIX DATA** (docs/66 campaign).
#
# THE DATA-ISOLATION TEST. Identical to exp66_p0_faithful4wok.sh (same worktree @8f7b94c, same
# config/seed/schedule) with ONE change: data_root points at the v1 espirit image-domain cohort
# 4wok actually trained on, BEFORE the 2026-07 data fixes (slice-order flip docs/58 §10, odd-Z
# roll docs/56, and the preprocessing/repacking changes). The running P0 (job 56779009) uses
# today's post-fix `CMRxRecon2024/Cine_combined` and is flat at 35k (amp_ratio 0.119); this arm
# is the only way to tell whether the DATA is why.
#   bootstraps here but not in P0  -> the data fixes are the cause; nothing in the code diff is
#   flat here too                  -> data cleared; the regression is elsewhere entirely
# NOTE the 8mm replay (xn9gkxr0) bootstrapped on POST-fix data, which argues against data being
# fatal — but it did so on resampled/denser 12->8mm volumes, an easier task, so it does not
# settle the question for the real 12mm problem. This arm does.
#
# v1 layout is `<data_root>/<subject>/sax/` (no Cine_combined level) with today's CMRx24_*
# directory names, so the prefixed split resolves. Read-only: nothing writes to the v1 dir.
# ============================================================================================
CONFIG="mri_volume_diffusion"
WORKTREE=/home/minsukc/vggt-oldcode-p0
V1_ROOT=/home/minsukc/vggt/data/CMRxRecon2024_recon_v1_espirit_imagedomain

if [ -z "$SLURM_JOB_ID" ]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    JOB_NAME="vggt_exp66_p0v1_olddata"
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
EXP_NAME="${REV_TS}_mri_volume_diffusion_exp66_p0v1_olddata_dynamic_axial_Cine_combined"
# cardiac_phase_csv is normally derived from data_root; pin it to the real table so the offline
# EF/phase-transfer scorer has GT for these subjects.
OVERRIDES="exp_name=${EXP_NAME} max_epochs=200 checkpoint.save_freq=5 \
data_root=${V1_ROOT} \
split_file=training/splits/random_8_1_1_prefixed.txt"

echo "Running from $WORKTREE (8f7b94c) on V1 PRE-FIX DATA: $V1_ROOT"
echo "  overrides: $OVERRIDES"

export PYTHONPATH=training:.
torchrun --nproc_per_node=1 --master_port=29533 \
    training/launch.py --config $CONFIG $OVERRIDES
