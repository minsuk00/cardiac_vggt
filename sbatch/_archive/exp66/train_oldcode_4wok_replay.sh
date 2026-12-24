#!/bin/bash
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=14-00:00:00
#SBATCH --mail-user=minsukc@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL,REQUEUE,TIME_LIMIT
#SBATCH --gpu_cmode=shared

# ============================================================================================
# OLD-CODE 4WOK REPLICATION (2026-08-07) — positive control + code-rewrite cause test for the
# conditioning bootstrap failure (docs/64, temp/CAUSE_ANALYSIS.md).
#
# Re-runs 4wok's EXACT recipe: run 217720691 (wandb 4wokxzov, started 2026-06-24 01:35) was
# launched with only `--config mri_volume_diffusion exp_name=... max_epochs=200`, at code
# committed 12 min earlier = 13e37fb (wandb metadata says commit bc2553c, which no longer
# exists locally — likely an unpushed local commit; 13e37fb is the closest surviving state).
# Code runs from the read-only worktree /home/minsukc/vggt-oldcode-4wok (detached @ 13e37fb,
# scratch symlinked to the main repo) — NOTHING in /home/minsukc/vggt is touched or switched.
#
# Deviations from 4wok, unavoidable and documented:
#   * split: subjects were renamed on disk (Train_P140 -> CMRx24_Train_P140) and 7 were
#     archived, so we pass split_file=training/splits/random_8_1_1_prefixed.txt (a NEW file in
#     the worktree; old _find_subjects skips missing dirs with a warning) -> 232/240 train.
#   * data on disk changed since 4wok: slice-order flip 2026-07-31 (docs/58 s10) + odd-Z roll
#     fix 2026-07-27 (docs/56). Cannot revert; affects both this run and the two CMRx24 arms
#     equally, so the 2x2 comparison stays internally consistent.
#   * torch 2.13 env (old run used torch 2.3.1) — handoff-verified the old code runs on it.
# Readout: cond_ratio probe at ep20-30 + offline EF eval on saved ckpts (old code has no
# ef_eval). Bootstraps -> today's code rewrite is the remaining suspect if CMRx24 arms failed;
# collapses too -> environment/data-on-disk, since this IS the 4wok recipe.
# NO requeue logic: verdict needed by ~ep30-50, well within one 14-day allocation.
# ============================================================================================
CONFIG="mri_volume_diffusion"
NGPU=1
MASTER_PORT=29531
WORKTREE=/home/minsukc/vggt-oldcode-4wok

# --- Self-Submission Logic ---
if [ -z "$SLURM_JOB_ID" ]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    JOB_NAME="vggt_oldcode_4wok_replay"
    mkdir -p /home/minsukc/vggt/slurm_logs/
    echo "Submitting: $JOB_NAME"
    sbatch --job-name="$JOB_NAME" \
           --output="/home/minsukc/vggt/slurm_logs/${TIMESTAMP}_${JOB_NAME}_%j.log" \
           "$0"
    exit
fi

# --- Environment Setup ---
export MAMBA_EXE='/home/minsukc/.local/bin/micromamba'
export MAMBA_ROOT_PREFIX='/home/minsukc/micromamba'
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"
micromamba activate svr

cd "$WORKTREE"

export WANDB_MODE=online

REV_TS=$((2000000000 - $(date +%s)))
EXP_NAME="${REV_TS}_mri_volume_diffusion_oldcode4wok_dynamic_axial_Cine_combined"
OVERRIDES="exp_name=${EXP_NAME} max_epochs=200 split_file=training/splits/random_8_1_1_prefixed.txt"

echo "Running from $WORKTREE (13e37fb): torchrun ... --config $CONFIG $OVERRIDES"

export PYTHONPATH=training:.
torchrun \
    --nproc_per_node=$NGPU \
    --master_port=$MASTER_PORT \
    training/launch.py \
    --config $CONFIG $OVERRIDES
