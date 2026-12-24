#!/bin/bash
#SBATCH --account=jjparkcv0
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=4-00:00:00
#SBATCH --mail-user=minsukc@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL,REQUEUE,TIME_LIMIT
#SBATCH --gpu_cmode=shared

# ============================================================================================
# ARM P0 (docs/66): FAITHFUL 4WOK POSITIVE CONTROL — direct-12, NO resample (the premise test).
#
# Supersedes train_oldcode_4wok_replay.sh (job 56724084), which ran the worktree at 13e37fb:
# that commit predates the 8->12mm relabel, so on today's correctly-labeled 12mm affines its
# Spacingd RESAMPLED 12->8mm — a denser/redundant z stack, not the historical problem.
# PROVENANCE FIX: the actual run (wandb 4wokxzov, launched 2026-06-24 01:35:28, HEAD
# bc2553c = lost) was committed 71s AFTER launch as 8f7b94c "relabel canonical Z spacing
# 8->12mm" (parent 13e37fb) — TARGET_SPACING (1.4,1.4,12.0) against 12mm affines = z-identity,
# byte-identical cached tensors. So the worktree /home/minsukc/vggt-oldcode-p0 (detached @
# 8f7b94c, ZERO edits, scratch symlinked) IS the faithful direct-12 recipe on real 12mm data.
#
# Everything else is the 4wok launch verbatim: mri_volume_diffusion, max_epochs=200 (effective
# seed 42*200=8400), 1000-step with-replacement epochs, eager blocks, non-fused AdamW, legacy
# per-slot respiratory, old index z. Deviations (unavoidable, shared with all arms): renamed/
# archived subjects -> prefixed split (234/240 resolve); post-4wok on-disk slice-flip + odd-Z
# roll; torch 2.13 env.
#   succeeds (LV contraction ~15-30k steps) -> recipe regression is REAL; A-arms localize it
#   fails -> premise broken: suspect data-on-disk changes (test base-first arrays in memory)
#           or env drift — do NOT tune current knobs off the 8mm replay.
# checkpoint.save_freq=5 -> archives every 5k steps for tools/e0_score_volumes.py (old code
# has no in-training EF eval; offline scoring is this arm's ONLY readout).
# ============================================================================================
CONFIG="mri_volume_diffusion"
WORKTREE=/home/minsukc/vggt-oldcode-p0

# --- Self-Submission ---
if [ -z "$SLURM_JOB_ID" ]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    JOB_NAME="vggt_exp66_p0_faithful4wok"
    mkdir -p /home/minsukc/vggt/slurm_logs/
    echo "Submitting: $JOB_NAME"
    sbatch --job-name="$JOB_NAME" \
           --output="/home/minsukc/vggt/slurm_logs/${TIMESTAMP}_${JOB_NAME}_%j.log" \
           "$0"
    exit
fi

# --- Environment ---
export MAMBA_EXE='/home/minsukc/.local/bin/micromamba'
export MAMBA_ROOT_PREFIX='/home/minsukc/micromamba'
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"
micromamba activate svr

cd "$WORKTREE"
export WANDB_MODE=online

REV_TS=$((2000000000 - $(date +%s)))
EXP_NAME="${REV_TS}_mri_volume_diffusion_exp66_p0_faithful4wok_dynamic_axial_Cine_combined"
OVERRIDES="exp_name=${EXP_NAME} max_epochs=200 checkpoint.save_freq=5 \
split_file=training/splits/random_8_1_1_prefixed.txt"

echo "Running from $WORKTREE (8f7b94c): torchrun ... --config $CONFIG $OVERRIDES"

export PYTHONPATH=training:.
torchrun \
    --nproc_per_node=1 \
    --master_port=29532 \
    training/launch.py \
    --config $CONFIG $OVERRIDES
