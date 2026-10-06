#!/bin/bash
# ============================================================================================
# docs/66 campaign — SHARED LAUNCH BODY, sourced by the thin sbatch/exp66_*.sh arm scripts.
#
# Every arm = the CMRx24 fixed12 hub (train_cmrx24only_fixed12_dpt_aug_nogather.sh recipe:
# aug moderate, gather=0, cmrx24only split, fixed12 dataset, lr 5e-5, fresh-from-base) plus
# EXACTLY ONE deviation, declared in the thin script via TREE / ARM_OVERRIDES. Compare arms
# by optimizer STEP, never epoch; score step-archived ckpts with tools/e0_score_volumes.py.
#
# Thin script must set: TREE, CONFIG, VARIANT_TAG, ARM_OVERRIDES (may be ""), and may
# override MAX_EPOCHS / SEED_VALUE / SAVE_FREQ / LTB before sourcing this file.
# ============================================================================================
TREE="${TREE:-/home/minsukc/vggt}"
CONFIG="${CONFIG:-default}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"     # 300 x 235 = 70.5k steps; effective seed = 42*300 = 12600
SEED_VALUE="${SEED_VALUE:-42}"
SAVE_FREQ="${SAVE_FREQ:-60}"        # archives at epochs 60/120/... = steps 14.1k/28.2k/42.3k/...
LTB="${LTB:-235}"

PEAK_LR="5e-5"
# LR IS THREE KNOBS (see train_cmrx24only_fixed12_dpt_aug_nogather.sh header).
RECIPE_OVERRIDES="max_epochs=${MAX_EPOCHS} seed_value=${SEED_VALUE} \
checkpoint.save_freq=${SAVE_FREQ} \
optim.optimizer.lr=${PEAK_LR} \
optim.options.lr.0.scheduler.schedulers.0.end_value=${PEAK_LR} \
optim.options.lr.0.scheduler.schedulers.1.start_value=${PEAK_LR}"

HUB_OVERRIDES="data.augmentation.enable=true data.augmentation.tier=moderate \
loss.volume.gather_weight=0.0 \
split_file=training/splits/cmrx24only.txt dataset_name=cmrx24only \
limit_train_batches=${LTB} limit_val_batches=58 \
data.train.dataset.dataset_configs.0._target_=fixed12_dataset.MRIDatasetFixed12 \
data.val.dataset.dataset_configs.0._target_=fixed12_dataset.MRIDatasetFixed12"

# --- Self-Submission ---
if [ -z "$SLURM_JOB_ID" ]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    JOB_NAME="vggt_exp66_${VARIANT_TAG}"
    mkdir -p /home/minsukc/vggt/slurm_logs/
    echo "Submitting: $JOB_NAME (tree=$TREE)"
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

cd "$TREE"
export WANDB_MODE=online

# --- Requeue-safe overrides (pattern from train_cmrx24only_fixed12_dpt_aug_nogather.sh) ---
REQUEUE_STATE="/home/minsukc/vggt/slurm_logs/.requeue_${SLURM_JOB_ID}.env"
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
    source "$REQUEUE_STATE"
    OVERRIDES="exp_name=${EXP_NAME} ${EXTRA_OVERRIDES}"
    WANDB_DIR=$(ls -dt "./scratch/logs/${EXP_NAME}/wandb/wandb/"{run,offline-run}-*/ 2>/dev/null | head -1)
    if [ ! -z "$WANDB_DIR" ]; then
        WANDB_RESUME_ID=$(basename "$WANDB_DIR" | sed -E 's|^(offline-)?run-[0-9_]+-||; s|/$||')
        OVERRIDES="$OVERRIDES +logging.wandb_writer.resume_id=${WANDB_RESUME_ID}"
    fi
    echo "Requeue restart #${SLURM_RESTART_COUNT}: exp_name=${EXP_NAME}"
else
    REV_TS=$((2000000000 - $(date +%s)))
    EXP_NAME="${REV_TS}_mri_volume_exp66_${VARIANT_TAG}_dynamic_axial_cmrx24only"
    EXTRA_OVERRIDES="${RECIPE_OVERRIDES} ${HUB_OVERRIDES} ${ARM_OVERRIDES}"
    OVERRIDES="exp_name=${EXP_NAME} ${EXTRA_OVERRIDES}"
    echo "Fresh-from-base arm ${VARIANT_TAG}: exp_name=${EXP_NAME}"
    echo "  tree:   ${TREE}"
    echo "  recipe: ${EXTRA_OVERRIDES}"
    { echo "EXP_NAME=${EXP_NAME}"; echo "EXTRA_OVERRIDES=\"${EXTRA_OVERRIDES}\""; } > "$REQUEUE_STATE"
fi

# --- SIGUSR1 requeue forwarding ---
_forward_usr1() {
    echo "[requeue] batch shell caught SIGUSR1 — forwarding to python worker (${TRAIN_PID})"
    kill -USR1 "$TRAIN_PID" 2>/dev/null
    wait "$TRAIN_PID"
}
trap _forward_usr1 USR1

export PYTHONPATH=temp:training:.
python training/launch.py \
    --config $CONFIG $OVERRIDES &
TRAIN_PID=$!
wait "$TRAIN_PID"
