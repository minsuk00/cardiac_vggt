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
#SBATCH --requeue
#SBATCH --open-mode=append

# ARM A7 (docs/66): LEGACY 1000-STEP EPOCH/RNG CLOCK, exact-pass stream preserved. Tree
# /home/minsukc/vggt-arm-a7 = main-tree copy where the sampler yields 1000-index windows of
# a continuous concatenation of per-pass permutations (every subject still exactly once per
# pass) — only the epoch BOUNDARY (reseed cadence, val/ckpt clock, scheduler granularity)
# moves to the old 1000-step clock. Knobs rescaled to keep LR-vs-step and the effective seed
# matched to the hub: max_epochs 70x1000 = 70k steps ~ hub 70.5k; seed_value 180x70 = 12600
# = hub effective seed; save_freq 15 -> archives at 15k/30k/45k steps; val every epoch =
# every 1000 steps (vs hub 235 — EF cadence is 4x coarser here, use the ckpt archives).
TREE=/home/minsukc/vggt-arm-a7
CONFIG=default
VARIANT_TAG="a7_epochclock"
MAX_EPOCHS=70
SEED_VALUE=180
SAVE_FREQ=15
ARM_OVERRIDES="+data.train.common_config.legacy_epoch_steps=1000 limit_train_batches=1000"
source /home/minsukc/vggt/sbatch/exp66_common.sh
