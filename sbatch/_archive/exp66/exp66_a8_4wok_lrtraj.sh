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

# ARM A8 (docs/66, promoted by the red-team review): EXACT 4WOK LR-VS-STEP TRAJECTORY.
# The scheduler is fraction-of-training based (lengths [0.05, 0.95]), so the hub's
# max_epochs=300 x 235 = 70.5k steps compresses the whole trajectory ~2.8x vs 4wok's
# 200k: warmup 3,525 steps vs 4wok's 10,000, and at step 42k the hub LR is ~1.9e-5 where
# 4wok's was ~4.7e-5. docs/66 cleared "warmup" citing the pooled run's 14,025-step warmup
# still failing — that clears LONGER warmup, not the hub's SHORTER one. This arm's ONE
# knob: max_epochs=851 -> 851 x 235 = 200,085 total steps == 4wok's schedule as a function
# of global step (warmup ~10,004, cosine over ~190k). Evaluate at the same 14.1k/28.2k/
# 42.3k archives as every arm; kill after the verdict — it never needs to finish.
# Unavoidable side effect (documented, cf. A7): effective seed = 42*851 = 35,742 != hub
# 12,600 (seed_value x max_epochs coupling, no integer factor lands on 12,600). A5 tests
# init-seed sensitivity separately.
TREE=/home/minsukc/vggt
CONFIG=default
VARIANT_TAG="a8_4wok_lrtraj"
MAX_EPOCHS=851
ARM_OVERRIDES=""
source /home/minsukc/vggt/sbatch/exp66_common.sh
