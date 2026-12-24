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

# ARM A6 (docs/66): LEGACY WITH-REPLACEMENT SUBJECT SAMPLING. Tree /home/minsukc/vggt-arm-a6
# = main-tree copy restoring the removed `inside_random` (composed_dataset.py): the train
# sampler's index is discarded and a subject drawn uniformly WITH replacement — exactly the
# pre-2026-08-01 semantics 4wok trained with (~37% of subjects unseen per pass). Epoch length
# stays the hub's 235 steps (the epoch-CLOCK change is A7); val stays exact-pass.
TREE=/home/minsukc/vggt-arm-a6
CONFIG=default
VARIANT_TAG="a6_withreplacement"
ARM_OVERRIDES="+data.train.common_config.inside_random=true"
source /home/minsukc/vggt/sbatch/exp66_common.sh
