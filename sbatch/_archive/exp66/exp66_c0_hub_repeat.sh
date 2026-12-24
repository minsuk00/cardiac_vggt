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

# ARM C0 (docs/66): hub repeat — NO deviation. Reproducibility/variance floor for the
# campaign: if this recovers EF while 56723520 (the original fixed12 run) did not, single
# treatment arms cannot be interpreted without more baseline seeds. Adds step-matched ckpt
# archives (save_freq=60 -> 14.1k/28.2k/42.3k steps) that the original hub run lacked.
TREE=/home/minsukc/vggt
CONFIG=default
VARIANT_TAG="c0_hub_repeat"
ARM_OVERRIDES=""
source /home/minsukc/vggt/sbatch/exp66_common.sh
