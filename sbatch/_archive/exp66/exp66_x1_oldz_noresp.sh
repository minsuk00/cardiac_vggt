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

# ARM X1 (docs/66): A2 + A3 INTERACTION — old index-z (vggt-arm-a2 tree, Z_HALF_MM=66) AND
# respiratory off, together. Covers the "no single factor flips it" outcome: if the top two
# mechanistic hypotheses only work jointly, every one-factor arm fails and this is the only
# wave-1 arm that can catch it. Interpret against A2 and A3 individually.
TREE=/home/minsukc/vggt-arm-a2
CONFIG=default
VARIANT_TAG="x1_oldz_noresp"
ARM_OVERRIDES="data.augmentation.respiratory.enable=false"
source /home/minsukc/vggt/sbatch/exp66_common.sh
