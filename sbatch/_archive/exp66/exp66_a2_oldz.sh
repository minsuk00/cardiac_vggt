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

# ARM A2 (docs/66): OLD INDEX-NORMALIZED Z. Code tree /home/minsukc/vggt-arm-a2 = copy of the
# main working tree with ONE line changed: preprocess.py Z_HALF_MM 90 -> 66. Under fixed12
# CMRx24 (dz=12, D=12) that makes z_norm = (k-5.5)/5.5 — exactly the pre-native-z convention
# 4wok trained with. All three coupled sites (z_indices, scanner_coords z, z_scale=Z_HALF/dz)
# derive from the constant, so the geometry stays consistent. Never restored in ANY failing
# run — the top live mechanistic hypothesis together with A3.
TREE=/home/minsukc/vggt-arm-a2
CONFIG=default
VARIANT_TAG="a2_oldz"
ARM_OVERRIDES=""
source /home/minsukc/vggt/sbatch/exp66_common.sh
