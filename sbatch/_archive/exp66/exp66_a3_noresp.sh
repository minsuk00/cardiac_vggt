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

# ARM A3 (docs/66): RESPIRATORY SIMULATION OFF (affine/photometric aug unchanged). Tests the
# respiratory-competition hypothesis — no production run has EVER trained without breathing
# sim. Respiratory metrics (resp_slope etc.) will be degenerate here BY DESIGN; they are not
# failure criteria. If EF bootstraps -> run/read A4 to decide whether it is breathing per se
# or the current subject-coherent simulator.
TREE=/home/minsukc/vggt
CONFIG=default
VARIANT_TAG="a3_noresp"
ARM_OVERRIDES="data.augmentation.respiratory.enable=false"
source /home/minsukc/vggt/sbatch/exp66_common.sh
