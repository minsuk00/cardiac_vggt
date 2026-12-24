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

# ARM A4 (docs/66): EXACT LEGACY PER-SLOT RESPIRATORY (the simulator 4wok trained with).
# Tree /home/minsukc/vggt-arm-a4 = main-tree copy with ONE edit: respiratory.py tilt θ,φ
# drawn per SLOT (B,S) instead of per subject (B,1)-expand. The overrides restore the rest of
# the June-24 config: per-slot amplitude (group_by_burst=false + per_slot=true), tilt
# U(0,30°) via the legacy direction_jitter fallback (tilt_max_deg=null), amplitude 16±8mm
# (current: 18.8±7.35). Distinguishes "the coherent/rank-1 simulator is the regression" from
# "breathing per se" (A3).
TREE=/home/minsukc/vggt-arm-a4
CONFIG=default
VARIANT_TAG="a4_legacyresp"
ARM_OVERRIDES="data.augmentation.respiratory.group_by_burst=false \
+data.augmentation.respiratory.per_slot=true \
data.augmentation.respiratory.tilt_max_deg=null \
data.augmentation.respiratory.amplitude_mm=16.0 \
data.augmentation.respiratory.amplitude_jitter=8.0"
source /home/minsukc/vggt/sbatch/exp66_common.sh
