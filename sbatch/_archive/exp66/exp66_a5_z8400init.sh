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

# ARM A5 (docs/66): HISTORICAL Z-EMBED INIT ONLY. Resume path points at
# vggt1b_base_a5_z8400.pt = vggt1b_base.pt + aggregator.z_embedder.{proj.weight,proj.bias}
# initialized exactly as 4wok's effective seed 8400 drew them (built by
# tools/e0_make_a5_base.py replaying the OLD tree's set_seeds(42,200,0)+instantiate path).
# The z-embedder is the ONLY randomly initialized module in a fresh run (everything else is
# base weights), so this isolates "4wok got a lucky positional basis". Every other RNG
# stream keeps the hub seed 12600. One success is NOT causal — needs a second fresh seed.
TREE=/home/minsukc/vggt
CONFIG=default
VARIANT_TAG="a5_z8400init"
ARM_OVERRIDES="checkpoint.resume_checkpoint_path=/home/minsukc/vggt/scratch/base_weights/vggt1b_base_a5_z8400.pt"
source /home/minsukc/vggt/sbatch/exp66_common.sh
