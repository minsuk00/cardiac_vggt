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

# ARM A1 (docs/66): torch.compile OFF (eager attention blocks, like old 4wok). The doc-66
# probe measured first-update cosine 0.4775 compiled-vs-eager (floor 0.9997) via splat
# boundary amplification — plausibly unbiased noise, but a one-flag test. Fused AdamW stays
# on (cleared: 1.25e-5 update diff on identical gradients). ~22% slower per step.
TREE=/home/minsukc/vggt
CONFIG=default
VARIANT_TAG="a1_nocompile"
ARM_OVERRIDES="cuda.compile_attention_blocks=false"
source /home/minsukc/vggt/sbatch/exp66_common.sh
