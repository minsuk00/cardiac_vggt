#!/bin/bash
#SBATCH --job-name=relu_lr_sweep
#SBATCH --account=jjparkcv0
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=/home/minsukc/vggt/slurm_logs/relu_lr_%A_%a.log

# Does peak LR decide whether the DPT head's ReLU dies (docs/64)?
# One arm per LR, CONSTANT lr (no warmup/cosine) so LR is the only variable.
# Read-out: the step at which output_conv2[1] becomes fully dead, vs LR.

set -euo pipefail
sleep $((SLURM_ARRAY_TASK_ID * 15))          # stagger micromamba activations

LRS=(5e-5 1e-4 2e-4 3e-4)
LR=${LRS[$SLURM_ARRAY_TASK_ID]}

cd /home/minsukc/vggt
eval "$(micromamba shell hook --shell bash)"
micromamba activate svr

PYTHONPATH=training:. python tools/exp_relu_death_vs_lr.py \
    --lr "${LR}" --steps 6000 --every 25 \
    --out "scratch/relu_lr_exp/lr_${LR}.jsonl"
