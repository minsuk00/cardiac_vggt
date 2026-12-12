#!/bin/bash
# docs/146 counterfactual (latent/eval_phase_static.py) for one arm-P checkpoint, N = 60: per task, the static-input
# phi sweep (q60s) and the input swap (x60), then nnU-Net LV seg (evaluation/src/engine/run_seg.sh, untouched) into
# <task>/cf60_seg. Same 30-task array as latent/vote_eval_full.sh. Resumable.
#   unset ${!SLURM_@}; CKPT=temp/owned1/vote/Ptime3_s30000/best.pt OUT=temp/owned1/vote_full/Ptime3 \
#     sbatch -J pstatic_Ptime3 --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/phase_static.sh
#SBATCH --job-name=pstatic
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=1-00:00:00
#SBATCH --array=0-29%5
#SBATCH --gpu_cmode=shared
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${CKPT:?set CKPT}" "${OUT:?set OUT}"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
I=$SLURM_ARRAY_TASK_ID
echo "[sbatch] $(hostname) CKPT=$CKPT OUT=$OUT task=$I"
$PY -u -m latent.eval_phase_static --ckpt "$CKPT" --out "$OUT" --task $I
TD="$OUT/tasks/$($PY -c "from latent.eval_vote_full import task_of; c, k = task_of($I, 3); print(f'{c}_p{k}')")"
bash evaluation/src/engine/run_seg.sh "$TD/cf60_in" "$TD/cf60_seg"
echo "[sbatch] done"
