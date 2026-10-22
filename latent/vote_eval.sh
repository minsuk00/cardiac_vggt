#!/bin/bash
# Goal Step 3: final eval of ONE model (latent/eval_vote.py): af60 + hrv60 test (every frame a target, N=12 and 60),
# all-90 val at N=12 and 60, finalize, nnU-Net seg (evaluation/src/engine/run_seg.sh, untouched), EF/VTC/Dice score
# per rhythm. Seg masks stay in $OUT/ef_seg (GPFS). Resumable: per-bundle / per-subject jsons are skipped.
# Submit from the worktree root:
#   unset ${!SLURM_@}; CKPT=temp/owned1/vote/V0_s30000/best.pt OUT=temp/owned1/vote_eval/V0 \
#     sbatch --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/vote_eval.sh
#SBATCH --job-name=vote_eval
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=3-00:00:00
#SBATCH --gpu_cmode=shared
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${CKPT:?set CKPT}" "${OUT:?set OUT}"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
echo "[sbatch] $(hostname) CKPT=$CKPT OUT=$OUT"
$PY -u -m latent.eval_vote test --ckpt "$CKPT" --out "$OUT"
$PY -u -m latent.eval_vote val --ckpt "$CKPT" --out "$OUT"
[ -f "$OUT/psnr_summary.json" ] || $PY -u -m latent.eval_vote finalize --out "$OUT"
bash evaluation/src/engine/run_seg.sh "$OUT/ef_in" "$OUT/ef_seg"
for RH in af60 hrv60; do
  $PY -u -m latent.ef_score_gt score --inp "$OUT/ef_in" --seg "$OUT/ef_seg" --out "$OUT/ef_$RH" --figs "$OUT/ef_$RH" --cohort-suffix $RH
done
echo "[sbatch] done"
