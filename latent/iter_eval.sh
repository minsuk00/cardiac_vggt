#!/bin/bash
# Goal Step 5: final eval of ONE iterative-corrector arm (latent/eval_iter.py, N=60 only): af60 + hrv60 test (every
# frame a target), all-90 val, finalize, nnU-Net seg (evaluation/src/engine/run_seg.sh, untouched), EF/VTC/Dice per
# rhythm. Seg masks stay in $OUT/ef_seg (GPFS). Resumable: per-bundle / per-subject jsons are skipped.
# RUN='' evaluates R itself. Submit from the worktree root:
#   unset ${!SLURM_@}; RUN=temp/owned1/iter/full_iter PASSES=5 OUT=temp/owned1/iter_eval/iter_p5 \
#     sbatch --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/iter_eval.sh
#SBATCH --job-name=iter_eval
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
: "${RUN?set RUN ('' = R)}" "${OUT:?set OUT}"
PASSES=${PASSES:-5}
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
echo "[sbatch] $(hostname) RUN=$RUN PASSES=$PASSES OUT=$OUT"
$PY -u -m latent.eval_iter test --run "$RUN" --passes "$PASSES" --out "$OUT"
$PY -u -m latent.eval_iter val --run "$RUN" --passes "$PASSES" --out "$OUT"
[ -f "$OUT/psnr_summary.json" ] || $PY -u -m latent.eval_iter finalize --out "$OUT"
bash evaluation/src/engine/run_seg.sh "$OUT/ef_in" "$OUT/ef_seg"
for RH in af60 hrv60; do
  $PY -u -m latent.ef_score_gt score --inp "$OUT/ef_in" --seg "$OUT/ef_seg" --out "$OUT/ef_$RH" --figs "$OUT/ef_$RH" --cohort-suffix $RH
done
echo "[sbatch] done"
