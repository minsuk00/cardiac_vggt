#!/bin/bash
# Goal Step 5 test confirmation: one iterative-corrector arm on all 360 af60/hrv60 test bundles
# (latent/eval_iter_full.py = latent/vote_eval_full.sh's protocol, N=60 only). Array task i = (cohort i // 3, part i % 3).
# Seg masks stay in <task>/ef_seg_cinema_acdc (GPFS). Resumable. Merge after all tasks:
#   python -m latent.eval_iter_full merge --out $OUT
# Submit from the worktree root:
#   unset ${!SLURM_@}; RUN=temp/owned1/iter/full_iter PASSES=5 OUT=temp/owned1/iter_full/iter_p5 \
#     sbatch -J ifull_iter --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/iter_eval_full.sh
#SBATCH --job-name=iter_full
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
: "${RUN?set RUN ('' = R)}" "${OUT:?set OUT}"
PASSES=${PASSES:-5}
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
I=$SLURM_ARRAY_TASK_ID
echo "[sbatch] $(hostname) RUN=$RUN PASSES=$PASSES OUT=$OUT task=$I"
$PY -u -m latent.eval_iter_full test --run "$RUN" --passes "$PASSES" --out "$OUT" --task $I
$PY -u -m latent.eval_iter_full manifest --out "$OUT" --task $I
TD="$OUT/tasks/$($PY -c "from latent.eval_vote_full import task_of; c, k = task_of($I, 3); print(f'{c}_p{k}')")"
export SEG_CFG=cinema_acdc SFX=_cinema_acdc CINEMA_ROI_ROOTS=temp/owned1/eval60_full          # as latent/vote_eval_full.sh
bash evaluation/src/engine/run_seg.sh "$TD/ef_in" "$TD/ef_seg$SFX"
$PY -u -m latent.ef_score_gt score --inp "$TD/ef_in" --seg "$TD/ef_seg$SFX" --out "$TD/ef$SFX" --figs "$TD/ef$SFX"
echo "[sbatch] done"
