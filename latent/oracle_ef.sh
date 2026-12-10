#!/bin/bash
# docs/142 §11: oracle-confidence EF/VTC, inline on a GPU node (no sbatch). Per arm: latent.eval_oracle_ef test ->
# finalize -> nnU-Net seg (evaluation/src/engine/run_seg.sh, untouched) -> ef_score_gt per rhythm (as latent/iter_eval.sh).
#   bash latent/oracle_ef.sh "0:4 1:1 2:0.5"      # noise:alpha pairs; outputs temp/owned1/iter_eval3/oracle_n<noise>
set -uo pipefail
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
for na in ${1:-"0:4 1:1 2:0.5"}; do
  N=${na%%:*}; A=${na##*:}; OUT=temp/owned1/iter_eval3/oracle_n$N
  echo "[oracle_ef] noise $N alpha $A -> $OUT $(date)"
  $PY -u -m latent.eval_oracle_ef test --noise "$N" --alpha "$A" --out "$OUT" || exit 1
  [ -f "$OUT/psnr_summary.json" ] || $PY -u -m latent.eval_oracle_ef finalize --out "$OUT" || exit 1
  bash evaluation/src/engine/run_seg.sh "$OUT/ef_in" "$OUT/ef_seg" || exit 1
  for RH in af60 hrv60; do
    $PY -u -m latent.ef_score_gt score --inp "$OUT/ef_in" --seg "$OUT/ef_seg" --out "$OUT/ef_$RH" --figs "$OUT/ef_$RH" --cohort-suffix $RH
  done
done
echo "[oracle_ef] done $(date)"
