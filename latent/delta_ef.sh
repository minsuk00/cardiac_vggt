#!/bin/bash
# docs/142 §15 (goal 6): Delta-correction EF/VTC, inline on a GPU node (no sbatch). Per arm: latent.eval_delta_ef test
# (NSHARD parallel shards; finished bundles are skipped on resume) -> finalize -> nnU-Net seg
# (evaluation/src/engine/run_seg.sh, untouched) -> ef_score_gt per rhythm (as oracle_ef.sh). Arms run in parallel.
#   NSHARD=2 bash latent/delta_ef.sh "zero_n1:oracle:1:1:0.2:0 oracleD_n1:oracle:1:1:0.2:30"   # name:arm:noise:alpha:lr:passes
set -uo pipefail
PY=/home/minsukc/micromamba/envs/svr/bin/python
NSHARD=${NSHARD:-2}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
run_arm() {
  IFS=: read -r NAME ARM N A LR P <<< "$1"
  OUT=temp/owned1/iter2/delta_ef/$NAME
  echo "[delta_ef] $NAME arm $ARM noise $N alpha $A lr $LR passes $P -> $OUT $(date)"
  for S in $(seq 0 $((NSHARD - 1))); do
    $PY -u -m latent.eval_delta_ef test --arm "$ARM" --noise "$N" --alpha "$A" --lr "$LR" --passes "$P" \
      --shard "$S" --nshard "$NSHARD" --out "$OUT" > "$OUT.shard$S.log" 2>&1 &
  done
  wait
  n=$(ls "$OUT"/test/*/*.json 2>/dev/null | wc -l)
  [ "$n" -eq 40 ] || { echo "[delta_ef] $NAME only $n/40 bundles"; return 1; }
  [ -f "$OUT/psnr_summary.json" ] || $PY -u -m latent.eval_delta_ef finalize --out "$OUT" || return 1
  bash evaluation/src/engine/run_seg.sh "$OUT/ef_in" "$OUT/ef_seg" || return 1
  for RH in af60 hrv60; do
    $PY -u -m latent.ef_score_gt score --inp "$OUT/ef_in" --seg "$OUT/ef_seg" --out "$OUT/ef_$RH" --figs "$OUT/ef_$RH" --cohort-suffix $RH
  done
  echo "[delta_ef] $NAME done $(date)"
}
mkdir -p temp/owned1/iter2/delta_ef
for spec in $1; do
  run_arm "$spec" &
done
wait
echo "[delta_ef] all done $(date)"
