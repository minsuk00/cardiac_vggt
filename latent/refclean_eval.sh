#!/bin/bash
# docs/143 (goal 8) Stage 3: one cell of the {R_rerun, Rclean} x {normal, clean-ref} eval, inline on a GPU node.
# latent.eval_vote test (36 af60/hrv60 test bundles, NSHARD parallel shards; finished bundles skipped on resume)
# + val (75 val subjects of split v5; the docs/143 cells have 40 bundles and v2's 90 at N=12/60) -> finalize -> nnU-Net seg (evaluation/src/engine/run_seg.sh, untouched)
# -> ef_score_gt per rhythm (as latent/delta_ef.sh). Seg masks stay in <out>/ef_seg (GPFS).
#   bash latent/refclean_eval.sh <name> <ckpt> [--ref-clean]      # -> temp/owned1/iter_eval3/<name>
set -uo pipefail
NAME=$1; CKPT=$2; FLAG=${3:-}
PY=/home/minsukc/micromamba/envs/svr/bin/python
NSHARD=${NSHARD:-2}
OUT=temp/owned1/iter_eval3/$NAME
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
mkdir -p "$OUT"
echo "[refclean_eval] $NAME ckpt $CKPT flag '$FLAG' -> $OUT $(date)"
for CMD in test val; do
  for S in $(seq 0 $((NSHARD - 1))); do
    $PY -u -m latent.eval_vote $CMD --ckpt "$CKPT" --out "$OUT" $FLAG --shard "$S" --nshard "$NSHARD" \
      > "$OUT.$CMD.shard$S.log" 2>&1 &
  done
  wait
done
n=$(ls "$OUT"/test/*/*.json 2>/dev/null | wc -l); v=$(ls "$OUT"/val/*.json 2>/dev/null | wc -l)
[ "$n" -eq 36 ] || { echo "[refclean_eval] $NAME only $n/36 test bundles"; exit 1; }
[ "$v" -eq 75 ] || { echo "[refclean_eval] $NAME only $v/75 val subjects"; exit 1; }
[ -f "$OUT/psnr_summary.json" ] || $PY -u -m latent.eval_vote finalize --out "$OUT" || exit 1
bash evaluation/src/engine/run_seg.sh "$OUT/ef_in" "$OUT/ef_seg" || exit 1
for RH in af60 hrv60; do
  $PY -u -m latent.ef_score_gt score --inp "$OUT/ef_in" --seg "$OUT/ef_seg" --out "$OUT/ef_$RH" --figs "$OUT/ef_$RH" --cohort-suffix $RH
done
echo "[refclean_eval] $NAME done $(date)"
