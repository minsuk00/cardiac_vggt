#!/bin/bash
# docs/142 §15f: test EF/VTC of trained in-trunk correctors (dres / dcres), inline on a GPU node (no sbatch).
# Per run: latent.eval_iter test (NSHARD parallel shards, resumable) -> finalize -> nnU-Net seg
# (evaluation/src/engine/run_seg.sh, untouched; masks kept in $OUT/ef_seg) -> ef_score_gt per rhythm. Runs in parallel.
#   NSHARD=2 PASSES=5 bash latent/trunk_test_ef.sh "t_dres_self t_dres_zero"    # names under temp/owned1/iter2/
set -uo pipefail
PY=/home/minsukc/micromamba/envs/svr/bin/python
NSHARD=${NSHARD:-2}
PASSES=${PASSES:-5}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
run_one() {
  RUN=temp/owned1/iter2/$1
  OUT=temp/owned1/iter2/test_ef/$1
  mkdir -p "$OUT"
  echo "[trunk_test_ef] $RUN passes $PASSES -> $OUT $(date)"
  for S in $(seq 0 $((NSHARD - 1))); do
    $PY -u -m latent.eval_iter test --run "$RUN" --passes "$PASSES" --shard "$S" --nshard "$NSHARD" --out "$OUT" \
      > "$OUT.shard$S.log" 2>&1 &
  done
  wait
  n=$(ls "$OUT"/test/*/*.json 2>/dev/null | wc -l)
  [ "$n" -eq 36 ] || { echo "[trunk_test_ef] $1 only $n/36 bundles"; return 1; }
  [ -f "$OUT/psnr_summary.json" ] || $PY -u -m latent.eval_iter finalize --out "$OUT" || return 1
  bash evaluation/src/engine/run_seg.sh "$OUT/ef_in" "$OUT/ef_seg" || return 1
  for RH in af60 hrv60; do
    $PY -u -m latent.ef_score_gt score --inp "$OUT/ef_in" --seg "$OUT/ef_seg" --out "$OUT/ef_$RH" --figs "$OUT/ef_$RH" --cohort-suffix $RH
  done
  echo "[trunk_test_ef] $1 done $(date)"
}
for r in $1; do
  run_one "$r" &
done
wait
echo "[trunk_test_ef] all done $(date)"
