#!/bin/bash
# Goal's original final test: af60 + hrv60, rand mode, arms = 224 rand trunk, E1 rand, CardioStitch.
# Outputs: temp/owned1/e2/af60rand_final (new dir).
set -uo pipefail
cd /home/minsukc/vggt-latent-fusion
PY=/home/minsukc/micromamba/envs/svr/bin/python
SP=latent/scripts
O=temp/owned1/e2/af60rand_final; LG=temp/owned1/logs
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -u $SP/eval_af60_rand224.py --trunk temp/owned1/e2/trunk224_rand_s10000/best.pt \
  --e1 temp/owned1/e1/u64_rand_s10000/last.pt --cs --out $O > $LG/e2_af60rand.log 2>&1 || { echo "eval failed"; exit 1; }
$PY -u $SP/eval_af60_rand224.py --finalize --out $O
bash evaluation/src/engine/run_seg.sh $O/ef_in $O/ef_seg > $LG/e2_af60rand_seg.log 2>&1 || { echo "seg failed"; exit 1; }
for rh in af60 hrv60; do
  $PY -u $SP/score_with_gt.py score --inp $O/ef_in --seg $O/ef_seg --out $O/score_$rh --figs $O/figs_$rh --cohort-suffix $rh > $LG/e2_af60rand_score_$rh.log 2>&1
  echo "== $rh"; tail -9 $LG/e2_af60rand_score_$rh.log
done
echo DONE
