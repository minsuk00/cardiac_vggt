#!/bin/bash
# af60/hrv60 test of the seq 224 trunk at N = 1, 6, 12 (consecutive windows; N=8/60 already in af60seq_final).
# Outputs: temp/owned1/e2/af60seq_N{1,6,12} (new dirs).
set -uo pipefail
cd /home/minsukc/vggt-latent-fusion
PY=/home/minsukc/micromamba/envs/svr/bin/python
SP=latent/scripts
LG=temp/owned1/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
for N in 1; do
  O=temp/owned1/e2/af60seq_N$N
  $PY -u -m latent.eval_af60_seq --trunk /tmp/minsukc_e2/seq_final.pt --n $N --skip-all --out $O > $LG/e2_af60seq_N$N.log 2>&1 || { echo "eval N=$N failed"; continue; }
  $PY -u -m latent.eval_af60_seq --finalize --out $O
  bash evaluation/src/engine/run_seg.sh $O/ef_in $O/ef_seg > $LG/e2_af60seq_N${N}_seg.log 2>&1 || { echo "seg N=$N failed"; continue; }
  for rh in af60 hrv60; do
    $PY -u $SP/score_with_gt.py score --inp $O/ef_in --seg $O/ef_seg --out $O/score_$rh --figs $O/figs_$rh --cohort-suffix $rh > $LG/e2_af60seq_N${N}_score_$rh.log 2>&1
    echo "== N=$N $rh"; tail -4 $LG/e2_af60seq_N${N}_score_$rh.log
  done
done
echo DONE
