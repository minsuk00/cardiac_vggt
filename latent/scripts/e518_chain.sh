#!/bin/bash
# 518 trunk (trunk_opt_rand_s10000/best.pt), after the val N=4/16/60 PSNR run:
#  (a) val EF/VTC at N=8,60 (latent.ef_eval_opt) -> temp/owned1/e2/ef_trunk518_s10000
#  (b) af60/hrv60 rand-mode final test (latent.eval_af60_rand_opt, trunk arm only) -> temp/owned1/e2/af60rand_518
set -uo pipefail
cd /home/minsukc/vggt
echo "[chain] $(hostname) $(date)"
PY=/home/minsukc/micromamba/envs/svr/bin/python
CK=temp/owned1/e2/trunk_opt_rand_s10000/best.pt; LG=temp/owned1/logs
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f temp/owned1/e2/trunk518_s10000_evalN60/eval.json ]; do
  grep -q "Traceback\|OutOfMemory" $LG/e2_518_evalN60.log 2>/dev/null && { echo "[chain] N60 val failed; continuing"; break; }
  sleep 60
done
sleep 30
E=temp/owned1/e2/ef_trunk518_s10000
[ -e $E ] && { echo "$E exists"; exit 1; }
$PY -u -m latent.ef_eval_opt dump --model trunk --tag trunk518_ --ckpt $CK --ns 8,60 --out $E/in > $LG/e2_ef518.log 2>&1 || { echo "ef dump failed"; tail -5 $LG/e2_ef518.log; exit 1; }
SEG_CFG=3d_fullres bash evaluation/src/engine/run_seg.sh $E/in $E/seg > $LG/e2_ef518_seg.log 2>&1 || { echo "ef seg failed"; exit 1; }
$PY -u -m latent.ef_eval score --inp $E/in --seg $E/seg --out $E/score --figs $E/figs > $LG/e2_ef518_score.log 2>&1
echo "== val EF"; tail -6 $LG/e2_ef518_score.log
O=temp/owned1/e2/af60rand_518
[ -e $O ] && { echo "$O exists"; exit 1; }
$PY -u -m latent.eval_af60_rand_opt --trunk $CK --out $O > $LG/e2_af60rand518.log 2>&1 || { echo "af60 eval failed"; tail -5 $LG/e2_af60rand518.log; exit 1; }
$PY -u -m latent.eval_af60_rand_opt --finalize --out $O
bash evaluation/src/engine/run_seg.sh $O/ef_in $O/ef_seg > $LG/e2_af60rand518_seg.log 2>&1 || { echo "af60 seg failed"; exit 1; }
for rh in af60 hrv60; do
  $PY -u -m latent.ef_score_gt score --inp $O/ef_in --seg $O/ef_seg --out $O/score_$rh --figs $O/figs_$rh --cohort-suffix $rh > $LG/e2_af60rand518_score_$rh.log 2>&1
  echo "== $rh"; tail -6 $LG/e2_af60rand518_score_$rh.log
done
cat $O/psnr_summary.json
echo "[chain] DONE $(date)"
