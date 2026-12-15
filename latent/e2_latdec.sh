#!/bin/bash
# E2 seq 224 trunk, long schedule (docs/135 §11 item 8). ARM selects the head input:
#   ARM=A    -> latent/train_trunk_latdec.py, LATDEC_FINE=0: head decodes the TRUNK LATENT only
#   ARM=B    -> latent/train_trunk_latdec.py, LATDEC_FINE=1: + per-plane pixel fine path
#   ARM=C    -> latent/train_trunk_clean.py: trunk latent + per-plane pixel softmax + plain CNN (no head attention)
#   ARM=base -> latent/train_trunk_seq.py: current design (head reads per-frame tokens), the length control
# Recipe otherwise = sbatch/e2_latent_trunk_224seq.sh: K~U{2..12} consecutive, val every 2000 at N=12; STEPS (default 30000).
# Requeue-safe: SIGUSR1 600 s before the limit -> save last.pt -> requeue -> resume.
# Submit from the vggt-latent2 worktree root:
#   unset ${!SLURM_@}; ARM=A OUT=temp/owned1/e2/latdecA_s30000 sbatch --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/e2_latdec.sh
#SBATCH --job-name=e2_latdec
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=14-00:00:00
#SBATCH --gpu_cmode=shared
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${ARM:?set ARM=A|B|base}" "${OUT:?set OUT}"
STEPS=${STEPS:-30000}
case "$ARM" in
  A) export LATDEC_FINE=0; MOD=latent.train_trunk_latdec ;;
  B) export LATDEC_FINE=1; MOD=latent.train_trunk_latdec ;;
  C) MOD=latent.train_trunk_clean ;;
  base) MOD=latent.train_trunk_seq ;;
  *) echo "bad ARM=$ARM"; exit 1 ;;
esac
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[sbatch] $(hostname) ARM=$ARM MOD=$MOD STEPS=$STEPS OUT=$OUT"
$PY -u -m $MOD --arm rand --steps "$STEPS" --val-every 2000 --eval-n 12 --k-range 2,12 --ckpt-every 1000 --out "$OUT" &
PID=$!
trap 'echo "[sbatch] USR1 -> trainer"; kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID
