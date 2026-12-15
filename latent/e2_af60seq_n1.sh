#!/bin/bash
# af60/hrv60 test of the seq 224 trunk at N=1 (1 frame per plane; reference plane = the target frame):
# latent/eval_af60_seq.py --n 1 --skip-all, then nnU-Net seg + EF/VTC per rhythm. Output dir must be new.
# Submit from the vggt-latent2 worktree root:
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/e2_af60seq_n1.sh
#SBATCH --job-name=e2_af60seq_n1
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=0-06:00:00
#SBATCH --gpu_cmode=shared
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/home/minsukc/micromamba/envs/svr/bin/python
CK=temp/owned1/e2/trunk224seq_s10000/best.pt          # byte-identical to the ckpt behind af60seq_final
O=temp/owned1/e2/af60seq_N1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
echo "[sbatch] $(hostname) $CK -> $O"
[ -e "$O" ] && { echo "$O exists; refusing to overwrite"; exit 1; }
$PY -u -m latent.eval_af60_seq --trunk $CK --n 1 --skip-all --out $O || { echo "eval failed"; exit 1; }
$PY -u -m latent.eval_af60_seq --finalize --out $O
bash evaluation/src/engine/run_seg.sh $O/ef_in $O/ef_seg || { echo "seg failed"; exit 1; }
for rh in af60 hrv60; do
  $PY -u -m latent.ef_score_gt score --inp $O/ef_in --seg $O/ef_seg --out $O/score_$rh --figs $O/figs_$rh --cohort-suffix $rh
done
echo DONE
