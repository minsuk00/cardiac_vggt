#!/bin/bash
# docs/147 §16: re-segment the stored docs/138 §8 vote_full EF dumps with CineMA-acdc (no model re-run).
# Array task i = (model MODELS[i // 30], task dir i % 30). Per task: unpack ef_in from <task>/ef_nifti.tar to /tmp,
# drop the split-v3 QC-excluded subjects, run_seg.sh (SEG_CFG=cinema_acdc), score into <task>/ef_cinema_acdc/, and
# keep the masks as <task>/ef_seg_cinema_acdc.tar. The Task114 <task>/ef/ and ef_nifti.tar are not touched.
# Then per model: python -m latent.eval_vote_full merge --out <root>/<model> --ef ef_cinema_acdc
#   unset ${!SLURM_@}; sbatch --array=0-89%20 latent/scripts/vote_full_reseg.sh      (from the repo root)
#SBATCH --job-name=vote_reseg
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:1
#SBATCH --gpu_cmode=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=04:00:00
#SBATCH --array=0-89%20
#SBATCH --open-mode=append
#SBATCH --output=slurm_logs/vote_reseg_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTHONPATH=. SEG_CFG=cinema_acdc
ROOT=${ROOT:-temp/owned1/vote_full}
MODELS=(R L C2)
I=$SLURM_ARRAY_TASK_ID
TDS=("$ROOT/${MODELS[$((I / 30))]}"/tasks/*_p*)
[ "${#TDS[@]}" -eq 30 ] || { echo "expected 30 task dirs, got ${#TDS[@]}"; exit 1; }
TD=${TDS[$((I % 30))]}
OUT="$TD/ef_cinema_acdc"
echo "[reseg] $(hostname) task=$I $TD"
[ -f "$OUT/rows.json" ] && [ -f "$TD/ef_seg_cinema_acdc.tar" ] && { echo "[reseg] already done"; exit 0; }
W=/tmp/vote_reseg_${USER}_${SLURM_JOB_ID}
mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
sleep $(( (I % 20) * 5 ))
tar xf "$TD/ef_nifti.tar" -C "$W" ef_in
$PY latent/scripts/ef_in_v3.py "$W/ef_in"
bash evaluation/src/engine/run_seg.sh "$W/ef_in" "$W/ef_seg"
n_in=$(ls "$W/ef_in" | grep -c _0000.nii.gz); n_seg=$(ls "$W/ef_seg" | grep -c .nii.gz)
[ "$n_in" -eq "$n_seg" ] || { echo "seg count $n_seg != inputs $n_in"; exit 1; }
tar cf "$TD/ef_seg_cinema_acdc.tar.tmp" -C "$W" ef_seg
mv "$TD/ef_seg_cinema_acdc.tar.tmp" "$TD/ef_seg_cinema_acdc.tar"
mkdir -p "$OUT"
$PY -u -m latent.ef_score_gt score --inp "$W/ef_in" --seg "$W/ef_seg" --out "$OUT" --figs "$OUT"
echo "[reseg] done $n_seg segs"
