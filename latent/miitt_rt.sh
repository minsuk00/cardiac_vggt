#!/bin/bash
# docs/142: MIITT real-time transfer test, recon step. Task i = (arm i // 3, subject i % 3); 9 tasks, ~0.6 h (R)
# to ~1.7 h (R518) each. After all tasks: eval_miitt_rt refs / manifest, run_seg.sh, score (header of eval_miitt_rt.py).
#   unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/miitt_rt.sh
#SBATCH --job-name=miitt_rt
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48g
#SBATCH --time=0-08:00:00
#SBATCH --array=0-8
#SBATCH --gpu_cmode=shared
#SBATCH --output=temp/owned1/logs/slurm_%x_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
ARMS=(R R336 R518)
CKPTS=(temp/owned1/vote/R_v2/best.pt temp/owned1/vote/R336_r3/best.pt temp/owned1/vote/R518_r3/best.pt)
SUBJ=(Volunteer1 Volunteer2 Patient_2024Jan04_Cardiomyopathy_AFib)
I=$SLURM_ARRAY_TASK_ID; A=$((I / 3)); S=$((I % 3))
sleep $((I * 15))
echo "[sbatch] $(hostname) arm=${ARMS[$A]} subject=${SUBJ[$S]}"
$PY -u -m latent.eval_miitt_rt recon --ckpt "${CKPTS[$A]}" --arm "${ARMS[$A]}" --subject "${SUBJ[$S]}" --out temp/owned1/miitt_rt
echo "[sbatch] done"
