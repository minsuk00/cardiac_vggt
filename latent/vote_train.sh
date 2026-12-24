#!/bin/bash
# "Every frame votes" arms (latent/train_splat.py, goal Step 2). One job per arm; 30k steps, val every 2000 at N=12.
#   V0  consecutive windows K~U{2..12}           V1  V0 + confidence loss (gamma,alpha = 1,0.01)
#   V2  V0 + per-frame rigid shift               L   V0 with K~U{12..KMAX}
#   R   V0 with random frame subsets             C1  V0 with c fixed (equal weights)
#   V4  V0 with backward fetch (planes z, z+-1) instead of forward splat
#   S   V0 with Delta = 0 (selection only: every pixel stays on its own plane)
# Requeue-safe: SIGUSR1 1800 s before the limit (a val pass is ~530 s + ~10 GB of saves) -> save last.pt -> requeue -> resume.
# Submit from the worktree root (resources = sbatch/train_final_518.sh: 48g, 5 cpus, 1 GPU):
#   unset ${!SLURM_@}; ARM=V0 OUT=temp/owned1/vote/V0_s30000 sbatch --account=jjparkcv_owned1 --partition=spgpu2 --export=ALL latent/vote_train.sh
#SBATCH --job-name=vote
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
#SBATCH --signal=B:USR1@1800
#SBATCH --open-mode=append
#SBATCH --output=temp/owned1/logs/slurm_%x_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${ARM:?set ARM=V0|V1|V2|L|R|C1|V4|S}" "${OUT:?set OUT}"
STEPS=${STEPS:-30000}
KMAX=${KMAX:-24}
case "$ARM" in
  V0) FLAGS="" ;;
  V1) FLAGS="--conf-loss 1,0.01" ;;
  V2) FLAGS="--rigid" ;;
  L)  FLAGS="--k-range 12,$KMAX" ;;
  R)  FLAGS="--sample rand" ;;
  C1) FLAGS="--conf fixed" ;;
  S)  FLAGS="--no-delta" ;;
  V4) FLAGS="--render fetch" ;;
  # docs/139 round 3 (R + one change each)
  Rref)     FLAGS="--sample rand --ref-sample rand" ;;
  # docs/142: R + the paper's gather-placement auxiliary (0.5); R_rerun = R from this tree as its paired control
  RG)       FLAGS="--sample rand --gather-w 0.5" ;;
  # docs/143: R + a breathing-tracked (unbreathed) anchored reference frame, train + val; control = R_rerun
  Rclean)   FLAGS="--sample rand --ref-clean" ;;
  # docs/145-146: R with the reference marker replaced by a target-phase query phi; control = R_rerun
  Ptime2)   FLAGS="--sample rand --phase time2" ;;
  Ptime3)   FLAGS="--sample rand --phase time3" ;;
  Pvol)     FLAGS="--sample rand --phase vol" ;;
  # Pvol with an acquired-phase target picked ~uniform in phi (no blended GT); control = Pvol / Pvol_seed1
  Pvol_int) FLAGS="--sample rand --phase vol --target int" ;;
  # Pvol with the phi table from CineMA-acdc LV curves (control = Pvol); + train on split v4 (control = Pvol_cin)
  Pvol_cin)    FLAGS="--sample rand --phase vol --phase-table latent/phase_lv_curves_cinema.json" ;;
  Pvol_cin_v4) FLAGS="--sample rand --phase vol --phase-table latent/phase_lv_curves_cinema.json --train-split training/splits/pooled_curated_v4.txt" ;;
  # STANDARD: Pvol_cin_v4 without the 32 train subjects whose CineMA GT seg (hence phi) is wrong
  Pvol_cin_v5) FLAGS="--sample rand --phase vol --phase-table latent/phase_lv_curves_cinema.json --train-split training/splits/pooled_curated_v5.txt" ;;
  R336)     FLAGS="--sample rand --img 336 --splat-res 336" ;;
  R518)     FLAGS="--sample rand --img 518 --splat-res 518 --max-frames 160 --eval-n2 0" ;;   # N=60 val OOMs at D>=18 (docs/139 §2)
  R224s518) FLAGS="--sample rand --splat-res 518" ;;
  # docs/143 round 4. Seeds: EXTRA="--seed 1" with ARM=R / R336. Fine-tunes: STEPS=2000.
  R224i518) FLAGS="--sample rand --init scratch/logs/210823094_final518_diff1000_curated898/ckpts/checkpoint_last.pt --keep-every 10000" ;;
  C0)       FLAGS="--sample rand --warm temp/owned1/vote/R_v2/best.pt" ;;                 # fine-tune control
  Cplus)    FLAGS="--sample rand --warm temp/owned1/vote/R_v2/best.pt --conf-sup ${CSUP:-1.0}" ;;
  Rcsup)    FLAGS="--sample rand --conf-sup ${CSUP:-1.0}" ;;                             # full run (only if Cplus passes)
  *) echo "bad ARM=$ARM"; exit 1 ;;
esac
# train_splat now defaults to the CineMA phi table + split v5, train and val (= Pvol_cin_v5, the standard arm). The
# arms trained before that keep what they were trained on: Task114 table, v2/v3 train split (628), v2 val (90).
case "$ARM" in
  Pvol_cin_v5) ;;
  Pvol_cin_v4) FLAGS="$FLAGS --val-split=" ;;
  Pvol_cin)    FLAGS="$FLAGS --train-split= --val-split=" ;;
  *)           FLAGS="$FLAGS --phase-table= --train-split= --val-split=" ;;
esac
FLAGS="$FLAGS ${EXTRA:-}"
PY=/home/minsukc/micromamba/envs/svr/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[sbatch] $(hostname) ARM=$ARM FLAGS=$FLAGS STEPS=$STEPS OUT=$OUT"
$PY -u -m latent.train_splat --steps "$STEPS" --val-every 2000 --eval-n 12 --ckpt-every 1000 $FLAGS --out "$OUT" &
PID=$!
trap 'echo "[sbatch] USR1 -> trainer"; kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID
