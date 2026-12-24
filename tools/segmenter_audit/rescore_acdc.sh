#!/bin/bash
#SBATCH --account=jjparkcv98
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --gpu_cmode=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=14:00:00
#SBATCH --job-name=rescore_acdc
#SBATCH --mail-user=minsukc@umich.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/home/minsukc/vggt/scratch/eval/_segmenter_audit/logs/rescore_acdc_%j.out
#SBATCH --open-mode=append
# docs/147 §11: finish the CineMA-acdc re-score of the latent-fusion vote arms, then score.
# Rebuilds the disposable /tmp cinema env (docs/147 §7, pinned to cinema_env/pip_freeze.txt), extracts gt+m60 of
# every vote arm to /tmp, runs CineMA-acdc (4 procs on one GPU; existing outputs are skipped), then scores.
# Task114 outputs are only read. Submit from the repo root:  sbatch tools/segmenter_audit/rescore_acdc.sh
set -euo pipefail
hostname; nvidia-smi -L
cd /home/minsukc/vggt
S=scratch/eval/_segmenter_audit
L=$S/logs
T=/tmp/$USER
export HF_HOME=$T/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$T/envs/cinema/bin/python

# 1. env (same recipe as docs/147 §7, versions pinned to the persisted freeze)
if [ ! -f $T/envs/cinema/.ok_v2 ]; then
  mkdir -p $T/src
  [ -d $T/src/CineMA ] || git clone -q https://github.com/mathpluscode/CineMA $T/src/CineMA
  git -C $T/src/CineMA checkout -q c10daa1
  rm -rf $T/envs/cinema
  micromamba create -y -q -p $T/envs/cinema python=3.11 pip -c conda-forge
  # drop: the editable CineMA line; conda-local "@ file://" lines (packaging, already installed by conda);
  # "-cu12==" orphans of the first torch-2.6+cu124 install (cinema_env.log l.170) - they share
  # site-packages/nvidia/*/lib with torch 2.15's cu13 libs and break it (undefined ncclCommResume)
  grep -v -e '^-e ' -e ' @ file://' -e '-cu12==' $S/cinema_env/pip_freeze.txt > $T/freeze.txt
  $T/envs/cinema/bin/pip install -q -r $T/freeze.txt
  (cd $T/src/CineMA && $T/envs/cinema/bin/pip install -q --no-deps -e .)
  $PY -c "import torch, cinema; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda OK')"
  touch $T/envs/cinema/.ok_v2
fi
$PY - <<'EOF'
import hashlib
from huggingface_hub import hf_hub_download
p = hf_hub_download("mathpluscode/CineMA", "finetuned/segmentation/acdc_sax/acdc_sax_0.safetensors")
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
ref = "scratch/eval/_segmenter_audit/cinema_env/weights/acdc_sax/acdc_sax_0.safetensors"
assert h(p) == h(ref), "acdc weights differ from the persisted copy"
print("acdc weights sha256 OK")
EOF

# 2. inputs (read-only tars on owned1 -> /tmp)
for a in R R336 R518 C2 L Rref R224i518 R224s518 R_seed1 R336_seed1; do
  bash tools/segmenter_audit/extract_vote.sh $a "gt m60" | tail -1
done

# 3. CineMA-acdc on the unfinished sets
for set in voteL voteRref voteR224i518 voteR224s518 voteR_seed1 voteR336_seed1; do
  for s in 0 1 2 3; do
    $PY tools/segmenter_audit/run_cinema.py --ckpt acdc --set $set --shard $s/4 > $L/rescore_acdc_${set}_$s.log 2>&1 &
  done
  wait
  echo "$(date +%H:%M) $set $(find $S/seg_cinema_acdc_s0_$set -name '*.nii.gz' | wc -l) files"
done
if grep -lE 'Traceback|Error|Killed|OOM' $L/rescore_acdc_vote*_?.log; then echo "ERRORS in logs"; exit 1; fi

# 4. score (svr env; new result files only)
micromamba run -n svr python tools/segmenter_audit/score_af12_all.py
micromamba run -n svr python tools/segmenter_audit/score_vote_arms.py --volumes
micromamba run -n svr python tools/segmenter_audit/score_vote_arms.py
echo RESCORE_ALL_DONE
