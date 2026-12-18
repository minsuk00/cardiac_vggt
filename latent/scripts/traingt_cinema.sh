#!/bin/bash
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:1
#SBATCH --gpu_cmode=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=24:00:00
#SBATCH --job-name=traingt_cinema
#SBATCH --output=/home/minsukc/vggt/scratch/eval/_segmenter_audit/logs/traingt_%j.out
#SBATCH --open-mode=append
# docs/148 §8f TODO: CineMA-acdc on the 628 train GT cines x 12 phases, the val recipe of docs/147 §14
# (vggt-cinema tools/segmenter_audit/valgt.sh steps 1-2, same env, weights check and run_cinema.py).
# Writes only NEW paths: inputs_traingt_manifest.csv, seg_cinema_acdc_s0_traingt/. Data is only read.
# Submit: unset ${!SLURM_@}; sbatch --account=jjparkcv_owned1 --partition=spgpu2 latent/scripts/traingt_cinema.sh
# SET=test (env) runs the same on the 180 v2 test GT cines x 12 phases -> seg_cinema_acdc_s0_testgt/ (2160 segs).
set -euo pipefail
hostname; nvidia-smi -L
SET=${SET:-train}; NEXP=$([ "$SET" = test ] && echo 2160 || echo 7536)
CIN=/home/minsukc/vggt                 # run_cinema.py (merged to main from exp/cinema-eval; that worktree is gone)
S=/home/minsukc/vggt/scratch/eval/_segmenter_audit
T=/tmp/$USER
export HF_HOME=$T/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$T/envs/cinema/bin/python

if [ ! -f $T/envs/cinema/.ok_v2 ]; then
  mkdir -p $T/src
  [ -d $T/src/CineMA ] || git clone -q https://github.com/mathpluscode/CineMA $T/src/CineMA
  git -C $T/src/CineMA checkout -q c10daa1
  rm -rf $T/envs/cinema
  micromamba create -y -q -p $T/envs/cinema python=3.11 pip -c conda-forge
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
ref = "/home/minsukc/vggt/scratch/eval/_segmenter_audit/cinema_env/weights/acdc_sax/acdc_sax_0.safetensors"
assert h(p) == h(ref), "acdc weights differ from the persisted copy"
print("acdc weights sha256 OK")
EOF

[ -f $S/inputs_${SET}gt_manifest.csv ] || micromamba run -n svr python /home/minsukc/vggt-phase/latent/scripts/build_traingt_manifest.py $SET
$PY $CIN/tools/segmenter_audit/run_cinema.py --ckpt acdc --set ${SET}gt
n=$(find $S/seg_cinema_acdc_s0_${SET}gt -name '*.nii.gz' ! -name '.*' | wc -l)
echo "CineMA $SET segs: $n / $NEXP"; [ "$n" -eq "$NEXP" ]
echo ALL DONE
