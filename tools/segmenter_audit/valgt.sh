#!/bin/bash
#SBATCH --account=jjparkcv_owned1
#SBATCH --partition=spgpu2
#SBATCH --gres=gpu:1
#SBATCH --gpu_cmode=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=4:00:00
#SBATCH --job-name=valgt_cinema
#SBATCH --mail-user=minsukc@umich.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/home/minsukc/vggt/scratch/eval/_segmenter_audit/logs/valgt_%j.out
#SBATCH --open-mode=append
# docs/147 §14: CineMA-acdc on the 90 val GT cines (x12 phases), score vs the Task114 reference, render QC figs.
# Writes only under scratch/eval/_segmenter_audit/ (seg_cinema_acdc_s0_valgt/, results/valgt_*, figs/valgt_qc_*).
# scratch/data/ (incl. cardiac_phase.csv and heart_seg.nii.gz) is only read.
# Prereq (login node, light): python tools/segmenter_audit/build_valgt_manifest.py
# Submit from the repo root: sbatch tools/segmenter_audit/valgt.sh
set -euo pipefail
hostname; nvidia-smi -L
cd /home/minsukc/vggt
S=scratch/eval/_segmenter_audit
T=/tmp/$USER
export HF_HOME=$T/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$T/envs/cinema/bin/python

# 1. env (identical recipe to rescore_acdc.sh)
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
ref = "scratch/eval/_segmenter_audit/cinema_env/weights/acdc_sax/acdc_sax_0.safetensors"
assert h(p) == h(ref), "acdc weights differ from the persisted copy"
print("acdc weights sha256 OK")
EOF

# 2. segment (existing outputs are skipped)
$PY tools/segmenter_audit/run_cinema.py --ckpt acdc --set valgt
n=$(find $S/seg_cinema_acdc_s0_valgt -name '*.nii.gz' ! -name '.*' | wc -l)
echo "CineMA val segs: $n / 1080"; [ "$n" -eq 1080 ]

# 3. score + render (svr env)
micromamba run -n svr python tools/segmenter_audit/valgt.py score
for s in cinema task114; do
  micromamba run -n svr python tools/segmenter_audit/valgt.py render $s --procs 8 | tail -1
  n=$(ls $S/figs/valgt_qc_$s/*.png | wc -l); echo "figs $s: $n / 90"; [ "$n" -eq 90 ]
done
echo ALL DONE
