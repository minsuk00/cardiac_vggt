#!/bin/bash
#SBATCH --account=jjparkcv98
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24g
#SBATCH --time=02:00:00
#SBATCH --job-name=gt_qc_render
#SBATCH --output=/home/minsukc/vggt/scratch/eval/_segmenter_audit/logs/gt_qc_render_%j.out
# docs/147 §13: (1) copy Task114's GT-cine masks out of the read-only vote-R tars to GPFS (kept: seg masks are never
# regenerated for free), (2) render per-subject QC figures for CineMA-acdc and Task114 (180 subjects each).
# Submit from the repo root:  sbatch tools/segmenter_audit/gt_qc_render.sh
set -euo pipefail
hostname
cd /home/minsukc/vggt
S=scratch/eval/_segmenter_audit
SRC=/home/minsukc/vggt-latent-fusion/temp/owned1/vote_full/R/tasks
D=$S/seg_task114_voteR_gt
for td in $SRC/*_af60_p*/; do
  t=$(basename $td)
  [ -f $D/$t/.done ] && continue
  ( mkdir -p $D/$t && tar xf $td/ef_nifti.tar -C $D/$t --strip-components=1 --wildcards 'ef_seg/*__gt__*' \
      && touch $D/$t/.done && echo "$t $(ls $D/$t | grep -c nii.gz)" ) &
  while [ $(jobs -r | wc -l) -ge 4 ]; do sleep 2; done
done
wait
echo "task114 gt masks: $(find $D -name '*.nii.gz' | wc -l) (expect 10800 = 180 x 60)"
micromamba run -n svr python tools/segmenter_audit/render_gt_qc_subj.py cinema --procs 8 | tail -1
micromamba run -n svr python tools/segmenter_audit/render_gt_qc_subj.py task114 --procs 8 | tail -1
echo "figs: cinema $(ls $S/figs/gt_qc_cinema | wc -l) task114 $(ls $S/figs/gt_qc_task114 | wc -l)"
echo GT_QC_RENDER_DONE
