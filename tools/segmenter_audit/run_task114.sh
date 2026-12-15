#!/usr/bin/env bash
# Task114 (nnU-Net v1, M&Ms) on every audit input (docs/147) — the SAME nnUNet_predict call as
# evaluation/src/engine/run_seg.sh (3d_fullres default, -tr nnUNetTrainerV2_MMS, all folds),
# minus run_seg.sh's dump-id/config stamping, which is tied to ef_dice.py dump manifests.
# Usage: bash tools/segmenter_audit/run_task114.sh [config=3d_fullres] [part_id=0] [num_parts=1]
# (--part_id/--num_parts only shard the folder; each case is predicted identically.)
set -euo pipefail
ROOT=/home/minsukc/vggt/scratch/eval/_segmenter_audit
CFG=${1:-3d_fullres}
PART=${2:-0}
NPARTS=${3:-1}
OUT=$ROOT/seg_task114_${CFG}
mkdir -p "$OUT"
echo "$CFG" > "$OUT/nnunet_config"
micromamba run -n nnunet bash -c "source /home/minsukc/vggt/evaluation/src/engine/env.sh && \
  nnUNet_predict -i '$ROOT/inputs' -o '$OUT' -t 114 -m '$CFG' -tr nnUNetTrainerV2_MMS \
  --part_id $PART --num_parts $NPARTS"
shopt -s nullglob
_seg=("$OUT"/*.nii.gz)
echo "[task114] ${#_seg[@]} segs -> $OUT"
