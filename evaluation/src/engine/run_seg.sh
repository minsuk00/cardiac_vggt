#!/usr/bin/env bash
# Step 2/3 of the EF/Dice chain — segmentation ACROSS THE ENV BOUNDARY. Default CineMA-acdc
# (seg_cinema.py in the /tmp cinema env, docs/147 §10); SEG_CFG=2d|3d_fullres runs the legacy
# nnU-Net v1 Task114 (M&Ms) below.
#
# ef_dice.py runs in `svr`, but the segmenter is nnU-Net v1 in the SEPARATE `nnunet` env
# (RESULTS_FOLDER etc. are set by evaluation/src/engine/env.sh). This wrapper is git-tracked so the
# middle step is reproducible instead of living only in a driver sbatch. Like run_svrtk3d.sh /
# run_nesvor.sh it crosses envs, so it is a shell wrapper, not an engine python step.
#
# Full chain (all git-tracked):
#   python evaluation/src/score/ef_dice.py dump  <IN> --method <m> --cohorts ...
#   bash   evaluation/src/engine/run_seg.sh          <IN> <SEG>
#   python evaluation/src/score/ef_dice.py score <SEG> --input <IN> --out <ef.json>
#   python evaluation/src/score/ef_dice.py plot  <ef.json> --out <ef.png>
#
# Usage: bash evaluation/src/engine/run_seg.sh <input_dir> <seg_dir>
set -euo pipefail
VGGT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)   # this checkout (was hardcoded /home/minsukc/vggt)
IN=${1:?input_dir with ef_dice.py dump output (*_0000.nii.gz)}
SEG=${2:?seg_dir (nnU-Net output)}
ENV_SH=$VGGT/evaluation/src/engine/env.sh
mkdir -p "$SEG"
shopt -s nullglob   # empty globs expand to nothing (not a literal), so the count is honest under set -e

_in=("$IN"/*_0000.nii.gz)
[ "${#_in[@]}" -gt 0 ] || { echo "run_seg: no *_0000.nii.gz in $IN — run ef_dice.py dump first" >&2; exit 1; }

# Tie the seg_dir to THIS dump (ef_dice.py score checks <SEG>/ef_dump_id against the manifest's
# dump_id — content-keyed, so GPFS mtime refreshes can't fake or break freshness). A seg_dir
# already stamped with a different id holds segs from another dump: refuse, don't mix.
DUMP_ID=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['meta']['dump_id'])" "$IN/ef_manifest.json") \
  || { echo "run_seg: $IN/ef_manifest.json has no meta.dump_id — re-run ef_dice.py dump" >&2; exit 1; }
if [ -f "$SEG/ef_dump_id" ] && [ "$(cat "$SEG/ef_dump_id")" != "$DUMP_ID" ]; then
  echo "run_seg: $SEG belongs to dump $(cat "$SEG/ef_dump_id"), not $DUMP_ID — use a fresh seg_dir" >&2; exit 1
fi
_old=("$SEG"/*.nii.gz)
if [ ! -f "$SEG/ef_dump_id" ] && [ "${#_old[@]}" -gt 0 ]; then
  echo "run_seg: $SEG already holds ${#_old[@]} unstamped segs — use a fresh seg_dir" >&2; exit 1
fi
echo "$DUMP_ID" > "$SEG/ef_dump_id"

# Segmenter config, stamped into the seg_dir alongside the dump id and guarded the same way.
# ef_dice.py score refuses a seg_dir whose stamp disagrees with its own SEG_CFG -- that guard is
# what makes "3D predictions silently scored against 2D GT segs" impossible rather than unlikely,
# because the GT cache key never included the segmenter.
# NOT fetal4d_gate.py's nnUNet_predict, which stays 2d: that call is the BASELINE'S OWN gating
# front end, not a metric, and changing it would change the method we are comparing against.
# Default = CineMA-acdc (docs/147 §10, from 2026-12-11); SEG_CFG=2d|3d_fullres = legacy Task114.
SEG_CFG=${SEG_CFG:-cinema_acdc}
if [ -f "$SEG/nnunet_config" ] && [ "$(cat "$SEG/nnunet_config")" != "$SEG_CFG" ]; then
  echo "run_seg: $SEG holds $(cat "$SEG/nnunet_config") segs, not $SEG_CFG — use a fresh seg_dir" >&2; exit 1
fi
echo "$SEG_CFG" > "$SEG/nnunet_config"

if [ "$SEG_CFG" = cinema_acdc ]; then
  echo "[run_seg] CineMA-acdc   in=$IN (${#_in[@]} vols)  out=$SEG"
  # shellcheck source=cinema_env.sh
  source "$VGGT/evaluation/src/engine/cinema_env.sh"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$CINEMA_PY" "$VGGT/evaluation/src/engine/seg_cinema.py" "$IN" "$SEG"
else
  echo "[run_seg] Task114 $SEG_CFG nnUNetTrainerV2_MMS   in=$IN (${#_in[@]} vols)  out=$SEG"
  micromamba run -n nnunet bash -c "source '$ENV_SH' && \
    nnUNet_predict -i '$IN' -o '$SEG' -t 114 -m '$SEG_CFG' -tr nnUNetTrainerV2_MMS"
fi

_seg=("$SEG"/*.nii.gz)
echo "[run_seg] segmented ${#_seg[@]} volumes -> $SEG"
