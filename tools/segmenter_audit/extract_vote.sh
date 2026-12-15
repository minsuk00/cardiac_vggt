#!/bin/bash
# docs/147 §8: unpack the latent-fusion vote arm's eval volumes (read-only source on owned1) to node-local /tmp.
# Only ef_in + ef_seg (Task114) for the chosen N arms are extracted; the tars are never modified.
#   bash tools/segmenter_audit/extract_vote.sh [ARM=R] [NS="gt m1 m60"]
set -euo pipefail
ARM=${1:-R}
NS=${2:-"gt m1 m60"}
SRC=/home/minsukc/vggt-latent-fusion/temp/owned1/vote_full/$ARM/tasks
DST=/tmp/$USER/vote$ARM
mkdir -p "$DST"
for td in "$SRC"/*/; do
  t=$(basename "$td")
  [ -f "$DST/$t/.done" ] && continue
  pats=("ef_in/ef_manifest.json")
  for n in $NS; do pats+=("ef_in/*__${n}__*" "ef_seg/*__${n}__*"); done
  mkdir -p "$DST/$t"
  tar xf "$td/ef_nifti.tar" -C "$DST/$t" --wildcards "${pats[@]}"
  cp "$td/ef/rows.json" "$DST/$t/rows.json"
  touch "$DST/$t/.done"
  echo "$t in=$(ls "$DST/$t/ef_in" | wc -l) seg=$(ls "$DST/$t/ef_seg" | wc -l)"
done
echo EXTRACT_DONE
