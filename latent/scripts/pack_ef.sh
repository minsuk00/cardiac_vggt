#!/bin/bash
# Pack a scored eval task's segmenter dirs (ef_in/, ef_seg$SFX/: ~10k NIfTIs per task) into ONE <task>/ef_nifti.tar
# (lossless; seg masks kept) and remove the loose files only after tar --compare passes and the member count
# equals the file count. The owned1 fileset is inode-capped (docs/139 §3). Extract: tar xf <task>/ef_nifti.tar -C <task>
#   [SFX=_cinema_acdc] bash latent/scripts/pack_ef.sh <task_dir> [...]      (SFX empty = the older Task114 dirs)
set -euo pipefail
SFX=${SFX:-}
for TD in "$@"; do
  [ -f "$TD/ef$SFX/rows.json" ] || { echo "skip $TD: not scored"; continue; }
  [ -d "$TD/ef_in" ] || { echo "skip $TD: already packed"; continue; }
  n=$(find "$TD/ef_in" "$TD/ef_seg$SFX" | wc -l)
  tar cf "$TD/ef_nifti.tar.tmp" -C "$TD" ef_in "ef_seg$SFX"
  m=$(tar tf "$TD/ef_nifti.tar.tmp" | wc -l)
  [ "$n" -eq "$m" ] || { echo "FAIL $TD: $n files vs $m members"; exit 1; }
  tar df "$TD/ef_nifti.tar.tmp" -C "$TD"
  mv "$TD/ef_nifti.tar.tmp" "$TD/ef_nifti.tar"
  rm -rf "$TD/ef_in" "$TD/ef_seg$SFX"
  echo "packed $TD ($n)"
done
