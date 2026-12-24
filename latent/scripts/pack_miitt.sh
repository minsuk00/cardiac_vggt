#!/bin/bash
# docs/142: pack the scored MIITT RT run's nnU-Net dirs into ONE tar PER SUBJECT (<out>/nifti_s<sidx>.tar holding that
# subject's ef_in inputs + ef_seg masks; seg masks kept, lossless) + ef_nifti_meta.tar (manifest, dump id, seg logs).
# Loose files are removed only after every tar passes tar --compare and the member counts add up.
# Extract: for f in <out>/*.tar; do tar xf $f -C <out>; done
#   bash latent/scripts/pack_miitt.sh <out>            (SFX= for a Task114 run: ef_seg/, rows.json)
set -euo pipefail
OUT=${1:?out dir}
SFX=${SFX-_cinema_acdc}; SEG=ef_seg$SFX
[ -f "$OUT/rows$SFX.json" ] || { echo "not scored: $OUT"; exit 1; }
[ -d "$OUT/ef_in" ] || { echo "already packed: $OUT"; exit 0; }
cd "$OUT"
n=$(find ef_in "$SEG" -type f | wc -l); m=0
for s in $(ls ef_in | sed -n 's/^miitt__s\([0-9]*\)__.*/\1/p' | sort -u); do
  find ef_in "$SEG" -type f -name "miitt__s${s}__*" | sort > "nifti_s${s}.list"
  tar cf "nifti_s${s}.tar.tmp" -T "nifti_s${s}.list"
  tar df "nifti_s${s}.tar.tmp"
  m=$((m + $(tar tf "nifti_s${s}.tar.tmp" | wc -l)))
done
find ef_in "$SEG" -type f ! -name 'miitt__s*' | sort > meta.list
tar cf ef_nifti_meta.tar.tmp -T meta.list; tar df ef_nifti_meta.tar.tmp
m=$((m + $(tar tf ef_nifti_meta.tar.tmp | wc -l)))
[ "$n" -eq "$m" ] || { echo "FAIL: $n files vs $m members"; exit 1; }
for f in *.tar.tmp; do mv "$f" "${f%.tmp}"; done
rm -f ./*.list
rm -rf ef_in "$SEG"
echo "packed $OUT ($n files)"
