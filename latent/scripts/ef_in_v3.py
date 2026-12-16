"""Drop the split-v3 QC-excluded subjects (docs/147 §15) from an UNPACKED ef_in/ copy, in place: their entries in
ef_manifest.json and their <cohort>__s<sidx>__* volumes. dump_id is kept. Their bundles (and mask_heart_pad10 ROIs)
are archived, so seg_cinema.py would otherwise exit on them. Run on a node-local copy, never on GPFS originals.
    python latent/scripts/ef_in_v3.py <ef_in>
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "evaluation"))
import paths  # noqa: E402

d = sys.argv[1]
p = os.path.join(d, "ef_manifest.json")
man = json.load(open(p))
qc = paths.qc_excluded()
drop = {(s["cohort"], int(s["sidx"])) for s in man["subjects"] if s["subject"] in qc}
man["subjects"] = [s for s in man["subjects"] if s["subject"] not in qc]
n = 0
for f in os.listdir(d):
    if f.endswith("_0000.nii.gz"):
        c, s = f.split("__")[:2]
        if (c, int(s[1:])) in drop:
            os.remove(os.path.join(d, f)); n += 1
json.dump(man, open(p, "w"), indent=1)
print(f"ef_in_v3: dropped {len(drop)} subjects ({n} volumes), kept {len(man['subjects'])}")
