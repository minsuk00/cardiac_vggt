"""LV volume curve per curated-v2 subject from CineMA-acdc (12 phases, mL) -> latent/phase_lv_curves_cinema.json,
same format and keys as latent/phase_lv_curves.json (Task114, build_phase_table.py). Used by train_splat
--phase-table (docs/148 TODO: rebuild the phi table with CineMA-acdc).

Sources (CineMA-acdc segs of the on-disk GT cines, docs/147 §14 recipe), scratch/eval/_segmenter_audit/results/:
  traingt_volumes.csv (628 x 12, lv_ml), valgt_volumes.csv (90 x 12, 'CineMA-acdc|lv_ml'), testgt_volumes.csv (180 x 12).
Keys = the Task114 table's rel_paths (subject id = basename, unique); every one of its 898 must be covered.

    python latent/scripts/build_phase_table_cinema.py
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = "/home/minsukc/vggt/scratch/eval/_segmenter_audit/results"
SRC = (("traingt_volumes.csv", "lv_ml"), ("valgt_volumes.csv", "CineMA-acdc|lv_ml"), ("testgt_volumes.csv", "lv_ml"))
OUT = os.path.join(ROOT, "latent", "phase_lv_curves_cinema.json")

if __name__ == "__main__":
    assert not os.path.exists(OUT), f"{OUT} exists (never overwritten)"
    old = json.load(open(os.path.join(ROOT, "latent", "phase_lv_curves.json")))
    rel = {os.path.basename(k): k for k in old}
    assert len(rel) == len(old) == 898
    vol = {}
    for f, col in SRC:
        for r in csv.DictReader(open(os.path.join(RES, f))):
            vol.setdefault(r["id"], {})[int(r["t"])] = float(r[col])
    assert set(vol) == set(rel), (len(vol), len(set(rel) - set(vol)))
    table = {}
    for sid, v in vol.items():
        assert sorted(v) == list(range(12)), sid
        c = [v[t] for t in range(12)]
        assert min(c) > 0 and max(c) > min(c), (sid, c)
        table[rel[sid]] = c
    json.dump(table, open(OUT, "w"), indent=0)
    print(len(table), OUT)
