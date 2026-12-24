"""docs/147 §14: segmenter-on-val-GT vs EXPERT labels, for the val ACDC/M&Ms subjects (arbitrates visual QC flags).

Expert ED/ES volumes come from the native source labels (align_labels.native_labels + remap; volume is invariant
to the reframe, so no resampling is needed). Segmenter volumes = max/min over the 12 on-disk phases
(results/valgt_volumes.csv). Errors in % of the expert value; EF in pp.
    python tools/segmenter_audit/valgt_expert.py  -> results/valgt_vs_expert.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align_labels import DATA, LV, RV, native_labels, remap  # noqa: E402

REPO = "/home/minsukc/vggt"
RES = f"{REPO}/scratch/eval/_segmenter_audit/results"

man = pd.read_csv(f"{REPO}/scratch/eval/_segmenter_audit/inputs_valgt_manifest.csv").drop_duplicates("id")
man = man[man.task.isin(["ACDC_sax", "MNMs_sax"])]
vol = pd.read_csv(f"{RES}/valgt_volumes.csv")
rows = []
for _, r in man.iterrows():
    sax = os.path.dirname(r.roi)
    meta = json.load(open(f"{sax}/convert_meta.json"))
    src = r.task.split("_")[0]
    row = type("R", (), {"source": src})()
    ed, es, vox = native_labels(row, meta)
    ed, es = remap(ed, src), remap(es, src)
    ml = lambda a, l: float((a == l).sum()) * vox / 1000.0
    e = {"lv_edv": ml(ed, LV), "lv_esv": ml(es, LV), "rv_edv": ml(ed, RV), "rv_esv": ml(es, RV)}
    g = vol[vol.id == r.id]
    assert len(g) == 12
    for seg in ["CineMA-acdc", "Task114"]:
        lv, rv = g[f"{seg}|lv_ml"], g[f"{seg}|rv_ml"]
        s = {"lv_edv": lv.max(), "lv_esv": lv.min(), "rv_edv": rv.max(), "rv_esv": rv.min()}
        d = {"id": r.id, "segmenter": seg}
        for k in e:
            d[f"{k}_err%"] = (s[k] - e[k]) / e[k] * 100
        for st in ["lv", "rv"]:
            ef = lambda x: (x[f"{st}_edv"] - x[f"{st}_esv"]) / x[f"{st}_edv"] * 100
            d[f"{st}_ef_err"] = ef(s) - ef(e)
            d[f"{st}_ef_exp"] = ef(e)
        rows.append(d)
out = pd.DataFrame(rows)
out.to_csv(f"{RES}/valgt_vs_expert.csv", index=False)
cols = [c for c in out.columns if c.endswith("_err%") or c.endswith("_ef_err")]
print(out.groupby("segmenter")[cols].apply(lambda x: x.abs().mean()).round(1).to_string())
print("n per segmenter:", out.groupby("segmenter").size().to_dict())
