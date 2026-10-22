"""Source-stratified val subset (goal docs/137): n per source from the curated-v2 val split, spread over
(centre, vendor) round-robin, deterministic. The old fixed 30 (`Subjects(..., 30, seeded=True)` = the
first 30 dataset indices) has 0 CMRx2024 and 2 M&Ms subjects.

    idx = stratified_indices(ds, 6)          # dataset indices into ds.subjects (5 sources -> 30)
"""
import os

import pandas as pd

from latent.train import ROOT

MANIFEST = os.path.join(ROOT, "training", "splits", "manifest.csv")


def subject_id(path):
    """'.../<ID>/sax' -> '<ID>' (as MRIDataset's ef_val_sweep keys subjects)."""
    p = path.rstrip("/")
    return os.path.basename(os.path.dirname(p)) if os.path.basename(p) == "sax" else os.path.basename(p)


def stratified_indices(ds, n_per_source=6):
    m = pd.read_csv(MANIFEST).set_index("id")
    ids = [subject_id(p) for p in ds.subjects]
    missing = [i for i in ids if i not in m.index]
    assert not missing, f"subjects not in manifest: {missing[:5]}"
    rows = m.loc[ids].assign(idx=range(len(ids)))
    rows["grp"] = rows["centre"].fillna("?").astype(str) + "/" + rows["vendor"].fillna("?").astype(str)
    out = []
    for src, g in rows.groupby("source", sort=True):
        groups = [list(gg.sort_index()["idx"]) for _, gg in g.groupby("grp", sort=True)]
        pick = []
        while len(pick) < n_per_source and any(groups):
            for gg in groups:
                if gg and len(pick) < n_per_source:
                    pick.append(gg.pop(0))
        out += pick
    return out
