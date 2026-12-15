"""docs/147 §8: manifest of the latent-fusion vote arm's eval volumes (extract_vote.sh -> /tmp/$USER/vote<ARM>)
for run_cinema.py --set vote<ARM>. Rows: gt and m60 (all-frames) volumes, every phase, af60 + hrv60.

Usage (svr env): python tools/segmenter_audit/build_vote_manifest.py [ARM=R] [NS=gt,m60]
Other arms: NS=m60 only. Their gt volumes are byte-identical to R's (checked by md5 in score_vote.py),
so R's gt segmentations are reused.
"""
import glob
import json
import os
import sys

import pandas as pd

ARM = sys.argv[1] if len(sys.argv) > 1 else "R"
ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
SRC = f"/tmp/{os.environ['USER']}/vote{ARM}"
BUNDLES = "/home/minsukc/vggt-latent-fusion/temp/owned1/eval60_full"
NS = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("gt", "m60")

rows = []
for td in sorted(glob.glob(f"{SRC}/*/")):
    task = os.path.basename(td.rstrip("/"))
    subs = {s["sidx"]: s for s in json.load(open(f"{td}/ef_in/ef_manifest.json"))["subjects"]}
    for f in sorted(glob.glob(f"{td}/ef_in/*_0000.nii.gz")):
        case = os.path.basename(f)[:-len("_0000.nii.gz")]
        cohort, s, n, t = case.split("__")
        if n not in NS:
            continue
        sub = subs[int(s[1:])]
        assert sub["cohort"] == cohort, (case, sub["cohort"])
        rows.append({"case": case, "task": task, "cohort": cohort, "id": sub["subject"], "n": n, "t": int(t[1:]),
                     "inp": f, "seg114": f"{td}/ef_seg/{case}.nii.gz",
                     "roi": f"{BUNDLES}/{cohort}/out/{sub['subject']}/mask_heart_pad10.nii.gz"})
df = pd.DataFrame(rows)
assert df.seg114.map(os.path.exists).all() and df.roi.drop_duplicates().map(os.path.exists).all()
df.to_csv(f"{ROOT}/inputs_vote{ARM}_manifest.csv", index=False)
print(len(df), "volumes;", df.groupby("id").ngroups, "subjects;", df.groupby(["task", "n"]).size().describe().to_dict())
print(df.groupby([df.cohort.str.split("_").str[1], "n"]).size().to_string())
