"""Per-subject paired N=1 vs N=8 vs N=60 (seq 224 trunk, af60/hrv60 test): PSNR (mean over 12 targets) and |dEF|."""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

E = "/home/minsukc/vggt-latent2/temp/owned1/e2"
for rh in ("af60", "hrv60"):
    P = {}
    for d, arms in ((f"{E}/af60seq_N1", ("trunk1",)), (f"{E}/af60seq_final", ("trunk8", "trunkall"))):
        for f in glob.glob(f"{d}/*_{rh}/*.json"):
            if os.path.basename(os.path.dirname(f)).startswith(("score", "figs")):
                continue
            j = json.load(open(f))
            k = (j["cohort"], j["subject"])
            for a in arms:
                P.setdefault(k, {})[a] = float(np.mean(j["per_target"][a]))
    E_ = {}
    for d, sc, arms in ((f"{E}/af60seq_N1", "score", ("trunk1",)),
                        (f"{E}/af60seq_final", "score2", ("trunk8", "trunkall"))):
        for r in json.load(open(f"{d}/{sc}_{rh}/rows.json")):
            for a in arms:
                E_.setdefault(r["subject"], {})[a] = abs(r["arms"][a]["ef"] - r["arms"]["gt"]["ef"])
    keys = sorted(P)
    print(f"== {rh}  n={len(keys)} subjects")
    print(f"{'subject':48s} {'P1':>6s} {'P8':>6s} {'P60':>6s} | {'dEF1':>5s} {'dEF8':>5s} {'dEF60':>5s}")
    for k in keys:
        p, e = P[k], E_[k[1]]
        print(f"{k[0][:8]+' '+k[1][-30:]:48s} {p['trunk1']:6.2f} {p['trunk8']:6.2f} {p['trunkall']:6.2f} | "
              f"{e['trunk1']:5.1f} {e['trunk8']:5.1f} {e['trunkall']:5.1f}")
    for lo, hi in (("trunk1", "trunk8"), ("trunk8", "trunkall"), ("trunk1", "trunkall")):
        dp = np.array([P[k][hi] - P[k][lo] for k in keys])
        de = np.array([E_[k[1]][hi] - E_[k[1]][lo] for k in keys])
        print(f"{lo}->{hi}: PSNR gain mean {dp.mean():+.2f} median {np.median(dp):+.2f} min {dp.min():+.2f} "
              f"improved {int((dp > 0).sum())}/{len(dp)} p={wilcoxon(dp).pvalue:.1e} | "
              f"|dEF| change mean {de.mean():+.1f} median {np.median(de):+.1f} better {int((de < 0).sum())}/{len(de)} "
              f"p={wilcoxon(de).pvalue:.1e}")
