"""docs/147 §12: latent-fusion R (N = 60) recon EDV/ESV/EF vs EXPERT labels, per segmenter.

Gated expert subset (69 = 21 ACDC + 48 M&Ms, C2J0K3 excluded), each in af60 and hrv60.
Recon EDV/ESV = max/min of R's phase curve; GT-cine EDV/ESV (same vote bundle, n == "gt") is reported alongside
as the segmenter's own floor on the same input space. Expert values: per_case.csv (*_exp, from §2).

Usage (svr env): python tools/segmenter_audit/score_R_vs_expert.py
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = "/home/minsukc/vggt/scratch/eval/_segmenter_audit/results"
EXCLUDE = {"MNMs_C2J0K3"}
SEGS = ["Task114", "CineMA-acdc", "CineMA-mnms"]


def main():
    p = pd.read_csv(f"{RES}/per_case.csv")
    exp = p[(p.cond == "gtroi") & (p.segmenter == "Task114") & ~p.id.isin(EXCLUDE)].set_index("id")
    exp = exp[["lv_edv_exp", "lv_esv_exp", "rv_edv_exp", "rv_esv_exp", "lv_ef_exp", "rv_ef_exp"]]
    v = pd.read_csv(f"{RES}/vote_R_volumes.csv")
    v = v[v.id.isin(exp.index) & v.n.isin(["gt", "m60"])]
    v["rhythm"] = v.cohort.str.split("_").str[1]
    rows = []
    for (rh, sid, n), g in v.groupby(["rhythm", "id", "n"]):
        for seg in SEGS:
            r = {"rhythm": rh, "id": sid, "input": "R" if n == "m60" else "GT cine", "segmenter": seg,
                 "n_phase": len(g)}
            for s in ("lv", "rv"):
                c = g.sort_values("t")[f"{seg}|{s}_ml"].to_numpy()
                ed, es = c.max(), c.min()
                ef = np.nan if es <= 0 else (ed - es) / ed * 100
                for k, val in (("edv", ed), ("esv", es)):
                    e = exp.loc[sid, f"{s}_{k}_exp"]
                    r[f"{s}_{k}_err%"] = (val - e) / e * 100
                r[f"{s}_ef_err"] = ef - exp.loc[sid, f"{s}_ef_exp"]
            rows.append(r)
    d = pd.DataFrame(rows)
    assert d.groupby(["rhythm", "input", "segmenter"]).size().eq(69).all()
    d.to_csv(f"{RES}/R_vs_expert_per_subject.csv", index=False)

    cols = [c for c in d.columns if c.endswith("_err%") or c.endswith("_ef_err")]
    out = []
    for (rh, inp, seg), g in d.groupby(["rhythm", "input", "segmenter"]):
        r = {"rhythm": rh, "input": inp, "segmenter": seg, "n": len(g)}
        for c in cols:
            r[c.replace("_err%", "").replace("_err", "") + "_bias"] = g[c].mean()
            r[c.replace("_err%", "").replace("_err", "") + "_abs"] = g[c].abs().mean()
        out.append(r)
    s = pd.DataFrame(out)
    s.to_csv(f"{RES}/R_vs_expert_summary.csv", index=False)

    # paired: |err| Task114 - |err| CineMA-acdc, R input, per rhythm
    pr = []
    for rh in ("af60", "hrv60"):
        a = d[(d.rhythm == rh) & (d.input == "R")].set_index(["id", "segmenter"])
        for c in cols:
            t, cm = a.xs("Task114", level=1)[c].abs(), a.xs("CineMA-acdc", level=1)[c].abs()
            pr.append({"rhythm": rh, "metric": c, "T114_minus_acdc": (t - cm).mean(), "p": wilcoxon(t, cm).pvalue})
    pr = pd.DataFrame(pr)
    pr.to_csv(f"{RES}/R_vs_expert_paired.csv", index=False)

    pd.set_option("display.width", 250)
    print(s.round(1).to_string(index=False))
    print(pr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
