"""docs/147 §9: EDV / ESV and volume-time-curve (VTC) error by segmenter.

A) gated cohort (n = 69, expert ED/ES labels): EDV/ESV signed and absolute % error vs expert, per segmenter x
   condition (GT x ROI, eval-protocol GT cine, VGGT / Fetal recons; recon EDV/ESV = 12-phase curve max/min).
B) gated recons: VTC NMAE of each recon vs the GT cine under the SAME segmenter (no expert VTC exists):
   mean_t |V_rec(t) - V_gt(t)| / max_t V_gt * 100 (as latent/ef_eval).
C) latent-fusion R (N = 60), af60/hrv60: the same VTC NMAE and EDV/ESV % error of R vs GT cine, same segmenter.

Usage (svr env): python tools/segmenter_audit/score_volumes_vtc.py
"""
import json

import numpy as np
import pandas as pd

RES = "/home/minsukc/vggt/scratch/eval/_segmenter_audit/results"
EXCLUDE = {"MNMs_C2J0K3"}
SEGS = ["Task114", "CineMA-acdc", "CineMA-mnms"]
REC = {"rec_vggt_final518_diff1000_ep300": "VGGT", "rec_fetal_cmr_4d": "Fetal"}


def nmae(c, g):
    return float(np.mean(np.abs(c - g)) / g.max() * 100)


def main():
    p = pd.read_csv(f"{RES}/per_case.csv")
    p = p[p.segmenter.isin(SEGS) & ~p.id.isin(EXCLUDE)]

    # A) volumes vs expert
    a = []
    for (seg, cond), g in p[p.cond.isin(["gtroi", "rec_gt", *REC])].groupby(["segmenter", "cond"]):
        r = {"segmenter": seg, "cond": REC.get(cond, cond), "n": len(g)}
        for s in ("lv", "rv"):
            for v in ("edv", "esv"):
                ok = g[(g[f"{s}_{v}"] > 0) & (g[f"{s}_{v}_exp"] > 0)]
                e = (ok[f"{s}_{v}"] - ok[f"{s}_{v}_exp"]) / ok[f"{s}_{v}_exp"] * 100
                r[f"{s}_{v}_bias%"] = e.mean()
                r[f"{s}_{v}_abs%"] = e.abs().mean()
        a.append(r)
    a = pd.DataFrame(a)
    a.to_csv(f"{RES}/volumes_vs_expert.csv", index=False)

    # B) gated recon VTC vs GT cine, same segmenter
    b = []
    for seg, g in p[p.cond.isin(["rec_gt", *REC])].groupby("segmenter"):
        gt = g[g.cond == "rec_gt"].set_index("id")
        for cond, name in REC.items():
            for s in ("lv", "rv"):
                vals = []
                for _, r in g[g.cond == cond].iterrows():
                    c, ref = np.array(json.loads(r[f"{s}_curve"])), np.array(json.loads(gt.loc[r.id, f"{s}_curve"]))
                    vals.append(nmae(c, ref))
                b.append({"cohort": "gated", "segmenter": seg, "method": name, "struct": s, "n": len(vals),
                          "vtc_nmae": np.mean(vals), "vtc_nmae_median": np.median(vals)})

    # C) R (N = 60) vs GT cine, same segmenter
    v = pd.read_csv(f"{RES}/vote_R_volumes.csv")
    v = v[~v.id.isin(EXCLUDE)].sort_values(["cohort", "id", "n", "t"])
    v["rhythm"] = v.cohort.str.split("_").str[1]
    c = []
    for (rh, coh, sid), g in v.groupby(["rhythm", "cohort", "id"]):
        gt, rec = g[g.n == "gt"], g[g.n == "m60"]
        for seg in SEGS:
            for s in ("lv", "rv"):
                G, R = gt[f"{seg}|{s}_ml"].to_numpy(), rec[f"{seg}|{s}_ml"].to_numpy()
                c.append({"rhythm": rh, "id": sid, "segmenter": seg, "struct": s, "vtc_nmae": nmae(R, G),
                          "edv_err%": (R.max() - G.max()) / G.max() * 100,
                          "esv_err%": (R.min() - G.min()) / G.min() * 100})
    c = pd.DataFrame(c)
    cs = c.groupby(["rhythm", "segmenter", "struct"]).agg(
        n=("id", "size"), vtc_nmae=("vtc_nmae", "mean"), vtc_nmae_median=("vtc_nmae", "median"),
        edv_bias=("edv_err%", "mean"), edv_abs=("edv_err%", lambda x: x.abs().mean()),
        esv_bias=("esv_err%", "mean"), esv_abs=("esv_err%", lambda x: x.abs().mean())).reset_index()
    b = pd.concat([pd.DataFrame(b), cs.rename(columns={"rhythm": "cohort"}).assign(method="R N=60")])
    b.to_csv(f"{RES}/vtc_and_volumes_vs_gtcine.csv", index=False)

    pd.set_option("display.width", 250)
    print("A) volumes vs expert (%)\n", a.round(1).to_string(index=False))
    print("B/C) recon vs GT cine, same segmenter\n", b.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
