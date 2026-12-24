"""Re-score the CineMA-acdc tables (docs/147 §9C/§11/§12) without the GT-QC-excluded subjects (§13b).

Reads only existing per-subject CSVs in results/; prints full-cohort vs QC-excluded side by side.
Writes results/qc_excl_{vote_arms,vote_vs_R,af12,af12_vs_vggt,R_volumes,R_vs_expert}.csv.
"""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES = "scratch/eval/_segmenter_audit/results"
SEG = "CineMA-acdc"
import sys  # optional args: exclusion CSV names in results/ (union); default = the CineMA list
LISTS = sys.argv[1:] or ["gt_qc_exclude_cinema_acdc.csv"]
EXCL = set().union(*[set(pd.read_csv(f"{RES}/{f}").id) for f in LISTS])
print("excluding", len(EXCL), "subjects from", LISTS)
pd.set_option("display.width", 220)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.minimum(1, np.maximum.accumulate(p[o] * (m - np.arange(m))))
    out = np.empty(m); out[o] = adj
    return out


def paired(w, ref, key):
    rows = []
    for st, gg in w.groupby("struct"):
        p = gg.assign(k=gg.cohort + "|" + gg.id).pivot_table(index="k", columns="arm", values="abs_pen")
        for arm in p.columns.drop(ref):
            d = (p[arm] - p[ref]).dropna()
            rows.append({"struct": st, "arm": arm, "n": len(d), key: d.mean(), "p": wilcoxon(p[arm], p[ref]).pvalue})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    return r


def both(df, fn):
    out = []
    for tag, d in [("full", df), ("qc", df[~df.id.isin(EXCL)])]:
        out.append(fn(d).assign(set=tag))
    return pd.concat(out)


def summ(w):
    return w.groupby(["struct", "arm"]).agg(n=("id", "size"), fail=("fail", "sum"), mae_pen=("abs_pen", "mean"),
                                            medae=("abs_pen", "median"), bias=("err", "mean")).reset_index()


# --- vote arms (§11b) ---
v = pd.read_csv(f"{RES}/vote_arms_per_subject.csv"); v = v[v.segmenter == SEG]
print("vote arms present:", sorted(v.arm.unique()))
vs = both(v, summ); vs.to_csv(f"{RES}/qc_excl_vote_arms.csv", index=False)
print("\n== vote arms |dEF| MAE (pp), CineMA-acdc, full vs QC-excluded")
print(vs.pivot_table(index=["struct", "arm"], columns="set", values=["n", "mae_pen"]).round(2).to_string())
if "R" in v.arm.unique():
    vr = both(v, lambda d: paired(d, "R", "delta_vs_R")); vr.to_csv(f"{RES}/qc_excl_vote_vs_R.csv", index=False)
    print("\n== arm - R (pp), Holm")
    print(vr.pivot_table(index=["struct", "arm"], columns="set", values=["delta_vs_R", "p_holm"]).round(3).to_string())

# --- af12 (§11a) ---
a = pd.read_csv(f"{RES}/af12all_per_subject.csv"); a = a[a.segmenter == SEG]
as_ = both(a, summ); as_.to_csv(f"{RES}/qc_excl_af12.csv", index=False)
print("\n== af12 |dEF| MAE (pp)")
print(as_.pivot_table(index=["struct", "arm"], columns="set", values=["n", "mae_pen"]).round(2).to_string())
ref = "vggt_final518_diff1000_ep300"
av = both(a, lambda d: paired(d, ref, "arm_minus_vggt")); av.to_csv(f"{RES}/qc_excl_af12_vs_vggt.csv", index=False)
print("\n== af12 arm - VGGT (pp), Holm")
print(av.pivot_table(index=["struct", "arm"], columns="set", values=["arm_minus_vggt", "p_holm"]).round(3).to_string())

# --- R recon volumes vs GT cine, same segmenter (§9C) ---
vol = pd.read_csv(f"{RES}/vote_R_volumes.csv")
vol = vol[vol.n.isin(["gt", "m60"])]
rows = []
for (coh, sid, n), g in vol.groupby(["cohort", "id", "n"]):
    d = {"cohort": coh, "id": sid, "n": n}
    for s in ["lv", "rv"]:
        c = g[f"{SEG}|{s}_ml"]
        d[f"{s}_edv"], d[f"{s}_esv"] = c.max(), c.min()
    rows.append(d)
vv = pd.DataFrame(rows)
m = vv[vv.n == "m60"].merge(vv[vv.n == "gt"], on=["cohort", "id"], suffixes=("", "_gt"))
for c in ["lv_edv", "lv_esv", "rv_edv", "rv_esv"]:
    m[c + "_err%"] = (m[c] - m[c + "_gt"]) / m[c + "_gt"] * 100
m["rhythm"] = m.cohort.str.split("_").str[1]
cols = [c for c in m.columns if c.endswith("_err%")]
rv_out = []
for tag, d in [("full", m), ("qc", m[~m.id.isin(EXCL)])]:
    for rh, g in d.groupby("rhythm"):
        rv_out.append({"set": tag, "rhythm": rh, "n": len(g), **{f"abs_{c}": g[c].abs().mean() for c in cols},
                       **{f"med_{c}": g[c].abs().median() for c in cols}})
rv_out = pd.DataFrame(rv_out); rv_out.to_csv(f"{RES}/qc_excl_R_volumes.csv", index=False)
print("\n== R recon vs GT cine volumes, CineMA (mean / median abs %)")
print(rv_out.round(1).T.to_string())

# --- R vs expert (§12) ---
e = pd.read_csv(f"{RES}/R_vs_expert_per_subject.csv"); e = e[e.segmenter == SEG]
ecols = ["lv_edv_err%", "lv_esv_err%", "lv_ef_err", "rv_edv_err%", "rv_esv_err%", "rv_ef_err"]
eo = []
for tag, d in [("full", e), ("qc", e[~e.id.isin(EXCL)])]:
    for (rh, inp), g in d.groupby(["rhythm", "input"]):
        eo.append({"set": tag, "rhythm": rh, "input": inp, "n": len(g), **{c: g[c].abs().mean() for c in ecols}})
eo = pd.DataFrame(eo); eo.to_csv(f"{RES}/qc_excl_R_vs_expert.csv", index=False)
print("\n== vs expert labels, CineMA (mean abs)")
print(eo.round(1).to_string(index=False))
