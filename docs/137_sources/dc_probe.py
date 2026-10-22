"""Label-free forward data-consistency probe (CPU, existing dumps).
For each af60/hrv60 bundle: the 12 output volumes V_t (latent fusion trunkall; writer) must explain every
acquired frame I_k (breath stack, plane z): e(z,k) = min_t mean_roi (V_t[z] - I_k[z])^2.
Also the reference check: r_t = mean_roi (V_t[ref] - I_t[ref])^2 (reference frame = breath frame t at ref plane).
Question: does the label-free residual rank the TRUE error (vs GT) across bundles / planes?"""
import glob, os, json, sys
import numpy as np, nibabel as nib
from scipy.stats import spearmanr

R = "/home/minsukc/vggt-latent-fusion"
E = R + "/temp/owned1/e2/af60seq_final/ef_in"
W = "/home/minsukc/vggt-writer/scratch/writer/ef_final/in"
ld = lambda p: np.asarray(nib.load(p).dataobj, dtype=np.float32)
sdirs = sorted(d for d in glob.glob(R + "/scratch/interp/eval60/*_*60/out/*") if os.path.exists(d + "/manifest.json"))

WG = {}
for p in glob.glob(W + "/shard*/*__gt__*.nii.gz"):
    v = ld(p); WG[(v.shape, round(float(v.astype(np.float64).sum()), 1))] = p

out = []
for sidx, sd in enumerate(sdirs):
    ds, subj = sd.split("/")[-3], sd.split("/")[-1]
    man = json.load(open(sd + "/manifest.json")); D = int(man["D"]); ref = int(man["scatter"]["ref_plane"])
    roi = (ld(sd + "/mask_heart_pad10.nii.gz") > 0.5) & (ld(sd + "/mask.nii.gz") > 0.5)
    frames = np.stack([ld(f"{sd}/breath/stack_t{k:02d}.nii.gz") for k in range(60)])      # (60,X,Y,Z)
    arms = {"trunk": [], "writer": [], "gt": []}
    for ii in range(12):
        g = f"{E}/{ds}__s{sidx:03d}__gt__t{ii:02d}_0000.nii.gz"
        gv = ld(g); arms["gt"].append(gv)
        arms["trunk"].append(ld(g.replace("__gt__", "__trunkall__")))
        q = WG.get((gv.shape, round(float(gv.astype(np.float64).sum()), 1)))
        arms["writer"].append(ld(q.replace("__gt__", "__sel_writer__")) if q else None)
    if any(v is None for v in arms["writer"]):
        arms.pop("writer")
    rec = {"ds": ds, "subj": subj}
    for arm, vs in arms.items():
        V = np.stack(vs)                                                              # (12,X,Y,Z)
        pz_err, pz_dc = [], []
        for z in range(D):
            m = roi[..., z]
            if m.sum() < 50: continue
            v = V[:, m, z]; f = frames[:, m, z]                                       # (12,P), (60,P)
            d = ((v[:, None] - f[None]) ** 2).mean(-1)                                # (12,60)
            pz_dc.append(d.min(0).mean())
            pz_err.append(((v - np.stack(arms["gt"])[:, m, z]) ** 2).mean())
        mref = roi[..., ref]
        rres = np.mean([((V[ii][mref, ref] - frames[5 * ii][mref, ref]) ** 2).mean() for ii in range(12)])
        rec[arm] = dict(err=float(np.mean(pz_err)), dc=float(np.mean(pz_dc)), ref=float(rres),
                        pz_err=[float(x) for x in pz_err], pz_dc=[float(x) for x in pz_dc])
    out.append(rec)
    print(sidx, ds, subj, {a: (round(rec[a]["err"], 5), round(rec[a]["dc"], 5)) for a in arms}, flush=True)

json.dump(out, open(os.path.dirname(__file__) + "/dc_probe.json", "w"))
for arm in ["trunk", "writer"]:
    rs = [r for r in out if arm in r]
    e = np.array([r[arm]["err"] for r in rs]); dc = np.array([r[arm]["dc"] for r in rs])
    dg = np.array([r["gt"]["dc"] for r in rs]); rf = np.array([r[arm]["ref"] for r in rs])
    print(arm, "n", len(rs), "bundle spearman(dc, err)", spearmanr(dc, e)[0].round(3),
          "spearman(dc-dc_gt, err)", spearmanr(dc - dg, e)[0].round(3), "spearman(ref, err)", spearmanr(rf, e)[0].round(3))
    pe = np.concatenate([r[arm]["pz_err"] for r in rs]); pd = np.concatenate([r[arm]["pz_dc"] for r in rs])
    pg = np.concatenate([r["gt"]["pz_dc"] for r in rs])
    print(arm, "plane-level n", len(pe), "spearman(dc, err)", spearmanr(pd, pe)[0].round(3),
          "excess dc>gt frac", float((pd > pg).mean()), "mean dc/dc_gt", float((pd / pg).mean()))
    # rank of ACDC_patient106 by dc and by err
    for i, r in enumerate(rs):
        if "106" in r["subj"]:
            print("  ", r["ds"], r["subj"], "err rank", int((e > e[i]).sum()) + 1, "dc rank", int((dc > dc[i]).sum()) + 1, "/", len(rs))
