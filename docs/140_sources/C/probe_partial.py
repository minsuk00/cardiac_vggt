"""GT-free residual vs true error on saved vote volumes (no model, CPU only).
Per (bundle, target t, arm in m12/m60), heart ROI (mask_heart_pad10 & content), NON-reference planes:
  E      = |V - GT_t|                         true error
  r_mean = |V - mean_f I_f|                   (b) residual vs every frame (raw mix)
  r_nn   = min_f |V - I_f|  per pixel          (b/c) nearest-frame residual (pixelwise)
  r_pl   = |V - I_f*|, f* = plane-best frame   (c) best-matching-frame residual (plane level)
  M      = std_f I_f                          control: motion map, needs no V
  r_dec  = |V - V_C2|                          (e) vote vs decode (same targets)
Reference plane: r_a = |V - I_ref| vs E there; plus |I_ref - GT| (breathing on the reference itself).
Reports Spearman per volume (mean over volumes) and plane-level Spearman (per-plane mean residual vs error).
"""
import glob, json, os, sys
import numpy as np, nibabel as nib
from scipy.stats import spearmanr

ROOT = "/home/minsukc/vggt-latent-fusion"
VE = f"{ROOT}/temp/owned1/vote_eval"
ARM = sys.argv[1] if len(sys.argv) > 1 else "R"
TSTEP = int(sys.argv[2]) if len(sys.argv) > 2 else 6
F = 60
ld = lambda p: np.transpose(np.asarray(nib.load(p).dataobj, dtype=np.float32), (2, 1, 0))
allsd = sorted(d for d in glob.glob(f"{ROOT}/scratch/interp/eval60/*_*60/out/*") if os.path.exists(f"{d}/manifest.json"))
res = {}
def add(k, v): res.setdefault(k, []).append(v)
for sidx, sd in enumerate(allsd):
    if sidx % 2:
        continue
    ds = sd.split("/")[-3]
    man = json.load(open(f"{sd}/manifest.json")); D, ref = int(man["D"]), int(man["scatter"]["ref_plane"])
    rng = np.random.default_rng(int(man["seed"]))
    win12 = rng.integers(0, F - 12 + 1, size=D)[:, None] + np.arange(12)[None]
    B = np.stack([ld(f"{sd}/breath/stack_t{t:02d}.nii.gz") for t in range(F)])      # (F, D, H, W)
    roi = ld(f"{sd}/mask_heart_pad10.nii.gz") > 0.5
    content = ld(f"{sd}/mask.nii.gz") > 0.5
    m = roi & content
    nonref = np.ones(D, bool); nonref[ref] = False
    for t in range(0, F, TSTEP):
        G = ld(f"{sd}/gt/gt_t{t:02d}.nii.gz")
        for n in (12, 60):
            p = f"{VE}/{ARM}/ef_in/{ds}__s{sidx:03d}__m{n}__t{t:02d}_0000.nii.gz"
            pc = f"{VE}/C2_seqbase_s30000/ef_in/{ds}__s{sidx:03d}__m{n}__t{t:02d}_0000.nii.gz"
            if not os.path.exists(p):
                continue
            V = ld(p)
            win = win12 if n == 12 else np.tile(np.arange(F), (D, 1))
            Iw = B[win, np.arange(D)[:, None]]                       # (D, n, H, W)
            Iw = np.moveaxis(Iw, 1, 0)                                # (n, D, H, W)
            E = np.abs(V - G)
            r_mean = np.abs(V - Iw.mean(0)); r_nn = np.abs(V[None] - Iw).min(0); M = Iw.std(0)
            # plane-level best frame (min heart-MSE in that plane)
            r_pl = np.empty_like(V)
            for z in range(D):
                mz = m[z]
                if not mz.any():
                    r_pl[z] = 0; continue
                f = ((Iw[:, z][:, mz] - V[z][mz]) ** 2).mean(1).argmin()
                r_pl[z] = np.abs(V[z] - Iw[f, z])
            maps = dict(r_mean=r_mean, r_nn=r_nn, r_pl=r_pl, M=M)
            if os.path.exists(pc):
                maps["r_dec"] = np.abs(V - ld(pc))
            mm = m & nonref[:, None, None]
            e = E[mm]
            add(f"m{n}/E_mean", float(e.mean()))
            for k, r in maps.items():
                add(f"m{n}/rho_vox/{k}", spearmanr(r[mm], e).correlation)
                # partial Spearman of r vs E controlling for the V-free motion map M
                if k != "M":
                    c = spearmanr(np.stack([r[mm], e, M[mm]], 1)).correlation
                    rre, rrm, rem = c[0, 1], c[0, 2], c[1, 2]
                    add(f"m{n}/partial_given_M/{k}", (rre - rrm * rem) / np.sqrt((1 - rrm ** 2) * (1 - rem ** 2)))
                # top-10% error voxels: fraction captured by top-10% residual voxels
                q = e >= np.quantile(e, 0.9); qr = r[mm] >= np.quantile(r[mm], 0.9)
                add(f"m{n}/top10_overlap/{k}", float((q & qr).sum() / q.sum()))
                pz = [z for z in range(D) if nonref[z] and m[z].sum() > 50]
                if len(pz) >= 4:
                    add(f"m{n}/rho_plane/{k}", spearmanr([r[z][m[z]].mean() for z in pz], [E[z][m[z]].mean() for z in pz]).correlation)
            mr = m[ref]
            add(f"m{n}/ref/E", float(E[ref][mr].mean()))
            add(f"m{n}/ref/r_a", float(np.abs(V[ref] - B[t, ref])[mr].mean()))
            add(f"m{n}/ref/Iref_vs_GT", float(np.abs(B[t, ref] - G[ref])[mr].mean()))
            add(f"m{n}/ref/rho_vox_r_a", spearmanr(np.abs(V[ref] - B[t, ref])[mr], E[ref][mr]).correlation)
            # does ref-plane residual predict whole-volume (non-ref) error across volumes? (collected, correlated below)
            add(f"m{n}/pair/r_a_mean", float(np.abs(V[ref] - B[t, ref])[mr].mean()))
            add(f"m{n}/pair/E_nonref", float(e.mean()))
    print(sidx, ds, flush=True)
out = {k: (float(np.nanmean(v)), len(v)) for k, v in res.items() if not k.startswith(tuple(f"m{n}/pair" for n in (12, 60)))}
for n in (12, 60):
    a, b = res.get(f"m{n}/pair/r_a_mean"), res.get(f"m{n}/pair/E_nonref")
    if a:
        out[f"m{n}/across_volumes_rho(ref r_a, nonref E)"] = (spearmanr(a, b).correlation, len(a))
for k in sorted(out):
    print(f"{k:45s} {out[k][0]:.4f}  n={out[k][1]}")
json.dump(out, open(os.path.join(os.path.dirname(__file__), f"probe_partial_{ARM}.json"), "w"), indent=1)
