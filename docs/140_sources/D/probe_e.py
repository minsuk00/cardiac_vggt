"""Residual (e): does |V_C2 - V_R| localise |V_R - GT|? Saved ef_in NIfTIs (vote_full), CPU only.
Per (subject, target): Spearman over voxels inside GT FOV, and error captured by the top-10% residual voxels."""
import glob, os, sys
import numpy as np, nibabel as nib
from scipy.stats import spearmanr

ROOT = "/home/minsukc/vggt-latent-fusion/temp/owned1/vote_full"
task, Ns, nt = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
for N in Ns:
    rows = []
    for g in sorted(glob.glob(f"{ROOT}/R/tasks/{task}/ef_in/*__gt__t*_0000.nii.gz"))[: nt * 60][::5]:
        r = g.replace("__gt__", f"__m{N}__")
        c = r.replace("/R/", "/C2/")
        if not (os.path.exists(r) and os.path.exists(c)):
            continue
        G, R, C = (nib.load(p).get_fdata().astype(np.float32) for p in (g, r, c))
        m = G > 0                       # FOV of the saved GT (seg input); just a domain, not a heart mask
        err, res = np.abs(R - G)[m], np.abs(C - R)[m]
        rho = spearmanr(res, err).correlation
        top = res >= np.quantile(res, 0.9)
        edge = np.sqrt(sum(x ** 2 for x in np.gradient(R)))[m]   # control: R's own gradient magnitude (no GT)
        etop = edge >= np.quantile(edge, 0.9)
        rows.append((rho, err[top].sum() / err.sum(), np.abs(C - G)[m].mean() / err.mean(),
                     spearmanr(edge, err).correlation, err[etop].sum() / err.sum()))
    a = np.array(rows)
    print(task, f"N={N}", "n", len(a), "spearman", a[:, 0].mean().round(3), "err_in_top10%res", a[:, 1].mean().round(3),
          "L1(C2)/L1(R)", a[:, 2].mean().round(3), "| edge-control spearman", a[:, 3].mean().round(3),
          "err_in_top10%edge", a[:, 4].mean().round(3), flush=True)
