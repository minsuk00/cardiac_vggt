"""Fixed GT-free blends of vote R and decode C2: global alpha*C2+(1-alpha)*R. L1 in GT FOV, relative to R."""
import glob, os, sys
import numpy as np, nibabel as nib
ROOT = "/home/minsukc/vggt-latent-fusion/temp/owned1/vote_full"
task, Ns, nt = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
A = [0, .25, .5, .75, 1]
for N in Ns:
    out = []
    for g in sorted(glob.glob(f"{ROOT}/R/tasks/{task}/ef_in/*__gt__t*_0000.nii.gz"))[: nt * 60][::5]:
        r = g.replace("__gt__", f"__m{N}__"); c = r.replace("/R/", "/C2/")
        G, R, C = (nib.load(p).get_fdata().astype(np.float32) for p in (g, r, c))
        m = G > 0
        out.append([np.abs(a * C + (1 - a) * R - G)[m].mean() for a in A])
    o = np.array(out); o = o / o[:, :1]
    print(task, f"N={N}", dict(zip(A, o.mean(0).round(3))), flush=True)
