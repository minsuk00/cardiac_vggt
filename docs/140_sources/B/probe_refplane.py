# Probe: does the error at the reference plane (residual (a)) carry info about error elsewhere?
import glob, sys, numpy as np, nibabel as nib
d = sys.argv[1]
rows = []
for gp in sorted(glob.glob(d + "/*_gt.nii.gz")):
    pp = gp.replace("_gt.nii", "_pred.nii")
    g = np.asarray(nib.load(gp).dataobj, np.float32); p = np.asarray(nib.load(pp).dataobj, np.float32)
    # find z axis = smallest dim
    za = int(np.argmin(g.shape)); g = np.moveaxis(g, za, 0); p = np.moveaxis(p, za, 0)
    nz = np.where(np.abs(g).reshape(g.shape[0], -1).max(1) > 0)[0]
    if len(nz) < 3: continue
    z0, z1 = nz[0], nz[-1] + 1; zm = (z0 + z1) // 2
    H, W = g.shape[1:]; c = slice(H//2-64, H//2+64), slice(W//2-64, W//2+64)
    E = (p - g)[:, c[0], c[1]]
    mae = np.abs(E).mean((1, 2))
    others = [z for z in range(z0, z1) if z != zm]
    em = E[zm].ravel()
    cors = [np.corrcoef(em, E[z].ravel())[0, 1] for z in others]
    adj = [np.corrcoef(em, E[z].ravel())[0, 1] for z in (zm-1, zm+1) if z0 <= z < z1]
    rows.append((mae[zm], mae[others].mean(), np.nanmean(cors), np.nanmean(adj)))
r = np.array(rows)
print("n", len(r))
print("MAE ref plane mean %.4f | other planes mean %.4f | ratio %.2f" % (r[:,0].mean(), r[:,1].mean(), r[:,0].mean()/r[:,1].mean()))
print("between-subject Pearson(ref-plane MAE, other-plane MAE) %.3f" % np.corrcoef(r[:,0], r[:,1])[0,1])
print("within-subject pixel corr of error map: ref vs adjacent planes %.3f, ref vs all other planes %.3f" % (np.nanmean(r[:,3]), np.nanmean(r[:,2])))
