"""Pointwise 'corrector' proxy (CPU, no GPU): regress signed error G-P from per-voxel features, leave-one-subject-out.
A = predictor-only feats (P, |grad P|, plane distance to ref); B = A + GT-free residual feats vs acquired frames.
usage: python probe2.py <subject-list json from probe.py results dir> <out.npz>
"""
import glob, json, sys
import numpy as np
from scipy.ndimage import sobel
sys.path.insert(0, sys.argv[3]) if len(sys.argv) > 3 else None
from probe import ld, efin, nested, ref_window, BUN, F   # noqa

TS = list(range(0, 60, 6))   # 10 targets per subject


def feats(cohort, subj, sidx, N):
    sd = f"{BUN}/{cohort}/out/{subj}"
    man = json.load(open(f"{sd}/manifest.json"))
    D = int(man["D"]); ref = int(man["scatter"]["ref_plane"])
    centre = np.random.default_rng(int(man["seed"])).integers(0, F, size=D)
    roi = ld(f"{sd}/mask_heart_pad10.nii.gz") > 0.5
    M = roi & (ld(f"{sd}/mask.nii.gz") > 0.5)
    xs, ys = np.where(M.any(2)); bb = (slice(xs.min(), xs.max() + 1), slice(ys.min(), ys.max() + 1), slice(None))
    M = M[bb]; roi = roi[bb]
    B = np.stack([ld(f"{sd}/breath/stack_t{f:02d}.nii.gz")[bb] for f in range(F)]) * roi[None]
    win = nested(centre, N)
    X, Y, P0 = [], [], []
    for t in TS:
        p = efin("L", cohort, sidx, f"m{N}", t)[bb]
        g = ld(f"{sd}/gt/gt_t{t:02d}.nii.gz")[bb] * roi
        f = np.zeros((9,) + p.shape, np.float32)
        for z in range(D):
            W = ref_window(t, N) if z == ref else win[z]
            Bz = B[W][..., z]; d = Bz - p[None, ..., z]
            mz = M[..., z]
            j = np.argmin(np.abs(d[:, mz]).mean(1)) if mz.any() else 0
            f[0, ..., z] = p[..., z]
            f[1, ..., z] = np.hypot(sobel(p[..., z], 0), sobel(p[..., z], 1))
            f[2, ..., z] = abs(z - ref) / D
            f[3, ..., z] = d[j]                                         # signed residual vs best-matching frame
            f[4, ..., z] = d.mean(0)                                    # signed residual vs mean of window
            f[5, ..., z] = np.take_along_axis(d, np.abs(d).argmin(0)[None], 0)[0]   # per-voxel nearest
            f[6, ..., z] = np.abs(d).mean(0)
            f[7, ..., z] = d.std(0)
            f[8, ..., z] = (z == ref) * (B[t][..., z] - p[..., z])     # exact ref-plane residual
        X.append(f[:, M].T); Y.append((g - p)[M]); P0.append(p[M])
    return np.concatenate(X), np.concatenate(Y)


def design(X, cols):
    Z = X[:, cols]
    q = [Z, Z ** 2] + [Z[:, [i]] * Z[:, i + 1:] for i in range(Z.shape[1] - 1)]
    return np.concatenate(q + [np.ones((len(Z), 1), np.float32)], 1)


if __name__ == "__main__":
    rs = sum((json.load(open(p)) for p in sorted(glob.glob(sys.argv[1] + "/res_*.json"))), [])
    out = {}
    for N in (12, 60):
        data = []
        for r in rs:
            subs = sorted(__import__("os").listdir(f"{BUN}/{r['cohort']}/out"))
            data.append(feats(r["cohort"], r["subject"], subs.index(r["subject"]), N))
            print(N, r["subject"], flush=True)
        sets = {"A_pred_only": [0, 1, 2], "B_+residuals": list(range(9)), "C_+bestframe_only": [0, 1, 2, 3, 6]}
        res = {k: [] for k in sets}; base = []
        gram = {k: [] for k in sets}
        for d in data:
            for k, cols in sets.items():
                Xd = design(d[0][::5], cols).astype(np.float64)
                gram[k].append((Xd.T @ Xd, Xd.T @ d[1][::5].astype(np.float64)))
        for i in range(len(data)):
            Xte, Yte = data[i]
            base.append(np.abs(Yte).mean())
            for k, cols in sets.items():
                A = sum(g[0] for j, g in enumerate(gram[k]) if j != i)
                b = sum(g[1] for j, g in enumerate(gram[k]) if j != i)
                w = np.linalg.solve(A + 1e-3 * np.eye(A.shape[0]), b)
                res[k].append(np.abs(Yte - design(Xte, cols) @ w).mean())
        base = np.array(base)
        print(f"\nN={N}: base MAE (heart ROI, 10 targets/subj) {base.mean():.4f}, n={len(base)} subjects (LOSO)")
        for k in sets:
            v = np.array(res[k])
            print(f"  {k:20s} MAE {v.mean():.4f}  ({100 * (v.mean() / base.mean() - 1):+.1f}%; {(v < base).sum()}/{len(v)} subj better)")
        out[N] = {"base": base.tolist(), **{k: list(map(float, v)) for k, v in res.items()}}
    json.dump(out, open(sys.argv[2], "w"))
