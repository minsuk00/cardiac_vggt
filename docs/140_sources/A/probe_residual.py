"""CPU probe: do GT-free residuals of the saved vote volume (R) correlate spatially with its true error?

Residuals (all computable at test time from images + z + the model's own outputs; Delta=0 approximation for frames):
  r_min  = min_i |V(x) - I_i(x)|   over the frames of x's plane in the N-window ("is V explained by ANY real frame")
  r_rms  = sqrt(mean_i (I_i(x) - V(x))^2)   (equal-weight dispersion around V; mixes motion)
  r_dec  = |V_R - V_C2|   (decode-vs-vote)
  r_ref  = |V - I_ref| on the reference plane only (exact error proxy there)
Control: g = |grad V| (edge magnitude, error-agnostic).
Metric per volume over heart-ROI & content voxels: Spearman(r, E), AUROC(r -> E > p90(E)), partial Spearman given g.
"""
import json, os, sys
import numpy as np, nibabel as nib
from scipy.stats import spearmanr, rankdata

ROOT = "/home/minsukc/vggt-latent-fusion/temp/owned1"
F = 60


def nested(c, n):
    s = np.clip(np.asarray(c) - n // 2, 0, F - n)
    return s[..., None] + np.arange(n)


def ref_window(f_ref, n):
    s = int(np.clip(f_ref - n // 2, 0, F - n))
    return s + np.arange(n)


def ld(p):
    return np.asarray(nib.load(p).dataobj, dtype=np.float32)


def auroc(score, lab):
    r = rankdata(score); n1 = lab.sum(); n0 = lab.size - n1
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def partial(a, b, c):
    ra, rb, rc = (rankdata(x) for x in (a, b, c))
    def res(y):
        A = np.c_[rc, np.ones_like(rc)]
        return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return np.corrcoef(res(ra), res(rb))[0, 1]


def main(cohorts, n_subj, targets, ns):
    out = []
    for coh in cohorts:
        subs = sorted(os.listdir(f"{ROOT}/eval60_full/{coh}/out"))
        for sidx, subj in enumerate(subs[: n_subj * 3]):
            task = f"{coh}_p{sidx % 3}"
            efd = f"{ROOT}/vote_full/R/tasks/{task}/ef_in"
            efc = f"{ROOT}/vote_full/C2/tasks/{task}/ef_in"
            if not os.path.exists(f"{efd}/{coh}__s{sidx:03d}__m60__t00_0000.nii.gz"):
                continue
            sd = f"{ROOT}/eval60_full/{coh}/out/{subj}"
            man = json.load(open(f"{sd}/manifest.json")); D = int(man["D"]); ref = int(man["scatter"]["ref_plane"])
            roi = (ld(f"{sd}/mask_heart_pad10.nii.gz") > 0.5) & (ld(f"{sd}/mask.nii.gz") > 0.5)
            stacks = np.stack([ld(f"{sd}/breath/stack_t{f:02d}.nii.gz") for f in range(F)])  # (F,X,Y,Z)
            centre = np.random.default_rng(int(man["seed"])).integers(0, F, size=D)
            for t in targets:
                gt = ld(f"{efd}/{coh}__s{sidx:03d}__gt__t{t:02d}_0000.nii.gz")
                # sanity: saved one-frame arm == the breath stack frames (proves on-disk frames = model inputs)
                if t == targets[0]:
                    fr = nested(centre, 1)[:, 0].copy(); fr[ref] = t
                    fv = ld(f"{efd}/{coh}__s{sidx:03d}__frame__t{t:02d}_0000.nii.gz")
                    rec = np.stack([stacks[fr[z], :, :, z] for z in range(D)], -1) * roi
                    chk = float(np.abs(np.clip(rec, 0, None) - fv)[roi].max())
                for n in ns:
                    V = ld(f"{efd}/{coh}__s{sidx:03d}__m{n}__t{t:02d}_0000.nii.gz")
                    V2 = ld(f"{efc}/{coh}__s{sidx:03d}__m{n}__t{t:02d}_0000.nii.gz")
                    win = nested(centre, n); win[ref] = ref_window(t, n)
                    fr_ = np.stack([stacks[win[z], :, :, z] for z in range(D)], -1)  # (n,X,Y,Z)
                    d = np.abs(fr_ - V[None])
                    r_min = d.min(0); r_rms = np.sqrt((d ** 2).mean(0)); r_dec = np.abs(V - V2)
                    gx, gy = np.gradient(V, axis=(0, 1)); g = np.hypot(gx, gy)
                    E = np.abs(V - gt)
                    m = roi; e = E[m]; lab = e > np.percentile(e, 90)
                    row = dict(coh=coh, subj=subj, t=t, n=n, chk=chk, D=D,
                               psnr_R=float(-10 * np.log10(np.mean(e ** 2) + 1e-12)),
                               err_C2=float(np.abs(V2 - gt)[m].mean()), err_R=float(e.mean()))
                    for k, r in dict(min=r_min, rms=r_rms, dec=r_dec, grad=g).items():
                        x = r[m]
                        row[f"sp_{k}"] = float(spearmanr(x, e)[0]); row[f"auc_{k}"] = float(auroc(x, lab))
                        if k != "grad":
                            row[f"psp_{k}"] = float(partial(x, e, g[m]))
                    mr = roi[:, :, ref]
                    row["sp_ref_plane_min"] = float(spearmanr(r_min[:, :, ref][mr], E[:, :, ref][mr])[0])
                    out.append(row)
                    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return out


if __name__ == "__main__":
    cohorts = ["acdc_af60", "cmrx2023_hrv60", "cmrx2024_af60", "cmrx2025_hrv60", "mnms_af60"]
    rows = main(cohorts, n_subj=2, targets=[0, 15, 30, 45], ns=[12, 60])
    json.dump(rows, open(os.path.join(os.path.dirname(__file__), "probe_rows.json"), "w"), indent=1)
