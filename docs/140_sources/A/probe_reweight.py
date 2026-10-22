"""No-training probe: is the per-frame residual ACTIONABLE?  Hand-written residual-conditioned reweighting
(classical robust-SVR / IRLS step, Delta = 0 frames) started from the saved vote volume V_R:

  e_i(x)  = gaussian_blur(|I_i - V_k|^2, s=2px)         per frame of x's plane (GT-free)
  w_i(x)  = exp(-e_i / tau)                             (per-plane, per-pixel)
  V_{k+1} = (1-beta) V_k + beta * sum_i w_i I_i / sum_i w_i     (real pixels only)

Reports heart-ROI MAE / PSNR vs GT for k = 0..K, several (tau, beta). Reference plane is kept at V_R (it holds the
target frame). Not tuned on held-out data: a grid, reported in full.
"""
import json, os
import numpy as np, nibabel as nib
from scipy.ndimage import gaussian_filter
from probe_residual import ROOT, F, nested, ref_window, ld

TAUS = [0.002, 0.005, 0.02]
BETAS = [0.3, 1.0]
K = 5


def run(cohorts, n_subj, targets, ns):
    rows = []
    for coh in cohorts:
        subs = sorted(os.listdir(f"{ROOT}/eval60_full/{coh}/out"))
        for sidx, subj in enumerate(subs[: n_subj * 3]):
            task = f"{coh}_p{sidx % 3}"
            efd = f"{ROOT}/vote_full/R/tasks/{task}/ef_in"
            sd = f"{ROOT}/eval60_full/{coh}/out/{subj}"
            man = json.load(open(f"{sd}/manifest.json")); D = int(man["D"]); ref = int(man["scatter"]["ref_plane"])
            roi = (ld(f"{sd}/mask_heart_pad10.nii.gz") > 0.5) & (ld(f"{sd}/mask.nii.gz") > 0.5)
            stacks = np.stack([ld(f"{sd}/breath/stack_t{f:02d}.nii.gz") for f in range(F)]) * roi[None]
            centre = np.random.default_rng(int(man["seed"])).integers(0, F, size=D)
            for t in targets:
                gt = ld(f"{efd}/{coh}__s{sidx:03d}__gt__t{t:02d}_0000.nii.gz")
                for n in ns:
                    V0 = ld(f"{efd}/{coh}__s{sidx:03d}__m{n}__t{t:02d}_0000.nii.gz")
                    win = nested(centre, n); win[ref] = ref_window(t, n)
                    fr = np.stack([stacks[win[z], :, :, z] for z in range(D)], -1)  # (n,X,Y,Z)
                    mae = lambda V: float(np.abs(V - gt)[roi].mean())
                    row = dict(coh=coh, subj=subj, t=t, n=n, mae0=mae(V0))
                    for tau in TAUS:
                        for beta in BETAS:
                            V = V0.copy(); traj = []
                            for k in range(K):
                                e = gaussian_filter((fr - V[None]) ** 2, sigma=(0, 2, 2, 0))
                                lw = -e / tau; lw -= lw.max(0, keepdims=True); w = np.exp(lw)
                                Vn = (w * fr).sum(0) / w.sum(0)
                                Vn[:, :, ref] = V0[:, :, ref]
                                V = (1 - beta) * V + beta * Vn
                                traj.append(mae(V))
                            row[f"tau{tau}_b{beta}"] = traj
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    cohorts = ["acdc_af60", "cmrx2023_hrv60", "cmrx2024_af60", "cmrx2025_hrv60", "mnms_af60"]
    rows = run(cohorts, n_subj=2, targets=[0, 15, 30, 45], ns=[12, 60])
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reweight_rows.json"), "w"))
