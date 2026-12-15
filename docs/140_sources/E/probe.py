"""ENS residual probe on SAVED vote_full outputs (docs/138 L arm + C2 decode), CPU only.
For each (subject, target t, N): true error E=|P-G| vs GT-free candidate residuals, voxelwise in M = heart-ROI & content.
usage: python probe.py <n_per_cohort> <cohorts comma> <out.json>
"""
import glob, json, os, sys
import numpy as np, nibabel as nib
from scipy.stats import spearmanr, rankdata
from scipy.ndimage import sobel

R = "/home/minsukc/vggt-latent-fusion/temp/owned1"
BUN = f"{R}/eval60_full"
F = 60
NPREV = {60: 24, 12: 6, 24: 12}


def ld(p):
    return np.asarray(nib.load(p).dataobj, dtype=np.float32)


def auroc(score, pos):
    r = rankdata(score); n1 = pos.sum(); n0 = len(pos) - n1
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def nested(c, n):
    s = np.clip(np.asarray(c) - n // 2, 0, F - n)
    return s[..., None] + np.arange(n)


def ref_window(f, n):
    s = int(np.clip(f - n // 2, 0, F - n)); return s + np.arange(n)


def efin(arm_dir, cohort, sidx, arm, t):
    g = glob.glob(f"{R}/vote_full/{arm_dir}/tasks/{cohort}_p*/ef_in/{cohort}__s{sidx:03d}__{arm}__t{t:02d}_0000.nii.gz")
    assert len(g) == 1, (arm_dir, cohort, sidx, arm, t, g)
    return ld(g[0])


def subj_ef(arm_dir, cohort, subj, arm):
    for p in glob.glob(f"{R}/vote_full/{arm_dir}/tasks/{cohort}_p*/ef/rows.json"):
        for r in json.load(open(p)):
            if r["subject"] == subj:
                return r["arms"][arm]["ef"], r["arms"]["gt"]["ef"]
    return None, None


def run_subject(cohort, subj, sidx, NS=(12, 60)):
    sd = f"{BUN}/{cohort}/out/{subj}"
    man = json.load(open(f"{sd}/manifest.json"))
    D = int(man["D"]); ref = int(man["scatter"]["ref_plane"])
    centre = np.random.default_rng(int(man["seed"])).integers(0, F, size=D)
    roi = ld(f"{sd}/mask_heart_pad10.nii.gz") > 0.5
    M = roi & (ld(f"{sd}/mask.nii.gz") > 0.5)
    xs, ys = np.where(M.any(2)); bb = (slice(xs.min(), xs.max() + 1), slice(ys.min(), ys.max() + 1), slice(None))
    M = M[bb]
    B = np.stack([ld(f"{sd}/breath/stack_t{f:02d}.nii.gz")[bb] for f in range(F)])   # (F,x,y,D) test-time inputs
    G = np.stack([ld(f"{sd}/gt/gt_t{t:02d}.nii.gz")[bb] for t in range(F)])
    # sanity: saved 'frame' arm ref plane at t == breath frame t at ref plane (grid + intensity scale check)
    fr = efin("L", cohort, sidx, "frame", 7)[bb]
    chk = float(np.abs(fr[..., ref] - B[7][..., ref] * roi[bb][..., ref]).max())
    out = {"cohort": cohort, "subject": subj, "D": D, "ref": ref, "nvox": int(M.sum()), "frame_check_maxabs": chk, "N": {}}
    for N in NS:
        P = np.stack([efin("L", cohort, sidx, f"m{N}", t)[bb] for t in range(F)])
        Pp = np.stack([efin("L", cohort, sidx, f"m{NPREV[N]}", t)[bb] for t in range(F)])
        C2 = np.stack([efin("C2", cohort, sidx, f"m{N}", t)[bb] for t in range(F)])
        win = nested(centre, N)
        per_t = []
        for t in range(F):
            p, g = P[t], G[t] * roi[bb]
            E = np.abs(p - g)
            res = {k: np.zeros_like(p) for k in ("b_mean", "b_pvmin", "b_slice", "grad", "intens")}
            sig_slice = np.zeros_like(p); sig_pv = np.zeros_like(p)   # signed GT-free "projection" targets
            for z in range(D):
                W = ref_window(t, N) if z == ref else win[z]
                Bz = B[W][..., z] * roi[bb][None, ..., z]
                d = np.abs(p[None, ..., z] - Bz)   # (N,x,y)
                res["b_mean"][..., z] = d.mean(0)
                res["b_pvmin"][..., z] = d.min(0)
                sig_pv[..., z] = np.take_along_axis(Bz, d.argmin(0)[None], 0)[0]
                mz = M[..., z]
                if mz.any():
                    j = np.argmin(d[:, mz].mean(1))
                    res["b_slice"][..., z] = d[j]; sig_slice[..., z] = Bz[j]
                else:
                    sig_slice[..., z] = p[..., z]
                res["grad"][..., z] = np.hypot(sobel(p[..., z], 0), sobel(p[..., z], 1))
            res["intens"] = p
            res["d_bootN"] = np.abs(p - Pp[t])
            res["e_c2vote"] = np.abs(p - C2[t])
            e = E[M]; top = e >= np.quantile(e, 0.9)
            row = {"mae": float(e.mean()), "mae_c2": float(np.abs(C2[t] - g)[M].mean())}
            # naive no-training "corrector" = residual-minimising step toward the best-matching real frame (TTOP analogue)
            for nm, tgt in (("slice", sig_slice), ("pv", sig_pv)):
                for beta in (0.25, 0.5, 1.0):
                    row[f"step_{nm}_{beta}"] = float(np.abs(p + beta * (tgt - p) - g)[M].mean())
            gr = res["grad"][M]
            rg = rankdata(gr); re_ = rankdata(e)
            for k, v in res.items():
                x = v[M]
                rho = spearmanr(x, e)[0]
                # rank partial correlation of residual with error given the gradient control
                rx = rankdata(x)
                rxe, rxg, reg = np.corrcoef(rx, re_)[0, 1], np.corrcoef(rx, rg)[0, 1], np.corrcoef(re_, rg)[0, 1]
                part = (rxe - rxg * reg) / np.sqrt(max(1e-12, (1 - rxg ** 2) * (1 - reg ** 2)))
                row[k] = {"rho": float(rho), "auc10": float(auroc(x, top)), "prho_grad": float(part), "mean": float(x.mean())}
            # (a) reference-plane residual: exact (target frame) but one plane
            mr = M[..., ref]
            ra = np.abs(p[..., ref] - B[t][..., ref] * roi[bb][..., ref])[mr]
            er = E[..., ref][mr]
            row["a_ref_plane"] = {"rho": float(spearmanr(ra, er)[0]), "auc10": float(auroc(ra, er >= np.quantile(er, .9))),
                                  "mean": float(ra.mean()), "err_refplane": float(er.mean())}
            per_t.append(row)
        efp, efg = subj_ef("L", cohort, subj, f"m{N}")
        out["N"][N] = {"per_t": per_t, "ef_pred": efp, "ef_gt": efg}
    return out


if __name__ == "__main__":
    k = int(sys.argv[1]); cohorts = sys.argv[2].split(","); op = sys.argv[3]
    res = json.load(open(op)) if os.path.exists(op) else []
    done = {(r["cohort"], r["subject"]) for r in res}
    for c in cohorts:
        subs = sorted(os.listdir(f"{BUN}/{c}/out"))
        for s in subs[::max(1, len(subs) // k)][:k]:
            if (c, s) in done:
                continue
            r = run_subject(c, s, subs.index(s)); res.append(r)
            json.dump(res, open(op, "w"))
            n60 = r["N"][60]["per_t"]
            print(c, s, "chk", r["frame_check_maxabs"], {kk: round(np.mean([x[kk]["rho"] for x in n60]), 3)
                  for kk in n60[0] if isinstance(n60[0][kk], dict)}, flush=True)
