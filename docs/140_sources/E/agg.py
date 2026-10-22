import glob, json, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon

rs = sum((json.load(open(p)) for p in sorted(glob.glob(sys.argv[1] + "/res_*.json"))), [])
print("n subjects", len(rs), "frame_check max", max(r["frame_check_maxabs"] for r in rs))
for N in ("12", "60"):
    print(f"\n===== N={N}  (vote arm L; mean over subjects of per-subject mean over 60 targets; [sd over subjects])")
    keys = [k for k, v in rs[0]["N"][N]["per_t"][0].items() if isinstance(v, dict)]
    print(f"{'residual':12s} {'rho':>12s} {'auc10':>12s} {'prho|grad':>12s} {'temporal rho':>13s} {'subj rho(MAE)':>14s} {'subj rho|dEF|':>14s}")
    mae_s = np.array([np.mean([x["mae"] for x in r["N"][N]["per_t"]]) for r in rs])
    def_s = np.array([abs(r["N"][N]["ef_pred"] - r["N"][N]["ef_gt"]) if r["N"][N]["ef_pred"] is not None else np.nan for r in rs])
    for k in keys:
        S = lambda f: np.array([np.nanmean([f(x) for x in r["N"][N]["per_t"]]) for r in rs])
        rho, auc = S(lambda x: x[k]["rho"]), S(lambda x: x[k]["auc10"])
        pr = S(lambda x: x[k].get("prho_grad", np.nan))
        tem = np.array([spearmanr([x[k]["mean"] for x in r["N"][N]["per_t"]],
                                  [x["mae"] for x in r["N"][N]["per_t"]])[0] for r in rs])   # vs WHOLE-volume error
        ms = S(lambda x: x[k]["mean"])
        ok = ~np.isnan(def_s)
        print(f"{k:12s} {rho.mean():6.3f}[{rho.std():.2f}] {auc.mean():6.3f}[{auc.std():.2f}] {np.nanmean(pr):6.3f}[{np.nanstd(pr):.2f}]"
              f" {np.nanmean(tem):8.3f}[{np.nanstd(tem):.2f}] {spearmanr(ms, mae_s)[0]:12.3f} {spearmanr(ms[ok], def_s[ok])[0]:12.3f}")
    print(f"subject |dEF| available n={int((~np.isnan(def_s)).sum())}; mean MAE {mae_s.mean():.4f}")
    base = np.array([np.mean([x["mae"] for x in r["N"][N]["per_t"]]) for r in rs])
    c2 = np.array([np.mean([x["mae_c2"] for x in r["N"][N]["per_t"]]) for r in rs])
    print(f"C2 decode MAE {c2.mean():.4f}  ({(c2 < base).sum()}/{len(rs)} subjects better than vote)")
    for nm in ("slice", "pv"):
        for beta in ("0.25", "0.5", "1.0"):
            s = np.array([np.mean([x[f"step_{nm}_{beta}"] for x in r["N"][N]["per_t"]]) for r in rs])
            print(f"naive step toward {nm:5s} beta={beta:4s}: MAE {s.mean():.4f} vs {base.mean():.4f} "
                  f"({100 * (s.mean() / base.mean() - 1):+.1f}%, {(s < base).sum()}/{len(rs)} better, p={wilcoxon(s, base)[1]:.1e})")
