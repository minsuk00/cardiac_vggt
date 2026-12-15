import json, sys, numpy as np
d = "/tmp/claude-114459240/-home-minsukc-vggt/43e44394-a450-4b8d-b429-d986a6077fe5/scratchpad/ens_debate/A/"
rows = [json.loads(l) for l in open(d + "probe.log") if l.startswith("{")]
print("probe rows", len(rows), "subjects", len({r['subj'] for r in rows}), "chk max", max(r['chk'] for r in rows))
for n in (12, 60):
    rr = [r for r in rows if r["n"] == n]
    print(f"N={n} (volumes {len(rr)}): median [IQR]")
    for k in ["sp_min", "psp_min", "auc_min", "sp_rms", "psp_rms", "auc_rms", "sp_dec", "psp_dec", "auc_dec",
              "sp_grad", "auc_grad", "sp_ref_plane_min"]:
        x = np.array([r[k] for r in rr], float); x = x[np.isfinite(x)]
        print(f"  {k:18s} {np.median(x):.3f} [{np.percentile(x,25):.3f}, {np.percentile(x,75):.3f}]")
try:
    rw = [json.loads(l) for l in open(d + "reweight.log") if l.startswith("{")]
except FileNotFoundError:
    rw = []
print("reweight rows", len(rw))
for n in (12, 60):
    rr = [r for r in rw if r["n"] == n]
    if not rr: continue
    keys = [k for k in rr[0] if k.startswith("tau")]
    m0 = np.array([r["mae0"] for r in rr])
    print(f"N={n}: MAE0 mean {m0.mean():.5f}")
    for k in keys:
        tr = np.array([r[k] for r in rr])  # (vol, K)
        rel = tr / m0[:, None] - 1
        best = rel.min(1)
        print(f"  {k:16s} mean rel dMAE per step " + " ".join(f"{v:+.3f}" for v in rel.mean(0)),
              f"| step1 better in {(rel[:,0]<0).sum()}/{len(rr)}")
