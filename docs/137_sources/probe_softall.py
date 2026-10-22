"""CPU probe for debate2 position A: no top-K. Weight EVERY frame of a plane by exp(score/tau) and splat
(coverage-normalised) real pixels. Oracle score s = -(dphi/0.5)^2 - (dz/2mm)^2 (oracle_probe.py), optionally
corrupted by per-frame Gaussian noise (proxy for an imperfect learned score). Placement: TRUE breathing shift
('true') or identity/own plane ('id', = an untrained Delta=0). Windows: all 60 frames, or 12 consecutive.
Reuses tools/writer/oracle_probe.py (oracle_tables, splat_true, psnr) unchanged."""
import glob, json, os, sys
import numpy as np, torch
WR = "/home/minsukc/vggt-writer"
sys.path[:0] = [os.path.join(WR, "tools", "writer"), WR]
import oracle_probe as op                     # noqa: E402  (sets its own sys.path to evaluation/)
from image_metrics import load_canon          # noqa: E402
rv = op.rv
torch.set_num_threads(4)
dev = torch.device("cpu")
sdirs = sorted(d for d in glob.glob(os.path.join(WR, "scratch/interp/eval60/*_*60/out/*")) if os.path.exists(f"{d}/manifest.json"))
pick = sys.argv[1] if len(sys.argv) > 1 else "0::4"
a, b, c = (int(x) if x else None for x in pick.split(":"))
sdirs = sdirs[a:b:c]
rng = np.random.default_rng(0)
from vggt.utils.splat import splat_to_volume   # noqa: E402
XS = torch.linspace(-1, 1, 256)
YY, XX = torch.meshgrid(XS, XS, indexing="ij")


def splat_batched(frames_zf, weights_zf, breath, disp, dz_mm, D):
    """Same placement/z-clamp/gate as op.splat_true with explicit weights, but ONE splat call (equal result:
    sum_f V_f*C_f / sum_f C_f == joint coverage-normalised splat)."""
    zlim = (D - 1) / 2.0 * dz_mm / rv.Z_HALF_MM
    P, I, Wt = [], [], []
    for z in range(D):
        zn = (z - (D - 1) / 2.0) * dz_mm / rv.Z_HALF_MM
        fz = frames_zf[z]
        d = torch.from_numpy(disp[z, fz]).float()                               # (n, 3) dz,dy,dx mm
        zp = (zn + d[:, 0] / rv.MM_PER_NORM[2]).clamp(-zlim, zlim)
        pos = torch.stack([XX[None] + (d[:, 2] / rv.MM_PER_NORM[0])[:, None, None],
                           YY[None] + (d[:, 1] / rv.MM_PER_NORM[1])[:, None, None],
                           zp[:, None, None].expand(-1, 256, 256)], -1).reshape(-1, 3)
        inten = torch.from_numpy(np.stack([breath[f, z] for f in fz])).float().reshape(-1)
        w = torch.tensor(weights_zf[z]).float().repeat_interleave(256 * 256) * (inten > 1e-3).float()
        P.append(pos); I.append(inten); Wt.append(w)
    V, _ = splat_to_volume(torch.cat(P)[None], torch.cat(I)[None], (D, 256, 256), rv.Z_HALF_MM / dz_mm,
                           weight=torch.cat(Wt)[None])
    return V[0].numpy()


ARMS = [("true", 4, 0, 1), ("true", 60, 0, 1), ("true", 60, 0, 0.25), ("true", 60, 0, 4), ("true", 60, 2, 1), ("true", 60, 4, 1),
        ("id", 60, 0, 1), ("id", 60, 2, 1), ("true", 12, 0, 1), ("true", 12, 0, 0.25), ("id", 12, 0, 1)]
out = {}
for sd in sdirs:
    man = json.load(open(f"{sd}/manifest.json"))
    F, D, dz_mm = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
    breath = rv.load_bundle(sd, F, "breath"); gt = rv.load_bundle(sd, F, "gt")
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
    content = load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    heart = load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    mask = heart & content
    targets = list(range(0, F, 15))           # 4 targets / bundle (CPU budget)
    o = op.oracle_tables(man, targets)
    ref = int(man["scatter"]["ref_plane"])
    key = sd.split("/")[-3] + "/" + sd.split("/")[-1]
    res = {}
    for i, t in enumerate(targets):
        starts = rng.integers(0, F, D)
        for place, N, sig, tau in ARMS:
            disp = o["disp"] if place == "true" else np.zeros_like(o["disp"])
            frames, ws = [], []
            for z in range(D):
                if z == ref:
                    frames.append([t]); ws.append([1.0]); continue
                if N == 4:                    # validation arm == oracle_probe NM_top4
                    fz = list(map(int, o["topk"][i, z]))
                else:
                    fz = list(range(F)) if N == F else [int((starts[z] + k) % F) for k in range(N)]
                s = o["s"][i, z, fz] + sig * rng.standard_normal(len(fz))
                w = np.exp((s - s.max()) / tau)
                frames.append(fz); ws.append(list(map(float, w)))
            V = splat_batched(frames, ws, breath, disp, dz_mm, D)
            res.setdefault(f"{place}_N{N}_sig{sig}_tau{tau}", []).append(op.psnr(V, gt[t], mask, content))
    out[key] = {k: float(np.mean(v)) for k, v in res.items()}
    print(key, " ".join(f"{k}={v:.2f}" for k, v in out[key].items()), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), f"probe_softall_{pick.replace(':', '_')}.json"), "w"), indent=1)
