"""CPU probe: 'guide-agreement merge' (no training, no placement model).
Guide G = saved latent-fusion seq-224 output (trunk8 / trunkall). Each plane's frames are used at
their ACQUIRED plane (identity placement). Per pixel, frame weight w_f = exp(-(LP(I_f)-LP(G))^2 / 2s^2).
out_full = (sum w I + G) / (sum w + 1);  out_hf = LP(G) + sum w HP(I) / (sum w + 1).
Arms also with G = GT (oracle guide) to bound guide quality. Heart PSNR = oracle_probe.psnr.
"""
import glob, json, os, sys
import numpy as np, nibabel as nib
from scipy.ndimage import gaussian_filter

ROOT = "/home/minsukc/vggt-latent-fusion"
EFD = f"{ROOT}/temp/owned1/e2/af60seq_final/ef_in"
SIG = 2.0
SS = [0.02, 0.05, 0.1]


def xyz(p):
    return np.transpose(np.asarray(nib.load(p).dataobj, dtype=np.float32), (2, 1, 0))


def psnr(v, gt, mask, content):
    v = np.clip(v, 0, None) * content
    return float(10 * np.log10(1.0 / max(((v - gt) ** 2)[mask].mean(), 1e-10)))


def lp(a):  # (..., H, W) in-plane low-pass
    return gaussian_filter(a, sigma=[0] * (a.ndim - 2) + [SIG, SIG])


def merge(G, frames, s):  # G (H,W), frames (n,H,W)
    LG, LF = lp(G), lp(frames)
    w = np.exp(-((LF - LG[None]) ** 2) / (2 * s * s))
    sw = w.sum(0) + 1.0
    full = ((w * frames).sum(0) + G) / sw
    hf = LG + (w * (frames - LF)).sum(0) / sw
    return full, hf, w.sum(0)


def main(shard, nshard):
    sdirs = sorted(d for d in glob.glob(f"{ROOT}/scratch/interp/eval60/*_*60/out/*") if os.path.exists(f"{d}/manifest.json"))
    out = {}
    for sidx, sd in enumerate(sdirs):
        if sidx % nshard != shard:
            continue
        ds, subj = sd.split("/")[-3], sd.split("/")[-1]
        man = json.load(open(f"{sd}/manifest.json"))
        F, D, ref = 60, int(man["D"]), int(man["scatter"]["ref_plane"])
        content = xyz(f"{sd}/mask.nii.gz") > 0.5
        mask = (xyz(f"{sd}/mask_heart_pad10.nii.gz") > 0.5) & content
        breath = np.stack([xyz(f"{sd}/breath/stack_t{f:02d}.nii.gz") for f in range(F)])  # (F,D,H,W)
        rng = np.random.default_rng(int(man["seed"]))
        win8 = rng.integers(0, F - 8 + 1, size=D)[:, None] + np.arange(8)[None]
        ref_json = json.load(open(f"{ROOT}/temp/owned1/e2/af60seq_final/{ds}/{subj}.json"))
        rows = {}
        for ii, t in enumerate(range(0, F, 5)):
            gt = xyz(f"{sd}/gt/gt_t{t:02d}.nii.gz")
            s0 = int(np.clip(t - 4, 0, F - 8)); w8 = win8.copy(); w8[ref] = s0 + np.arange(8)
            for arm, cand in (("8", w8), ("all", np.tile(np.arange(F), (D, 1)))):
                G = xyz(f"{EFD}/{ds}__s{sidx:03d}__trunk{arm}__t{ii:02d}_0000.nii.gz")
                rows.setdefault(f"guide{arm}", []).append(psnr(G, gt, mask, content))
                rows.setdefault(f"mean{arm}", []).append(psnr(np.stack([breath[cand[z], z].mean(0) for z in range(D)]), gt, mask, content))
                for gname, guide in (("lf", G), ("gtguide", gt)):
                    for s in SS:
                        full = np.zeros_like(G); hf = np.zeros_like(G)
                        for z in range(D):
                            full[z], hf[z], _ = merge(guide[z], breath[cand[z], z], s)
                        rows.setdefault(f"{gname}{arm}_full_s{s}", []).append(psnr(full, gt, mask, content))
                        rows.setdefault(f"{gname}{arm}_hf_s{s}", []).append(psnr(hf, gt, mask, content))
        chk = {a: (float(np.mean(rows[f"guide{a}"])), ref_json["psnr"][f"trunk{a}"]) for a in ("8", "all")}
        out[f"{ds}/{subj}"] = {"psnr": {k: float(np.mean(v)) for k, v in rows.items()}, "check": chk}
        print(ds, subj, chk, flush=True)
    json.dump(out, open(f"{os.path.dirname(__file__)}/guide_merge_{shard}.json", "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
