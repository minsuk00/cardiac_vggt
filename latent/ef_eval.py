#!/usr/bin/env python
"""Does the rand-arm latent CONTRACT? LV volume-time curve + EF over 12 targets per held-out subject.

Per val subject: ONE 60-frame episode (the val episode's own bundle: same seed 777+i, same draw
order as train.oracle_episode). The acquisition is fixed; only the reference slot changes: for
target j = 0..11 the reference plane shows the frame whose cardiac position is closest to phase j,
every other plane keeps the SAME random N frames. So any contraction must come from the reference
slice, exactly as deployed. GT = the unbreathed volume at that frame's fractional position.
Arms: rand<N> (the model, N frames/plane), frame (1 random frame/plane, no fusion, floor),
oracle1 (each plane's oracle best frame for the target: cheat ceiling), gt.

  dump : volumes x heart ROI -> <out>/<cohort>__s<sidx>__<arm>__t<jj>_0000.nii.gz + ef_manifest.json
         (evaluation/src/score/ef_dice.py's layout) + psnr.json
  # SEG_CFG=3d_fullres bash evaluation/src/engine/run_seg.sh <out> <seg>   (Task114, pinned: run_seg's
  #   CineMA default looks the crop ROI up in the eval bundles, and these dumps use the canonical val ROI)
  score: ef_dice.py's curve / ef_of / vols_of / dice -> summary.txt, rows.json, vtc.png, ef_scatter.png

    python -m latent.ef_eval dump --ckpt <last.pt> --ns 8,16 --out <dir>
    python -m latent.ef_eval score --inp <dir> --seg <segdir> --out <dir> --figs <figdir>
"""
import argparse
import json
import os
import sys
import uuid

import nibabel as nib
import numpy as np
import torch

from latent import train as L
from latent import train_trunk as TT

COHORT = "val"


def targets(sample, resp_cfg, rng, dev, n_frames, ns):
    """The val episode's bundle + fixed random frame sets {N: (D, N)} + the 12 per-target dicts."""
    phases = torch.as_tensor(np.asarray(sample["phases"]), dtype=torch.float32, device=dev)
    D = phases.shape[1]
    dz = float(np.asarray(sample["dz_mm"]).reshape(-1)[0])
    ref = int(round(float(np.asarray(sample["slice_indices"][0]).reshape(-1)[0])))
    pos = L.hrv_positions(D, n_frames, rng)
    disp = L.fd.sample_breathing(D, n_frames, resp_cfg, rng)
    bundle = L.render_frac(phases, pos, disp, dz)
    rng.integers(n_frames)                                    # oracle_episode's f_ref draw (keeps the stream)
    sets = {n: L.rand_cand(D, n_frames, n, rng) for n in ns}
    heart = torch.as_tensor(np.asarray(sample["heart_roi_canonical"]), device=dev).bool()
    out = []
    for j in range(L.T12):
        d = np.abs(pos[ref] - j) % L.T12
        f_ref = int(np.argmin(np.minimum(d, L.T12 - d)))
        t = float(pos[ref, f_ref])
        lo, w = int(np.floor(t)), t - np.floor(t)
        gt = (1 - w) * phases[lo % L.T12] + w * phases[(lo + 1) % L.T12]
        dd = np.abs(pos - t) % L.T12
        s = -(np.minimum(dd, L.T12 - dd) / L.SIG_PHI) ** 2 - (np.abs(disp[..., 0]) / L.SIG_DZ) ** 2
        o1 = s.argmax(1)
        o1[ref] = f_ref
        out.append({"f_ref": f_ref, "pos": t, "gt": gt, "oracle1": o1})
    return {"bundle": bundle, "ref": ref, "dz": dz, "heart": heart, "sets": sets}, out


@torch.no_grad()
def cs_volume(vggt, cfg, b, bundle, fr, dev):
    """The CardioStitch paper model on one frame per plane (fr: (D,) frame index; the reference plane's
    is its target frame, in slot 0 as trained): forward + its own native splat, as run_vggt.reconstruct."""
    batch = L.collate(b, dev)
    batch["phases"] = bundle[None]
    return cs_batch(vggt, cfg, batch, fr, dev)


@torch.no_grad()
def cs_batch(vggt, cfg, batch, fr, dev):
    """cs_volume on an already-built batch whose phases are the (1, F, D, H, W) frame bundle."""
    from training.loss import _splat_preds_native
    bundle = batch["phases"][0]
    zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
    for i, z in enumerate(zs):
        batch["timesteps"][0, i] = int(fr[z])
    L.rv._extract(batch, dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        preds = vggt(batch["images"], batch=batch)
    D = bundle.shape[1]
    V, _ = _splat_preds_native({"world_points": preds["world_points"].float()}, batch, (D, 256, 256),
                               float(batch["z_scale"].reshape(-1)[0]), splat_res=cfg["loss"]["volume"]["splat_res"])
    return V[0].float()


def dump(a):
    if os.path.isdir(a.out) and any(f.endswith(".nii.gz") for f in os.listdir(a.out)):
        raise SystemExit(f"{a.out} already holds .nii.gz files; use a fresh --out")
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    vggt, cfg = L.load_model_from_run(os.path.join(L.ROOT, L.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    resp = dict(cfg["data"]["augmentation"]["respiratory"])
    if a.model == "e1":
        model = L.Latent64(log_n=True).to(dev)
        model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
        model.eval()

        def run(b, e):
            return L.forward(vggt, model, b, e, "rand", dev, False)[0]
    elif a.model == "trunk":
        trunk, head, _ = TT.build(dev, head_ckpt="", window=json.load(open(os.path.join(os.path.dirname(a.ckpt), "args.json")))["window"])
        TT.load_trainable(trunk, head, torch.load(a.ckpt, map_location=dev)["model"])
        trunk.eval(); head.eval()

        def run(b, e):
            return TT.forward(trunk, head, b, e, "rand", dev)[0]
    ns = [int(x) for x in a.ns.split(",")] if a.model != "none" else [8]
    items = [L.Subjects(L.make_ds(cfg, "val"), a.n_val, seeded=True)[i] for i in range(a.n_val)]
    manifest, prows = [], []
    for i, b in enumerate(items):
        ep, tg = targets(b, resp, np.random.default_rng(777 + i), dev, a.n_frames, ns)
        if not ep["heart"].any():
            continue
        D = ep["heart"].shape[0]
        roi = ep["heart"].float()
        aff = np.diag([-1.4, -1.4, ep["dz"], 1.0])            # LPS canonical grid, native dz
        ar = torch.arange(D, device=dev)
        pr = {"subject": b["seq_name"], "sidx": i, "pos": [x["pos"] for x in tg]}
        for jj, x in enumerate(tg):
            vols = {"gt": x["gt"],
                    "oracle1": ep["bundle"][torch.as_tensor(x["oracle1"], device=dev), ar].float()}
            fr = ep["sets"][ns[0]][:, 0].copy(); fr[ep["ref"]] = x["f_ref"]
            vols["frame"] = ep["bundle"][torch.as_tensor(fr, device=dev), ar].float()
            if a.cs:                                            # CardioStitch on exactly the 'frame' input
                vols["cs"] = cs_volume(vggt, cfg, b, ep["bundle"], fr, dev)
            for n in ns if a.model != "none" else []:
                cand = ep["sets"][n].copy(); cand[ep["ref"]] = x["f_ref"]
                e = {"bundle": ep["bundle"], "cand": cand, "ref": ep["ref"], "gt": x["gt"], "heart": ep["heart"]}
                with torch.no_grad():
                    vols[f"{a.tag}{n}"] = run(b, e)
            for arm, v in vols.items():
                pr.setdefault(arm, []).append(L.heart_psnr(v, x["gt"], ep["heart"]))
                arr = (v.clamp(min=0) * roi).cpu().numpy().astype(np.float32).transpose(2, 1, 0)   # (D,H,W)->(X,Y,Z)
                nib.save(nib.Nifti1Image(arr, aff), f"{a.out}/{COHORT}__s{i:03d}__{arm}__t{jj:02d}_0000.nii.gz")
        manifest.append({"cohort": COHORT, "subject": b["seq_name"], "sidx": i, "T": L.T12,
                         "arms": sorted(vols), "gt_cached": False})
        prows.append(pr)
        print(f"{i} {b['seq_name']} D={D} " + " ".join(f"{k}={np.mean(v):.2f}" for k, v in pr.items()
                                                       if k not in ("subject", "sidx", "pos")), flush=True)
    meta = {"method": "latent_rand_ef", "dump_id": uuid.uuid4().hex, "ckpt": a.ckpt, "ns": ns, "roi": "heart_roi_canonical"}
    json.dump({"meta": meta, "subjects": manifest}, open(f"{a.out}/ef_manifest.json", "w"), indent=1)
    json.dump(prows, open(f"{a.out}/psnr.json", "w"), indent=1)


def csval(a):
    """CardioStitch heart PSNR on the 30 val episodes exactly as latent.train.evaluate draws them
    (seed 777+i, k=eval_n draw order): its input = frames[:, 0] = the rand episode's first random
    frame per plane, the reference plane's f_ref -- the same input psnr_frame0 scores."""
    dev = torch.device("cuda:0")
    vggt, cfg = L.load_model_from_run(os.path.join(L.ROOT, L.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    resp = dict(cfg["data"]["augmentation"]["respiratory"])
    items = [L.Subjects(L.make_ds(cfg, "val"), a.n_val, seeded=True)[i] for i in range(a.n_val)]
    rows = []
    for i, b in enumerate(items):
        ep = L.oracle_episode(b, resp, np.random.default_rng(777 + i), dev, a.n_frames, 8, rand=True)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        D = ep["gt"].shape[0]
        fr = ep["cand"][:, 0]
        V = cs_volume(vggt, cfg, b, ep["bundle"], fr, dev)
        f0 = ep["bundle"][torch.as_tensor(fr, device=dev), torch.arange(D, device=dev)].float()
        rows.append({"psnr_cs": L.heart_psnr(V, ep["gt"], ep["heart"]), "psnr_frame0": L.heart_psnr(f0, ep["gt"], ep["heart"])})
    r = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    r["n"] = len(rows)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"mean": r, "rows": rows}, open(f"{a.out}/csval.json", "w"), indent=1)
    print(json.dumps(r))


def score(a):
    sys.path[:0] = [os.path.join(L.ROOT, "evaluation", "src", "score")]
    import ef_dice as E
    man = json.load(open(f"{a.inp}/ef_manifest.json"))
    sid = open(f"{a.seg}/ef_dump_id").read().strip()
    assert sid == man["meta"]["dump_id"], (sid, man["meta"]["dump_id"])
    rows = []
    for m in man["subjects"]:
        c, s, T = m["cohort"], m["sidx"], m["T"]
        if a.cohort_suffix and not c.endswith(a.cohort_suffix):
            continue
        gt, vox = E.curve(a.seg, c, s, "gt", T)
        if gt is None or E.ef_of(gt) is None:
            print(f"!! {m['subject']}: GT LV seg empty/vanishing, dropped", file=sys.stderr)
            continue
        ed, es = int(gt.argmax()), int(gt.argmin())
        r = {"subject": m["subject"], "sidx": s, "ed": ed, "es": es, "arms": {}}
        for arm in m["arms"]:
            cur, v = E.curve(a.seg, c, s, arm, T)
            x = {"lv_ml": None if cur is None else (cur * v / 1000).tolist(), "ef": None if cur is None else E.ef_of(cur)}
            if arm != "gt" and cur is not None:
                x["nmae"] = float(np.mean(np.abs(cur - gt)) / gt.max() * 100)
                x["dice_lv_ed"] = E.dice(a.seg, c, s, arm, ed, ed, E.LV)
                x["dice_lv_es"] = E.dice(a.seg, c, s, arm, es, es, E.LV)
                x["dice_myo_es"] = E.dice(a.seg, c, s, arm, es, es, E.MYO)
            r["arms"][arm] = x
        rows.append(r)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(f"{a.out}/rows.json", "w"), indent=1)
    arms = [k for k in rows[0]["arms"] if k != "gt"]
    lines = [f"n = {len(rows)} subjects; GT EF {np.mean([r['arms']['gt']['ef'] for r in rows]):.1f}%",
             f"{'arm':10}{'EF':>7}{'|dEF|':>8}{'slope':>7}{'r':>6}{'bias':>7}{'NMAE%':>7}{'DiceED':>8}{'DiceES':>8}{'MYO_ES':>8}{'n':>4}"]
    for arm in arms:
        ok = [r for r in rows if r["arms"][arm].get("ef") is not None]
        g = np.array([r["arms"]["gt"]["ef"] for r in ok]); p = np.array([r["arms"][arm]["ef"] for r in ok])

        def mean(k):
            return np.mean([r["arms"][arm][k] for r in rows if r["arms"][arm].get(k) is not None])
        lines.append(f"{arm:10}{p.mean():7.1f}{np.abs(p - g).mean():8.1f}{np.polyfit(g, p, 1)[0]:7.2f}"
                     f"{np.corrcoef(g, p)[0, 1]:6.2f}{(p - g).mean():+7.1f}{mean('nmae'):7.1f}{mean('dice_lv_ed'):8.3f}"
                     f"{mean('dice_lv_es'):8.3f}{mean('dice_myo_es'):8.3f}{len(ok):4d}")
    txt = "\n".join(lines)
    open(f"{a.out}/summary.txt", "w").write(txt + "\n")
    print(txt)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.figs, exist_ok=True)
    sty = {"gt": "k-o", "oracle1": "g:", "frame": "r--"}
    n, nc = len(rows), 6
    fig, axs = plt.subplots(int(np.ceil(n / nc)), nc, figsize=(3.2 * nc, 2.6 * int(np.ceil(n / nc))))
    for ax, r in zip(axs.flat, rows):
        for arm, x in r["arms"].items():
            if x["lv_ml"] is not None:
                ax.plot(x["lv_ml"], sty.get(arm, "-"), ms=3, label=arm)
        ax.set_title(r["subject"][-28:], fontsize=7); ax.tick_params(labelsize=6)
    axs.flat[0].legend(fontsize=6)
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.supxlabel("target phase j (0..11)"); fig.supylabel("LV volume (mL)")
    fig.tight_layout(); fig.savefig(f"{a.figs}/vtc.png", dpi=100); plt.close(fig)
    fig, axs = plt.subplots(1, len(arms), figsize=(3.6 * len(arms), 3.4))
    for ax, arm in zip(np.atleast_1d(axs), arms):
        ok = [r for r in rows if r["arms"][arm].get("ef") is not None]
        g = [r["arms"]["gt"]["ef"] for r in ok]; p = [r["arms"][arm]["ef"] for r in ok]
        ax.scatter(g, p, s=12); ax.plot([0, 90], [0, 90], "k:")
        ax.set_title(f"{arm}  slope {np.polyfit(g, p, 1)[0]:.2f}"); ax.set_xlabel("GT EF %"); ax.set_ylabel("pred EF %")
    fig.tight_layout(); fig.savefig(f"{a.figs}/ef_scatter.png", dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "score", "csval"])
    ap.add_argument("--ckpt"); ap.add_argument("--ns", default="8,16")
    ap.add_argument("--model", choices=["e1", "trunk", "none"], default="e1")
    ap.add_argument("--tag", default="rand", help="arm name prefix of the model's volumes (<tag><N>)")
    ap.add_argument("--cs", action="store_true", help="also the CardioStitch paper model on the 'frame' input")
    ap.add_argument("--out", required=True); ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--inp"); ap.add_argument("--seg"); ap.add_argument("--figs")
    ap.add_argument("--cohort-suffix", default="", help="score: only cohorts ending with this (af60 / hrv60)")
    a = ap.parse_args()
    {"dump": dump, "score": score, "csval": csval}[a.cmd](a)


if __name__ == "__main__":
    main()
