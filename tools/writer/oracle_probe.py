#!/usr/bin/env python
"""Step 3 of the multi-frame writer study: NO-TRAINING oracles on af60/hrv60 (5 beats ≈ 1 breath
per slice). Question: does writing pixels from SEVERAL frames per slice beat the best SINGLE frame?

Per subject and target frame t (every 5th reference frame -> 12 targets), using TRUE simulated
cardiac position (manifest rhythm.pos_per_plane / ref_pos) and TRUE breathing shift
(motion_epe common.applied):
  dphi[z,f] = circular phase distance (in /12 phases) of plane z's frame f to the target
  dz[z,f]   = |through-plane breathing shift| (mm)
  frame score s[z,f] = -(dphi/0.5)^2 - (dz/2mm)^2          (oracle "right phase AND at rest")
  phase-only pick  = argmin dphi;  phase+rest pick = argmin dz among dphi <= 0.5 (else argmin dphi)
The reference plane always shows frame t (as in run_vggt).

Arms (heart_pad & FOV, unit-peak PSNR as temp/framesel/render_floor_probe.py; + hole fraction =
mean(plain coverage < 0.5) in the heart mask, + gradient-energy sharpness):
  NO MODEL, frames placed at their TRUE breathing position (rigid shift; no cardiac warp):
    N1_phase    best phase-only frame per plane
    N1_phrest   best phase+rest frame per plane                     <- best SINGLE frame
    NM_top4     top-4 frames per plane by s, softmax splat (weight e^s)   <- MULTI-frame
    NM_all_avg  all 60 frames per plane, equal weight              (blur reference)
    NP_pix      all frames, per-PIXEL oracle weight exp(-|I - GT(pos)|/0.01)  (GT-cheating)
    NP_top4_pix the same top-4 frames as NM_top4, but per-PIXEL GT-cheating weights
                (parts of frames vs whole frames, same candidates)
    N1_phrest_negshift  sign check: N1_phrest placed at -shift (must be worse than N1_phrest)
  FROZEN diff1000 (trunk + DPT as today; its own Δ):
    M_phase     phase-only pick
    M_phrest    phase+rest pick                                      <- best SINGLE frame
    Mm_top4     4 passes (top-4 frames per plane by s), all points splatted together, weight e^s
                (reference slot kept once)                           <- MULTI-frame
    Mm_top4_avg same 4 passes, equal weights
Gate (goal step 3): multi-frame vs best single frame, >= 0.5 dB (NM_top4 vs N1_phrest; Mm_top4 vs
M_phrest).

Writes temp/writer/oracle_probe/<cohort>/<subject>.json (skips existing). Run from the worktree root:
    python tools/writer/oracle_probe.py [--subjects-glob 'scratch/interp/eval60/*_*60/out/*']
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "engine"), os.path.join(ROOT, "evaluation", "src", "score"),
                os.path.join(ROOT, "evaluation", "src", "analysis", "motion_epe"), os.path.join(ROOT, "evaluation"), ROOT]
import run_vggt as rv                                                            # noqa: E402
import common                                                                    # noqa: E402
from image_metrics import load_canon                                             # noqa: E402
from vggt.utils.splat import splat_to_volume, sample_volume, splat_inputs, resize_field   # noqa: E402
from frame_selector.model import VGGT_CKPT                                       # noqa: E402

T12 = 12
SIG_PHI, SIG_DZ, PHI_TOL, TAU_PIX, K = 0.5, 2.0, 0.5, 0.01, 4
OUT = os.path.join(ROOT, "temp", "writer", "oracle_probe")


def psnr(vol, gt, mask, content):
    v = np.clip(vol, 0, None) * content
    return float(10 * np.log10(1.0 / max(((v - gt) ** 2)[mask].mean(), 1e-10)))


def sharp(vol, mask):
    gy = np.abs(np.diff(vol, axis=1))[:, :, :-1]; gx = np.abs(np.diff(vol, axis=2))[:, :-1, :]
    return float((gy + gx)[mask[:, :-1, :-1]].mean())


def oracle_tables(man, targets):
    pos = np.asarray(man["rhythm"]["pos_per_plane"], float)                  # (D, F)
    rp = np.asarray(man["rhythm"]["ref_pos"], float)                         # (F,)
    D, F = pos.shape
    d = np.abs(pos[None] - rp[targets][:, None, None]) % T12
    dphi = np.minimum(d, T12 - d)                                            # (nt, D, F)
    sl = [(z, f) for z in range(D) for f in range(F)]
    disp = common.applied(man, sl).reshape(D, F, 3)                          # (dz, dy, dx) mm
    dz = np.abs(disp[..., 0])
    s = -(dphi / SIG_PHI) ** 2 - (dz[None] / SIG_DZ) ** 2                    # (nt, D, F)
    sel_phase = dphi.argmin(-1)
    masked = np.where(dphi <= PHI_TOL, dz[None], np.inf)
    sel_phrest = np.where(np.isfinite(masked.min(-1)), masked.argmin(-1), sel_phase)
    topk = np.argsort(-s, -1, kind="stable")[..., :K]                        # (nt, D, K)
    ref = int(man["scatter"]["ref_plane"])
    for i, t in enumerate(targets):                                          # reference plane = frame t
        sel_phase[i, ref] = sel_phrest[i, ref] = t
        topk[i, ref] = t
        s[i, ref, :] = -1e9; s[i, ref, t] = 0.0
    return dict(dphi=dphi, dz=dz, disp=disp, s=s, sel_phase=sel_phase, sel_phrest=sel_phrest, topk=topk)


@torch.no_grad()
def splat_true(frames_zf, weights_zf, breath, disp, dz_mm, D, dev, gt_t=None):
    """No-model splat at native 256²: plane z's frame f placed at scanner + TRUE breathing shift.
    frames_zf: list over z of frame lists; weights_zf: matching weights (None -> per-pixel oracle).
    Returns (V, plain coverage) as numpy (D,256,256)."""
    H = W = 256
    xs = torch.linspace(-1, 1, W, device=dev)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    z_scale = rv.Z_HALF_MM / dz_mm
    acc = torch.zeros(1, D, H, W, device=dev); covw = torch.zeros_like(acc); cov = torch.zeros_like(acc)
    gt_v = None if gt_t is None else torch.from_numpy(gt_t)[None].to(dev)

    zlim = (D - 1) / 2.0 * dz_mm / rv.Z_HALF_MM

    def place(z, f):
        zn = (z - (D - 1) / 2.0) * dz_mm / rv.Z_HALF_MM
        ddz, ddy, ddx = disp[z, f]
        # Clamp z into [first plane, last plane]: the splat DROPS points beyond the outermost
        # plane, so even a 0.03 mm outward shift would empty an edge plane (found on
        # ACDC_patient106: last-plane MSE 0.207 vs 0.00007). Content shifted past the grid
        # is written to the edge plane instead.
        zp = float(np.clip(zn + ddz / rv.MM_PER_NORM[2], -zlim, zlim))
        pos = torch.stack([xx + ddx / rv.MM_PER_NORM[0], yy + ddy / rv.MM_PER_NORM[1],
                           torch.full_like(xx, zp)], -1).reshape(1, -1, 3)
        return pos, torch.from_numpy(breath[f, z]).to(dev).reshape(1, -1).float()

    for z in range(D):
        if weights_zf is None:
            # per-PIXEL GT-cheating weight, normalised per pixel by the best candidate frame
            # (its weight = 1): unnormalised exp(-err/τ) falls below the splat's 1e-6 epsilon
            # wherever no frame matches well, which zeros those voxels.
            errs = [(place(z, f)[1] - sample_volume(gt_v, place(z, f)[0], z_scale)).abs() for f in frames_zf[z]]
            emin = torch.stack(errs).min(0).values
        for j, f in enumerate(frames_zf[z]):
            pos, inten = place(z, f)
            gate = (inten > 1e-3).float()
            if weights_zf is None:
                w = gate * torch.exp(-(errs[j] - emin) / TAU_PIX)
            else:
                w = gate * float(weights_zf[z][j])
            V, C = splat_to_volume(pos, inten, (D, H, W), z_scale, weight=w)
            acc += V * (C + 1e-6); covw += C
            _, C0 = splat_to_volume(pos, inten, (D, H, W), z_scale, weight=gate)
            cov += C0
    return (acc / (covw + 1e-6))[0].cpu().numpy(), cov[0].cpu().numpy()


@torch.no_grad()
def model_multi(model, batch, dev, splat_res, sel_passes, w_passes, D):
    """Frozen diff1000, one forward per pass; all passes' points splatted together with per-slot weight.
    sel_passes: list of (D,) frame indices per pass (index by plane); w_passes: list of (D,) weights.
    Reference slot (slot 0) kept from pass 0 only. Returns (V, plain coverage)."""
    z_scale = float(batch["z_scale"].reshape(-1)[0])
    zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
    P, I, Wt, G = [], [], [], []
    for k, (sel, wz) in enumerate(zip(sel_passes, w_passes)):
        for i, z in enumerate(zs):
            batch["timesteps"][0, i] = int(sel[z])
        rv._extract(batch, dev)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            wp = model(batch["images"], batch=batch)["world_points"].float()
        imsp = splat_inputs(batch, splat_res)
        R = imsp.shape[-1]
        wp = resize_field(wp, R, R)
        inten = imsp.float()                                                 # (1,S,R,R)
        gate = (inten > 1e-3).float()
        wslot = torch.tensor([float(wz[z]) for z in zs], device=dev).view(1, -1, 1, 1)
        if k > 0:
            wslot[0, 0] = 0.0
            gate = gate.clone(); gate[0, 0] = 0.0
        P.append(wp.reshape(1, -1, 3)); I.append(inten.reshape(1, -1))
        Wt.append((gate * wslot).reshape(1, -1)); G.append(gate.reshape(1, -1))
    pos, inten, w, g = (torch.cat(x, 1) for x in (P, I, Wt, G))
    V, _ = splat_to_volume(pos, inten, (D, 256, 256), z_scale, weight=w)
    _, C0 = splat_to_volume(pos, inten, (D, 256, 256), z_scale, weight=g)
    return V[0].cpu().numpy(), C0[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects-glob", default=os.path.join(ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
    ap.add_argument("--step", type=int, default=5, help="every n-th reference frame is a target")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--only-np", action="store_true", help="only the per-pixel oracle arms (no model)")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    if not a.only_np:
        model, cfg = rv.load_model_from_run(os.path.join(ROOT, VGGT_CKPT), device=dev)
        splat_res = ((cfg.get("loss") or {}).get("volume") or {}).get("splat_res")
    sdirs = sorted(d for d in glob.glob(a.subjects_glob) if os.path.exists(f"{d}/manifest.json"))[a.shard::a.nshard]
    for sd in sdirs:
        ds, subj = sd.split("/")[-3], sd.split("/")[-1]
        op = os.path.join(a.out, ds, f"{subj}.json")
        if os.path.exists(op):
            continue
        man = json.load(open(f"{sd}/manifest.json"))
        F, D, dz_mm = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
        breath = rv.load_bundle(sd, F, "breath"); gt = rv.load_bundle(sd, F, "gt")
        aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0]); shp = (256, 256, D)
        content = load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        heart = load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        mask = heart & content
        targets = list(range(0, F, a.step))
        o = oracle_tables(man, targets)
        res = {"cohort": ds, "subject": subj, "F": F, "D": D, "targets": targets, "arms": {},
               "phase_err": {}, "dz_mm": {}}
        rows = {}

        def add(name, t_i, V, C):
            r = rows.setdefault(name, {"psnr": [], "hole": [], "sharp": []})
            t = targets[t_i]
            r["psnr"].append(psnr(V, gt[t], mask, content))
            r["hole"].append(float((C[mask] < 0.5).mean()))
            r["sharp"].append(sharp(np.clip(V, 0, None) * content, mask) / max(sharp(gt[t], mask), 1e-9))

        if a.only_np:
            for i, t in enumerate(targets):
                tk = [list(map(int, o["topk"][i, z])) for z in range(D)]
                allf = [list(range(F)) if z != int(man["scatter"]["ref_plane"]) else [t] for z in range(D)]
                add("NP_pix", i, *splat_true(allf, None, breath, o["disp"], dz_mm, D, dev, gt_t=gt[t]))
                add("NP_top4_pix", i, *splat_true(tk, None, breath, o["disp"], dz_mm, D, dev, gt_t=gt[t]))
            res["arms"] = {n: {k: float(np.mean(v)) for k, v in r.items()} for n, r in rows.items()}
            res["per_target"] = rows
            os.makedirs(os.path.dirname(op), exist_ok=True)
            json.dump(res, open(op, "w"), indent=1)
            print(ds, subj, " ".join(f"{n}={v['psnr']:.2f}" for n, v in res["arms"].items()), flush=True)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            seq = rv.name_seed(man.get("source", ds), subj)
            batch = rv.prepare_batch(dset, seq, breath, dev, dz_mm, man["scatter"])
            for i, t in enumerate(targets):
                s = o["s"][i]
                one = lambda sel: [[int(sel[z])] for z in range(D)]          # noqa: E731
                add("N1_phase", i, *splat_true(one(o["sel_phase"][i]), [[1.0]] * D, breath, o["disp"], dz_mm, D, dev))
                add("N1_phrest", i, *splat_true(one(o["sel_phrest"][i]), [[1.0]] * D, breath, o["disp"], dz_mm, D, dev))
                tk = [list(map(int, o["topk"][i, z])) for z in range(D)]
                # shift by each plane's OWN best score (its best frame gets weight 1): a global
                # shift would push a plane with no good frame below the splat's 1e-6 epsilon.
                smax = np.array([max(s[z, f] for f in tk[z]) for z in range(D)])
                wk = [[float(np.exp(s[z, f] - smax[z])) for f in tk[z]] for z in range(D)]
                add("NM_top4", i, *splat_true(tk, wk, breath, o["disp"], dz_mm, D, dev))
                allf = [list(range(F)) if z != int(man["scatter"]["ref_plane"]) else [t] for z in range(D)]
                add("NM_all_avg", i, *splat_true(allf, [[1.0] * len(x) for x in allf], breath, o["disp"], dz_mm, D, dev))
                add("NP_pix", i, *splat_true(allf, None, breath, o["disp"], dz_mm, D, dev, gt_t=gt[t]))
                add("NP_top4_pix", i, *splat_true(tk, None, breath, o["disp"], dz_mm, D, dev, gt_t=gt[t]))
                add("N1_phrest_negshift", i, *splat_true(one(o["sel_phrest"][i]), [[1.0]] * D, breath,
                                                          -o["disp"], dz_mm, D, dev))          # sign check
                add("M_phase", i, *model_multi(model, batch, dev, splat_res, [o["sel_phase"][i]], [np.ones(D)], D))
                add("M_phrest", i, *model_multi(model, batch, dev, splat_res, [o["sel_phrest"][i]], [np.ones(D)], D))
                passes = [o["topk"][i, :, k] for k in range(K)]
                wpass = [np.exp(np.array([s[z, passes[k][z]] for z in range(D)]) - smax) for k in range(K)]   # per-plane shift
                add("Mm_top4", i, *model_multi(model, batch, dev, splat_res, passes, wpass, D))
                add("Mm_top4_avg", i, *model_multi(model, batch, dev, splat_res, passes, [np.ones(D)] * K, D))
                for nm, sel in (("phase", o["sel_phase"][i]), ("phrest", o["sel_phrest"][i])):
                    zz = [z for z in range(D) if z != int(man["scatter"]["ref_plane"])]
                    res["phase_err"].setdefault(nm, []).append(float(np.mean([o["dphi"][i, z, sel[z]] for z in zz])))
                    res["dz_mm"].setdefault(nm, []).append(float(np.mean([o["dz"][z, sel[z]] for z in zz])))
        res["arms"] = {n: {k: float(np.mean(v)) for k, v in r.items()} for n, r in rows.items()}
        res["per_target"] = rows
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump(res, open(op, "w"), indent=1)
        print(ds, subj, " ".join(f"{n}={v['psnr']:.2f}" for n, v in res["arms"].items()), flush=True)


if __name__ == "__main__":
    main()
