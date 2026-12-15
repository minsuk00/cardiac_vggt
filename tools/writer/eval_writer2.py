#!/usr/bin/env python
"""Writer evaluation v2 on af60/hrv60 bundles (docs/134 §9 → goal 2026-10-04): every arm through the
same frozen CardioStitch trunk and the same native-256 splat, all on the SAME selector top-k
candidates, so differences isolate what each arm adds.

Arms per target t (selector anchors unless noted; "cands" = docs/130 selector top-k, images only):
  sel_anchor      anchors only (writer's V0)                                 <- current one-frame method
  sel_writer      trained writer, real cands                                 <- the method
  sel_writer_dup  trained writer, cands = copies of the anchor               (main(real) - main(copies))
  sel_control     --control-run writer (trained on copies), cands = copies   <- FAIR control, as trained
  sel_untrained   untrained writer, real cands (anchor +5 bias)              <- pure hole filling, no learning
  sel_equal16     all k cands with EQUAL weight (anchor at its Δ, others at identity, no warp)
                  (the selector cannot rank its OWN plane, so the reference plane's cands are random
                  frames; the trained writer sees exactly that at training, but these two NAIVE arms
                  keep the reference plane at frame t only — no random-phase frames at equal weight)
  sel_pass4       frozen model run 4× with selector top-1..4 as anchors, equal weights (no writer)
  sel_2pass       writer's top-scored cand per plane becomes the anchor; trunk + writer rerun
  sel_fill{03,05,07}  composite where(C0 >= th, V0, V) of sel_writer: hole-FILLING only
  orc_anchor / orc_writer   oracle phase+rest anchors (true breathing) — reference, not a method

Metrics per target (heart = mask_heart_pad10 ∩ FOV, unit peak): psnr, ssim (2D per slice over the
heart bbox, averaged), sharp (gradient energy / GT's), hole (plain coverage < 0.5), psnr_holes (PSNR
on the anchor-only holes C0 < 0.5 of that anchor set), share (non-anchor splat weight). Also the
anchors' mean phase error and |dz| (mm) per anchor set. Volumes (float16) + C0 go to --vols-dir.
Writes <out>/<cohort>/<subject>.json (skips existing).

    python tools/writer/eval_writer2.py --run temp/writer/snap_<run>_s<step> \
        --control-run temp/writer/snap_selcand_dup_ctrl_s<step> --out temp/writer/eval2_<tag>
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
import torch
from skimage.metrics import structural_similarity

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
import oracle_probe as P                                                          # noqa: E402
from eval_writer import SEL_RUN, load_writer                                      # noqa: E402
from frame_selector.model import FrozenPatchEmbed                                 # noqa: E402
from frame_selector.predict import embed_all, load_selector, select_from_tokens   # noqa: E402
from vggt.utils.splat import resize_field                                         # noqa: E402
from writer.model import Writer                                                   # noqa: E402
from writer import train as WT                                                    # noqa: E402

rv = P.rv
GRID = WT.GRID
FILL_TH = (0.3, 0.5, 0.7)
N_PASS = 4


@torch.no_grad()
def model_passes(vggt, b, bundle, anchors_list, ref, dev):
    """Frozen trunk + DPT run once per anchor set (same path as run_writer's anchors), all passes'
    pixels splatted together with EQUAL (gate) weight at native 256; the reference plane's slot is
    written from pass 0 only. -> (V, plain coverage) torch (D,256,256)."""
    batch = WT.collate(b, dev)
    batch["phases"] = bundle[None]
    zs = [int(round(float(z))) for z in batch["slice_indices"][0].tolist()]
    assert zs[0] == ref, f"slot 0 is plane {zs[0]}, bundle reference plane is {ref}"
    z_scale = float(batch["z_scale"].reshape(-1)[0])
    D = bundle.shape[1]
    P_, I_, W_ = [], [], []
    for p, anchor in enumerate(anchors_list):
        for i, z in enumerate(zs):
            batch["timesteps"][0, i] = int(anchor[z])
        rv._extract(batch, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks, psi = vggt.aggregator(batch["images"], z_indices=batch["z_indices"])
        with torch.amp.autocast("cuda", enabled=False):
            delta, _ = vggt.point_head(toks, images=batch["images"], patch_start_idx=psi)
        d256 = resize_field(delta.float(), GRID, GRID)[0]
        sc256 = resize_field(batch["scanner_coords"][0].float()[None], GRID, GRID)[0]
        pos = sc256 + d256                                                       # (S,256,256,3)
        inten = bundle[torch.as_tensor(anchor, device=dev)[zs], torch.as_tensor(zs, device=dev)].float()
        gate = (inten > 1e-3).float()
        if p > 0:
            gate[0] = 0.0                                                        # slot 0 = reference plane
        P_.append(pos); I_.append(inten); W_.append(gate)
    pos, inten, w = (torch.cat(x, 0) for x in (P_, I_, W_))
    V, C = WT.splat(pos, inten, w, D, z_scale)
    return V[0], C[0]


def ssim_slices(V, G, m):
    """Mean 2D SSIM over slices with heart voxels, inside the in-plane heart bbox (data range 1)."""
    ys, xs = np.where(m.any(0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if min(y1 - y0, x1 - x0) < 7:
        return None
    vals = []
    for z in range(V.shape[0]):
        if not m[z].any():
            continue
        a, g = V[z, y0:y1, x0:x1].astype(np.float64), G[z, y0:y1, x0:x1].astype(np.float64)
        vals.append(structural_similarity(a, g, data_range=1.0, win_size=7))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="main writer run dir (last.pt)")
    ap.add_argument("--control-run", default=None, help="duplicate-anchor control run dir (last.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vols-dir", default=None, help="default scratch/writer/eval_vols/<basename(out)>")
    ap.add_argument("--no-vols", action="store_true")
    ap.add_argument("--subjects-glob", default=os.path.join(ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--skip-arms", default="", help="comma list of arms to skip (e.g. sel_pass4)")
    a = ap.parse_args()
    skip = set(x for x in a.skip_arms.split(",") if x)
    vols_dir = None if a.no_vols else (a.vols_dir or os.path.join(ROOT, "scratch", "writer", "eval_vols",
                                                                  os.path.basename(os.path.normpath(a.out))))
    dev = torch.device("cuda:0")
    vggt, cfg = rv.load_model_from_run(os.path.join(ROOT, P.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    emb = FrozenPatchEmbed(vggt).to(dev)
    sel = load_selector(SEL_RUN, dev)
    writer, wa = load_writer(a.run, dev)
    k = int(wa["k"])
    ctrl = None
    if a.control_run:
        ctrl, ca = load_writer(a.control_run, dev)
        assert ca.get("duplicate", False), f"{a.control_run} was not trained with --duplicate"
        assert int(ca["k"]) == k
    untrained = Writer().to(dev).eval()                                           # zero heads, anchor +5
    equal = Writer(anchor_score_init=0.0).to(dev).eval()                          # every cand weight 1
    sdirs = sorted(d for d in glob.glob(a.subjects_glob) if os.path.exists(f"{d}/manifest.json"))[a.shard::a.nshard]
    for sd in sdirs:
        ds, subj = sd.split("/")[-3], sd.split("/")[-1]
        op = os.path.join(a.out, ds, f"{subj}.json")
        if os.path.exists(op):
            prev = json.load(open(op))
            if (prev.get("run"), prev.get("control_run"), prev.get("skip_arms")) != (a.run, a.control_run, a.skip_arms):
                raise SystemExit(f"{op} exists from a different invocation (run={prev.get('run')}, "
                                 f"control_run={prev.get('control_run')}, skip_arms={prev.get('skip_arms')}); use a new --out")
            continue
        man = json.load(open(f"{sd}/manifest.json"))
        Fn, D, dz = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
        ref = int(man["scatter"]["ref_plane"])
        breath_np = rv.load_bundle(sd, Fn, "breath"); gt = rv.load_bundle(sd, Fn, "gt")
        bundle = torch.from_numpy(breath_np).to(dev)
        aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz, 1.0]); shp = (256, 256, D)
        content = P.load_canon(f"{sd}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        heart = P.load_canon(f"{sd}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
        m = heart & content
        targets = list(range(0, Fn, a.step))
        o = P.oracle_tables(man, targets)
        o_disp = o["disp"]                                                       # (D, F, 3) dz, dy, dx mm
        tok = embed_all(emb, breath_np, dev)
        sel_tab = select_from_tokens(sel, tok, ref, dz)                          # (F, D)
        pos = np.asarray(man["rhythm"]["pos_per_plane"], float)
        ref_pos = np.asarray(man["rhythm"]["ref_pos"], float)
        zz = [z for z in range(D) if z != ref]
        rows, anch = {}, {}
        vdir = None if vols_dir is None else os.path.join(vols_dir, ds, subj)
        if vdir:
            os.makedirs(vdir, exist_ok=True)

        def sel_volume(wr, anchor, t, dup=False, ref_t_only=False):
            """Writer `wr` on the selector's top-k for query t with plane anchors `anchor` as cand 0
            (moved to the front if present, else prepended). dup: cands = copies of the anchor.
            ref_t_only: the reference plane's cands = copies of frame t (naive arms; copies at the same
            position are equivalent to the single frame under the splat's coverage division)."""
            ep = {"bundle": bundle, "anchor": anchor.copy(), "ref": ref, "f_ref": t, "dz": dz, "pos": pos,
                  "disp": o_disp, "target": ref_pos[t], "tok_all": tok}
            ep = WT.selector_candidates(sel, emb, ep, k, dev)
            for z in range(D):
                if ep["cand"][z, 0] != anchor[z]:
                    rest = [f for f in ep["cand"][z] if f != anchor[z]][:k - 1]
                    ep["cand"][z] = [anchor[z]] + rest
            if dup:
                ep["cand"][:, 1:] = ep["cand"][:, :1]
            if ref_t_only:
                ep["cand"][ref, :] = t
            ep["anchor"] = anchor.copy()
            return WT.run_writer(vggt, emb, wr, b, ep, dev, train=False), ep

        def add(name, t, V, C, C0, share=None):
            V = np.clip(V, 0, None) * content
            r = rows.setdefault(name, {"psnr": [], "ssim": [], "sharp": [], "hole": [], "psnr_holes": [], "share": []})
            r["psnr"].append(P.psnr(V, gt[t], m, content))
            r["ssim"].append(ssim_slices(V, gt[t], m))
            r["sharp"].append(P.sharp(V, m) / max(P.sharp(gt[t], m), 1e-9))
            r["hole"].append(float((C[m] < 0.5).mean()))
            mh = m & (C0 < 0.5)
            r["psnr_holes"].append(P.psnr(V, gt[t], mh, content) if mh.any() else None)
            r["share"].append(None if share is None else float(share[m].mean()))
            if vdir:
                np.save(os.path.join(vdir, f"{name}_t{t:02d}.npy"), V.astype(np.float16))

        def add_anchor_stats(name, t_i, anchor):
            r = anch.setdefault(name, {"dphi": [], "dz_mm": []})
            r["dphi"].append(float(np.mean([o["dphi"][t_i, z, anchor[z]] for z in zz])))
            r["dz_mm"].append(float(np.mean([o["dz"][z, anchor[z]] for z in zz])))

        def npy(x):
            return x.cpu().numpy()

        with tempfile.TemporaryDirectory() as tmp:
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            seq = rv.name_seed(man.get("source", ds), subj)
            b = dset.get_data(seq_index=seq, img_per_seq=dset.num_slices)
            b.pop("images", None); b.pop("images_splat", None)
            zs = [int(round(float(z))) for z in np.asarray(b["slice_indices"]).reshape(-1).tolist()]
            assert zs[0] == ref and sorted(zs) == list(range(D)), f"slots {zs} vs bundle ref {ref}, D {D}"
            for i, t in enumerate(targets):
                # ---- selector anchors ----
                anchor = sel_tab[t].copy(); anchor[ref] = t
                add_anchor_stats("sel", i, anchor)
                out, ep = sel_volume(writer, anchor, t)
                V0, C0, C = npy(out["V0"]), npy(out["C0"]), npy(out["C"])
                if vdir:
                    np.save(os.path.join(vdir, f"sel_C0_t{t:02d}.npy"), C0.astype(np.float16))
                add("sel_anchor", t, V0, C0, C0)
                Vw = npy(out["V"])
                add("sel_writer", t, Vw, C, C0, npy(out["share"]))
                for th in FILL_TH:
                    add(f"sel_fill{int(th * 10):02d}", t, np.where(C0 >= th, V0, Vw), C, C0)
                if "sel_2pass" not in skip:
                    s = out["score"].view(D, k).argmax(1).cpu().numpy()
                    a2 = np.array([ep["cand"][z, s[z]] for z in range(D)]); a2[ref] = t
                    add_anchor_stats("2pass", i, a2)
                    o2, _ = sel_volume(writer, a2, t)
                    add("sel_2pass", t, npy(o2["V"]), npy(o2["C"]), npy(o2["C0"]), npy(o2["share"]))
                    add("sel_2pass_anchor", t, npy(o2["V0"]), npy(o2["C0"]), npy(o2["C0"]))
                od, _ = sel_volume(writer, anchor, t, dup=True)
                add("sel_writer_dup", t, npy(od["V"]), npy(od["C"]), C0, npy(od["share"]))
                if ctrl is not None:
                    oc, _ = sel_volume(ctrl, anchor, t, dup=True)
                    add("sel_control", t, npy(oc["V"]), npy(oc["C"]), C0, npy(oc["share"]))
                ou, _ = sel_volume(untrained, anchor, t, ref_t_only=True)
                add("sel_untrained", t, npy(ou["V"]), npy(ou["C"]), C0, npy(ou["share"]))
                oe, _ = sel_volume(equal, anchor, t, ref_t_only=True)
                add("sel_equal16", t, npy(oe["V"]), npy(oe["C"]), C0, npy(oe["share"]))
                if "sel_pass4" not in skip:
                    passes = []
                    for j in range(N_PASS):
                        aj = np.array([ep["cand"][z, min(j, k - 1)] for z in range(D)]); aj[ref] = t
                        passes.append(aj)
                    Vp, Cp = model_passes(vggt, b, bundle, passes, ref, dev)
                    add("sel_pass4", t, npy(Vp), npy(Cp), C0)
                # ---- oracle phase+rest anchors (true breathing; reference only) ----
                anchor = o["sel_phrest"][i].copy(); anchor[ref] = t
                add_anchor_stats("orc", i, anchor)
                oo, _ = sel_volume(writer, anchor, t)
                C0o = npy(oo["C0"])
                add("orc_anchor", t, npy(oo["V0"]), C0o, C0o)
                add("orc_writer", t, npy(oo["V"]), npy(oo["C"]), C0o, npy(oo["share"]))
        mean = lambda v: float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None  # noqa: E731
        res = {"cohort": ds, "subject": subj, "source": man.get("source", ds), "D": D, "targets": targets,
               "run": a.run, "control_run": a.control_run, "skip_arms": a.skip_arms, "k": k,
               "anchors": {n: {kk: float(np.mean(v)) for kk, v in r.items()} for n, r in anch.items()},
               "arms": {n: {kk: mean(v) for kk, v in r.items()} for n, r in rows.items()},
               "per_target": rows, "per_target_anchors": anch}
        os.makedirs(os.path.dirname(op), exist_ok=True)
        with open(op + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(op + ".tmp", op)                                              # never a truncated "done" file
        print(ds, subj, " ".join(f"{n}={v['psnr']:.2f}" for n, v in res["arms"].items()), flush=True)


if __name__ == "__main__":
    main()
