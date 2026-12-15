#!/usr/bin/env python
"""Evaluate a trained multi-frame writer on af60/hrv60 bundles (docs/134), against the one-frame
baselines, all through the same frozen CardioStitch trunk and the same native-256 splat:

  sel_anchor     current selector (docs/130, B_roi_20k best.pt) picks one frame per plane; anchors only
  sel_writer     same anchors + writer over all frames of every plane (top-k by writer score kept)
  orc_anchor     oracle phase+rest one-frame pick (true phase within 0.5, min |dz|); anchors only
  orc_writer     same oracle anchors + writer
  (+ the duplicate-control writer if --control-run is given, on selector anchors)

Targets: every --step-th reference frame (default 5 -> 12 per bundle). Metrics per target: heart PSNR
(mask_heart_pad10 ∩ mask, unit peak), hole fraction (plain coverage < 0.5 in that mask), sharpness
(heart gradient energy / GT's), and the share of heart splat weight from non-anchor frames.
Writes <out>/<cohort>/<subject>.json (skips existing).

    python tools/writer/eval_writer.py --run scratch/writer/runs/<name> --out temp/writer/eval/<name>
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
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
import oracle_probe as P                                                          # noqa: E402
from frame_selector.model import FrozenPatchEmbed                                 # noqa: E402
from frame_selector.predict import embed_all, load_selector, select_from_tokens   # noqa: E402
from writer.model import Writer                                                   # noqa: E402
from writer.train import run_writer                                               # noqa: E402
from writer import train as WT                                                    # noqa: E402

rv = P.rv
SEL_RUN = os.path.join(ROOT, "scratch", "framesel", "runs", "B_roi_20k")


def load_writer(run, dev, ckpt="last.pt"):
    # last.pt by default: best.pt is chosen by the in-training val, which for --cand-source phase
    # runs is the LEAKY true-phase val (docs/134), so it is not a trustworthy selection rule.
    ck = torch.load(os.path.join(run, ckpt), map_location=dev)
    a = ck["args"]
    w = Writer(dim=a["dim"], depth=a["depth"], patch_score=a.get("patch_score", False)).to(dev).eval()
    w.load_state_dict(ck["model"])
    return w, a


@torch.no_grad()
def writer_volume(vggt, emb, writer, b, bundle, anchor, k, dev):
    """Pass 1: writer over ALL frames of every plane -> scores; keep the anchor + top k-1 others per
    plane; pass 2: writer on those k (the frame count it was trained with) -> volume."""
    D, Fn = bundle.shape[1], bundle.shape[0]
    allc = np.stack([[anchor[z]] + [f for f in range(Fn) if f != anchor[z]] for z in range(D)])
    o1 = run_writer(vggt, emb, writer, b, {"bundle": bundle, "anchor": anchor, "cand": allc}, dev, train=False)
    s = o1["score"].view(D, Fn)[:, 1:]
    top = s.topk(k - 1, dim=1).indices.cpu().numpy() + 1
    cand = np.concatenate([allc[:, :1], np.take_along_axis(allc, top, 1)], 1)
    return run_writer(vggt, emb, writer, b, {"bundle": bundle, "anchor": anchor, "cand": cand}, dev, train=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--control-run", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects-glob", default=os.path.join(ROOT, "scratch", "interp", "eval60", "*_*60", "out", "*"))
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--cand", choices=["writer", "selector"], default="selector",
                    help="selector: writer candidates = the docs/130 selector's top-k (what the writer is trained "
                         "on with --cand-source selector; also the best honest val, docs/134); writer: 2-pass")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    vggt, cfg = rv.load_model_from_run(os.path.join(ROOT, P.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    emb = FrozenPatchEmbed(vggt).to(dev)
    sel = load_selector(SEL_RUN, dev)
    writer, wa = load_writer(a.run, dev)
    ctrl = load_writer(a.control_run, dev)[0] if a.control_run else None
    k = int(wa["k"])
    sdirs = sorted(d for d in glob.glob(a.subjects_glob) if os.path.exists(f"{d}/manifest.json"))[a.shard::a.nshard]
    for sd in sdirs:
        ds, subj = sd.split("/")[-3], sd.split("/")[-1]
        op = os.path.join(a.out, ds, f"{subj}.json")
        if os.path.exists(op):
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
        o_disp = P.oracle_tables(man, [0])["disp"]                              # (D, F, 3) dz, dy, dx mm
        tok = embed_all(emb, breath_np, dev)
        sel_tab = select_from_tokens(sel, tok, ref, dz)                          # (F, D)
        if a.cand != "selector":
            del tok
        pos = np.asarray(man["rhythm"]["pos_per_plane"], float)
        ref_pos = np.asarray(man["rhythm"]["ref_pos"], float)
        rows = {}

        def sel_volume(wr, anchor, t):
            """Writer on the selector's top-k candidates for query frame t; the plane anchors are
            `anchor` (kept as candidate 0, removed from the rest of the list if present)."""
            ep = {"bundle": bundle, "anchor": anchor.copy(), "ref": ref, "f_ref": t, "dz": dz, "pos": pos,
                  "disp": o_disp, "target": ref_pos[t], "tok_all": tok}
            ep = WT.selector_candidates(sel, emb, ep, k, dev)
            for z in range(D):
                if ep["cand"][z, 0] != anchor[z]:
                    rest = [f for f in ep["cand"][z] if f != anchor[z]][:k - 1]
                    ep["cand"][z] = [anchor[z]] + rest
            ep["anchor"] = anchor.copy()
            return WT.run_writer(vggt, emb, wr, b, ep, dev, train=False)

        def add(name, t, V, C, share=None):
            r = rows.setdefault(name, {"psnr": [], "hole": [], "sharp": [], "share": []})
            r["psnr"].append(P.psnr(V, gt[t], m, content)); r["hole"].append(float((C[m] < 0.5).mean()))
            r["sharp"].append(P.sharp(np.clip(V, 0, None) * content, m) / max(P.sharp(gt[t], m), 1e-9))
            if share is not None:
                r["share"].append(float(share[m].mean()))

        with tempfile.TemporaryDirectory() as tmp:
            dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
            seq = rv.name_seed(man.get("source", ds), subj)
            b = dset.get_data(seq_index=seq, img_per_seq=dset.num_slices)
            b.pop("images", None); b.pop("images_splat", None)
            sel_err = []
            for i, t in enumerate(targets):
                for nm, anchor in (("sel", sel_tab[t].copy()), ("orc", o["sel_phrest"][i].copy())):
                    anchor[ref] = t
                    if a.cand == "selector":
                        out = sel_volume(writer, anchor, t)
                    else:
                        out = writer_volume(vggt, emb, writer, b, bundle, anchor, k, dev)
                    add(f"{nm}_anchor", t, out["V0"].cpu().numpy(), out["C0"].cpu().numpy())
                    add(f"{nm}_writer", t, out["V"].cpu().numpy(), out["C"].cpu().numpy(), out["share"].cpu().numpy())
                    if ctrl is not None and nm == "sel":
                        oc = writer_volume(vggt, emb, ctrl, b, bundle, anchor, k, dev)
                        add("sel_control", t, oc["V"].cpu().numpy(), oc["C"].cpu().numpy(), oc["share"].cpu().numpy())
                zz = [z for z in range(D) if z != ref]
                sel_err.append(float(np.mean([o["dphi"][i, z, sel_tab[t][z]] for z in zz])))
        res = {"cohort": ds, "subject": subj, "targets": targets, "selector_phase_err": float(np.mean(sel_err)),
               "arms": {n: {kk: float(np.mean(v)) if v else None for kk, v in r.items()} for n, r in rows.items()},
               "per_target": rows}
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump(res, open(op, "w"), indent=1)
        print(ds, subj, " ".join(f"{n}={v['psnr']:.2f}" for n, v in res["arms"].items()), flush=True)


if __name__ == "__main__":
    main()
