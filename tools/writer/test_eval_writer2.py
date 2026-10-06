#!/usr/bin/env python
"""Invariant + fault-injection checks for tools/writer/eval_writer2.py on ONE bundle (goal step 2iv).
Each check must PASS on the real code and the paired fault must FAIL (so the check can fire):
  1. model_passes with a single pass == run_writer's anchors-only V0 (same trunk path, same splat)
     fault: model_passes with the anchors' frames shifted by one -> differs
  2. dup candidates: every candidate == the anchor; the dup volume differs from the real-cands one
  3. 2-pass with the writer's argmax forced to the anchor == 1-pass (same anchors -> same volume)
  4. ssim_slices(V, V) == 1 and < 1 for a blurred copy; psnr_holes is computed on C0<0.5 voxels
     only (equal to full-mask PSNR when C0 is forced to 0 everywhere, differs otherwise)
  5. fill composite: th=0 -> anchors-only volume; th>max(C0) -> writer volume (coverage can exceed 1)
    python tools/writer/test_eval_writer2.py --run temp/writer/snap_recon_only
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tools", "writer"), ROOT]
import oracle_probe as P                                                          # noqa: E402
from eval_writer import SEL_RUN, load_writer                                      # noqa: E402
from eval_writer2 import model_passes, ssim_slices                                # noqa: E402
from frame_selector.model import FrozenPatchEmbed                                 # noqa: E402
from frame_selector.predict import embed_all, load_selector, select_from_tokens   # noqa: E402
from writer import train as WT                                                    # noqa: E402
from writer.model import Writer                                                   # noqa: E402

rv = P.rv
SD = os.path.join(ROOT, "scratch", "interp", "eval60", "acdc_af60", "out", "ACDC_patient102")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "temp", "writer", "snap_recon_only"))
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    vggt, cfg = rv.load_model_from_run(os.path.join(ROOT, P.VGGT_CKPT), device=dev)
    vggt.eval().requires_grad_(False)
    emb = FrozenPatchEmbed(vggt).to(dev)
    sel = load_selector(SEL_RUN, dev)
    writer, wa = load_writer(a.run, dev)
    k = int(wa["k"])
    man = json.load(open(f"{SD}/manifest.json"))
    Fn, D, dz = len(man["rhythm"]["ref_pos"]), int(man["D"]), float(man["dz_mm"])
    ref = int(man["scatter"]["ref_plane"])
    breath_np = rv.load_bundle(SD, Fn, "breath"); gt = rv.load_bundle(SD, Fn, "gt")
    bundle = torch.from_numpy(breath_np).to(dev)
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz, 1.0]); shp = (256, 256, D)
    content = P.load_canon(f"{SD}/mask.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    heart = P.load_canon(f"{SD}/mask_heart_pad10.nii.gz", shp, aff).transpose(2, 1, 0) > 0.5
    m = heart & content
    t = 5
    o = P.oracle_tables(man, [t])
    tok = embed_all(emb, breath_np, dev)
    sel_tab = select_from_tokens(sel, tok, ref, dz)
    pos = np.asarray(man["rhythm"]["pos_per_plane"], float); ref_pos = np.asarray(man["rhythm"]["ref_pos"], float)
    anchor = sel_tab[t].copy(); anchor[ref] = t
    results = []

    def check(name, ok, fault_fires):
        results.append((name, bool(ok), bool(fault_fires)))
        print(f"{'PASS' if ok and fault_fires else 'FAIL'} {name}: check={ok} fault_fires={fault_fires}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        dset = rv.make_dataset(cfg, man["rel_path"], "test", tmp)
        b = dset.get_data(seq_index=rv.name_seed(man.get("source", "acdc"), "ACDC_patient102"), img_per_seq=dset.num_slices)
        b.pop("images", None); b.pop("images_splat", None)

        def sel_volume(wr, anc, dup=False, ref_t_only=False):
            # mirror of eval_writer2.main's sel_volume (same reorder / dup / ref_t_only rules)
            ep = {"bundle": bundle, "anchor": anc.copy(), "ref": ref, "f_ref": t, "dz": dz, "pos": pos,
                  "disp": o["disp"], "target": ref_pos[t], "tok_all": tok}
            ep = WT.selector_candidates(sel, emb, ep, k, dev)
            for z in range(D):
                if ep["cand"][z, 0] != anc[z]:
                    rest = [f for f in ep["cand"][z] if f != anc[z]][:k - 1]
                    ep["cand"][z] = [anc[z]] + rest
            if dup:
                ep["cand"][:, 1:] = ep["cand"][:, :1]
            if ref_t_only:
                ep["cand"][ref, :] = t
            ep["anchor"] = anc.copy()
            with torch.no_grad():
                return WT.run_writer(vggt, emb, wr, b, ep, dev, train=False), ep

        out, ep = sel_volume(writer, anchor)
        V0, C0, V = out["V0"].cpu().numpy(), out["C0"].cpu().numpy(), out["V"].cpu().numpy()
        # 1. single pass == anchors-only
        V1, _ = model_passes(vggt, b, bundle, [anchor], ref, dev)
        d1 = float(np.abs(V1.cpu().numpy() - V0).max())
        bad = (anchor + 1) % Fn; bad[ref] = t
        Vb, _ = model_passes(vggt, b, bundle, [bad], ref, dev)
        db = float(np.abs(Vb.cpu().numpy() - V0).max())
        print(f"  1: |pass1 - V0|max={d1:.2e}, shifted-anchors diff={db:.2e}")
        check("model_passes single pass == V0", d1 < 1e-4, db > 1e-2)
        # 2. dup
        od, epd = sel_volume(writer, anchor, dup=True)
        alleq = bool((epd["cand"] == epd["cand"][:, :1]).all())
        dd = float(np.abs(od["V"].cpu().numpy() - V).max())
        print(f"  2: all cands == anchor: {alleq}; |dup - real|max={dd:.2e}")
        check("dup candidates are anchor copies and change the volume", alleq, dd > 1e-2)
        # 3. 2-pass with argmax == anchor reproduces 1-pass
        a2 = np.array([ep["cand"][z, 0] for z in range(D)]); a2[ref] = t
        o2, _ = sel_volume(writer, a2)
        d3 = float(np.abs(o2["V"].cpu().numpy() - V).max())
        s = out["score"].view(D, k).argmax(1).cpu().numpy()
        a3 = np.array([ep["cand"][z, s[z]] for z in range(D)]); a3[ref] = t
        o3, _ = sel_volume(writer, a3)
        d3b = float(np.abs(o3["V"].cpu().numpy() - V).max())
        nre = int((a3 != anchor).sum())
        print(f"  3: |2pass(anchor) - 1pass|max={d3:.2e}; real 2-pass diff={d3b:.2e}; planes re-anchored={nre}")
        check("2-pass with argmax=anchor == 1-pass (fault: real re-anchor changes V)", d3 < 1e-4, nre > 0 and d3b > 1e-2)
        # 3b. the naive arms' reference plane = frame t only; equivalent to copies of t (coverage division)
        oe, epe = sel_volume(Writer(anchor_score_init=0.0).to(dev).eval(), anchor, ref_t_only=True)
        oe1, _ = sel_volume(Writer(anchor_score_init=0.0).to(dev).eval(), anchor, ref_t_only=False)
        refonly = bool((epe["cand"][ref] == t).all())
        d3c = float(np.abs(oe["V"].cpu().numpy() - oe1["V"].cpu().numpy()).max())
        print(f"  3b: ref-plane cands all == t: {refonly}; |equal16(ref t only) - equal16(random ref cands)|max={d3c:.2e}")
        check("naive arms keep the reference plane at frame t", refonly, d3c > 1e-2)
        # 4. ssim / psnr_holes
        Vc = np.clip(V, 0, None) * content
        s_same = ssim_slices(Vc, Vc, m); s_blur = ssim_slices(gaussian_filter(Vc, 2.0), Vc, m)
        mh = m & (C0 < 0.5)
        p_full = P.psnr(Vc, gt[t], m, content); p_holes = P.psnr(Vc, gt[t], mh, content)
        p_zero = P.psnr(Vc, gt[t], m & (np.zeros_like(C0) < 0.5), content)
        print(f"  4: ssim(V,V)={s_same:.4f} ssim(blur,V)={s_blur:.4f}; psnr full={p_full:.2f} holes={p_holes:.2f} "
              f"(C0 forced 0 -> {p_zero:.2f}); hole voxels={int(mh.sum())}/{int(m.sum())}")
        check("ssim identity==1 and blur<1", abs(s_same - 1) < 1e-6, s_blur < 0.99)
        check("psnr_holes restricted to C0<0.5 voxels", abs(p_zero - p_full) < 1e-9, abs(p_holes - p_full) > 1e-3)
        # 5. fill composite limits
        # coverage is an accumulated trilinear weight, so it can exceed 1: the "writer" limit is th > max(C0)
        f0 = np.where(C0 >= 0.0, V0, V); f1 = np.where(C0 >= C0.max() + 1, V0, V)
        print(f"  5: |fill(th=0) - V0|max={np.abs(f0 - V0).max():.2e}; |fill(th>maxC0={C0.max():.2f}) - V|max={np.abs(f1 - V).max():.2e}")
        check("fill composite limits", np.abs(f0 - V0).max() == 0 and np.abs(f1 - V).max() == 0,
              np.abs(np.where(C0 >= 0.5, V0, V) - V).max() > 1e-3)
    ok = all(r[1] and r[2] for r in results)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
