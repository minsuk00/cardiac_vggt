#!/usr/bin/env python
"""docs/148 counterfactual for arm P: does the swept EF follow the INPUT motion or the phi label?

Per test subject (bundles as latent/eval_vote_full.py), arm P with no frame marked, at the deployed N = 60 (all
frames of every plane; user decision 2026-12-11 — the earlier 12-frame version lives in static_in/static_seg):
  q60s  static:  every plane ONE frame (its eval_vote_full centre) repeated 60 times (no motion in the input),
                 swept over phi = q/24 (q < 24); its dynamic twin is eval_vote_full's q60 (same 60-frame input
                 path with the real frames), so no dynamic arm is re-run here
  x60   swap:    the PARTNER subject's 60-frame inputs, queried at THIS subject's 60 matched phi(ref_pos[t]);
                 partner = same cohort, opposite end of the LV-table EF ranking
If EF follows the inputs, q60s's LV curve is flat (EF ~ 0) while q60's tracks the GT, and x60's EF tracks the
partner's EF, not this subject's; an EF near this subject's GT for q60s/x60 means phi alone drives the motion.
x60 volumes are in the partner's geometry (its D, affine, masks). NIfTIs -> <out>/tasks/<cohort>_p<k>/cf60_in (+ a dump-id manifest so
evaluation/src/engine/run_seg.sh accepts the dir); LV curves are read in latent/scripts/phase_compare.py.

    python -m latent.eval_phase_static --ckpt <P best.pt> --out <dir> --task <i>
    bash evaluation/src/engine/run_seg.sh <task>/cf60_in <task>/cf60_seg
"""
import argparse
import json
import os
import tempfile
import uuid

import nibabel as nib
import numpy as np
import torch

import latent.phase_label as PL
import latent.train_trunk as TT
from latent.eval_af60_rand import P, rv
from latent.eval_vote import load_model
from latent.eval_vote_full import COHORTS, DEF_ROOT, F60, N_SWEEP, nested, subjects, task_of

K = F60


def dump_atomic(obj, path):
    """A requeue kill mid-write must not leave a truncated progress file (it would crash every restart)."""
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def table_ef(root, cohort, subj):
    lv = PL.lv_curve_rel(json.load(open(os.path.join(root, cohort, "out", subj, "manifest.json")))["rel_path"])
    return float((lv.max() - lv.min()) / lv.max())


def partner(root, cohort, allsub, subj):
    """Opposite end of the cohort's EF ranking (rank i <-> n-1-i); the middle subject of an odd cohort -> None."""
    order = sorted(allsub, key=lambda s: (table_ef(root, cohort, s), s))
    j = len(order) - 1 - order.index(subj)
    return None if order[j] == subj else order[j]


def load_subject(a, cfg, dev, cohort, subj, tmp):
    sd = os.path.join(a.root, cohort, "out", subj)
    man = json.load(open(f"{sd}/manifest.json"))
    D, dz_mm = int(man["D"]), float(man["dz_mm"])
    breath = rv.load_bundle(sd, F60, "breath")
    aff = np.diag([rv.INPLANE_MM, rv.INPLANE_MM, dz_mm, 1.0])
    content = P.load_canon(f"{sd}/mask.nii.gz", (256, 256, D), aff).transpose(2, 1, 0) > 0.5
    roi = np.asarray(nib.load(f"{sd}/mask_heart_pad10.nii.gz").dataobj) > 0.5
    g0 = nib.load(f"{sd}/gt/gt_t00.nii.gz")
    centre = np.random.default_rng(int(man["seed"])).integers(0, F60, size=D)    # = eval_vote_full's centres
    sub_tmp = os.path.join(tmp, subj); os.makedirs(sub_tmp)          # make_dataset writes tmp/one_subject.txt
    dset = rv.make_dataset(cfg, man["rel_path"], "test", sub_tmp)
    batch = rv.prepare_batch(dset, rv.name_seed(man.get("source", cohort), subj), breath, dev, dz_mm, man["scatter"])
    return dict(man=man, D=D, content=content, roi=roi, g0=g0, centre=centre, batch=batch)


@torch.no_grad()
def run(a, pred, cfg, dev, trunk, phase):
    cohort, k = task_of(a.task, a.nparts)
    allsub = subjects(a.root, cohort)
    td = os.path.join(a.out, "tasks", f"{cohort}_p{k}")
    sd_in = os.path.join(td, "cf60_in"); os.makedirs(sd_in, exist_ok=True)
    mp = os.path.join(sd_in, "ef_manifest.json")
    # sidx must be the one eval_vote_full stored: phase_compare reads these masks by it (another --root = other sidx)
    mine = allsub[k::a.nparts]
    for s in mine:
        got = json.load(open(os.path.join(td, "test", f"{s}.json")))["sidx"]
        assert got == allsub.index(s), f"{s}: sidx {allsub.index(s)} here, {got} in test/ -> wrong --root"
    pas = {s: partner(a.root, cohort, allsub, s) for s in mine}
    subs = [{"cohort": cohort, "subject": s, "sidx": allsub.index(s),
             "roi_subject": {"x60": pas[s]} if pas[s] else {}} for s in mine]     # x60 = the partner's geometry
    if not os.path.exists(mp):
        json.dump({"meta": {"method": "eval_phase_static", "dump_id": uuid.uuid4().hex}, "subjects": subs}, open(mp, "w"))
    assert json.load(open(mp))["subjects"] == subs, f"{mp} is from another run (Task114-era or other table): use a fresh --out"
    done = os.path.join(td, "cf60_done.json")
    fin = json.load(open(done)) if os.path.exists(done) else []
    for subj in mine:
        if subj in fin:
            continue
        sidx = allsub.index(subj)
        pa = pas[subj]
        with tempfile.TemporaryDirectory() as tmp:
            me = load_subject(a, cfg, dev, cohort, subj, tmp)
            lv = PL.lv_curve_rel(me["man"]["rel_path"])
            my_phis = [float(PL.phi(lv, p, phase)) for p in me["man"]["rhythm"]["ref_pos"][:F60]]
            sweep = [q / N_SWEEP for q in range(N_SWEEP)]
            arms = [("q60s", me, np.repeat(me["centre"][:, None], K, 1), sweep)]
            if pa is not None:
                other = load_subject(a, cfg, dev, cohort, pa, tmp)
                arms.append(("x60", other, nested(other["centre"], K, F60), my_phis))
            for arm, src, cand, phis in arms:
                images, z_idx, _, z_plane, frames = TT.inputs_from_batch(src["batch"], cand, dev)
                is_ref = torch.zeros(src["D"] * K, dtype=torch.bool, device=dev)
                for q, ph in enumerate(phis):
                    trunk.phi = torch.tensor(ph, device=dev)
                    v = pred(images, z_idx, is_ref, z_plane, frames)[0].float().cpu().numpy()
                    arr = (np.clip(v, 0, None) * src["content"]).astype(np.float32).transpose(2, 1, 0) * src["roi"]
                    nib.save(nib.Nifti1Image(arr, src["g0"].affine),
                             f"{sd_in}/{cohort}__s{sidx:03d}__{arm}__t{q:02d}_0000.nii.gz")
        pj = os.path.join(td, "cf60_partners.json")
        pmap = json.load(open(pj)) if os.path.exists(pj) else {}
        pmap[subj] = pa
        dump_atomic(pmap, pj)
        torch._dynamo.reset(); torch.cuda.empty_cache()
        fin.append(subj)
        dump_atomic(fin, done)
        print(cohort, subj, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=DEF_ROOT)
    ap.add_argument("--task", type=int, required=True); ap.add_argument("--nparts", type=int, default=3)
    a = ap.parse_args()
    assert a.task < len(COHORTS) * a.nparts
    dev = torch.device("cuda:0")
    pred, cfg, kind, trunk, _ = load_model(a.ckpt, dev)
    phase = json.load(open(os.path.join(os.path.dirname(a.ckpt), "args.json"))).get("phase", "off")
    assert phase != "off", "arm P only"
    run(a, pred, cfg, dev, trunk, phase)


if __name__ == "__main__":
    main()
