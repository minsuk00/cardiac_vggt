"""Step 2/3 of the EF/Dice chain with CineMA-acdc (docs/147 §10, the EF/volume segmenter from
2026-12-11). Called by run_seg.sh when SEG_CFG=cinema_acdc; runs in the disposable cinema env
(cinema_env.sh), NOT svr.

    python evaluation/src/engine/seg_cinema.py <input_dir> <seg_dir>

<input_dir> = an ef_dice.py-style dump: <cohort>__s<sidx>__<arm>__t<tt>_0000.nii.gz (cine x heart
ROI) + ef_manifest.json ({"subjects": [{"cohort", "sidx", "subject", ...}]}). Writes
<seg_dir>/<same name without _0000>.nii.gz, labels LV=1, MYO=2, RV=3 (ef_dice.py's).

Protocol = tools/segmenter_audit/run_cinema.py (the audited one, docs/147 §5-§13), unchanged:
resample to 1 x 1 x 10 mm, 192 x 192 crop centred on the subject's mask_heart_pad10 bbox (one crop
per subject, shared by every arm/frame), percentile clip + z-norm, slices fed base-first (zflip),
16-slice windows with softmax averaging for deeper stacks, probabilities resampled back linearly.
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
from cinema import ConvUNetR, LV_LABEL, MYO_LABEL, RV_LABEL
from cinema.data.sitk import (clip_and_normalise_intensity_3d, get_center_crop_size_from_bbox,
                              resample_spacing_3d)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SPACING = (1.0, 1.0, 10.0)
PATCH = (192, 192, 16)
TO_OURS = {LV_LABEL: 1, MYO_LABEL: 2, RV_LABEL: 3}
ROI = "mask_heart_pad10.nii.gz"
# Cohort roots searched for <cohort>/out/<subject>/mask_heart_pad10 (eval harness first, then the
# latent-fusion eval60 bundles). Override with CINEMA_ROI_ROOTS=dir1:dir2.
ROOTS = os.environ.get("CINEMA_ROI_ROOTS", ":".join([
    f"{REPO}/evaluation/volumes", f"{REPO}/temp/owned1/eval60_full", f"{REPO}/scratch/interp/eval60"])).split(":")


def to_sitk(a_xyz, spacing):
    im = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(a_xyz)).astype(np.float32))
    im.SetSpacing([float(s) for s in spacing])
    im.SetOrigin((0.0, 0.0, 0.0))
    return im


def from_sitk(im):
    return np.transpose(sitk.GetArrayFromImage(im))


def crop_box(roi_xyz, spacing):
    r = resample_spacing_3d(to_sitk(roi_xyz, spacing), is_label=True, target_spacing=SPACING)
    nz = np.argwhere(from_sitk(r) > 0.5)
    size = r.GetSize()
    return get_center_crop_size_from_bbox(nz.min(0), nz.max(0) + 1, size, (PATCH[0], PATCH[1], size[2]))


def segment(model, vol_xyz, spacing, lo, up, dev):
    src = to_sitk(vol_xyz, spacing)
    rs = resample_spacing_3d(src, is_label=False, target_spacing=SPACING)
    nrm = clip_and_normalise_intensity_3d(sitk.Crop(rs, lo, up), intensity_range=None)
    x = from_sitk(sitk.Cast(nrm * 255, sitk.sitkUInt8)).astype(np.float32)
    n = x.shape[2]
    x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
    starts = [0] if n <= PATCH[2] else sorted({0, n - PATCH[2]} | set(range(0, n - PATCH[2], PATCH[2] // 2)))
    prob = np.zeros((4, x.shape[0], x.shape[1], n), np.float32)
    cnt = np.zeros(n, np.float32)
    for s0 in starts:
        w = x[:, :, s0:s0 + PATCH[2]]
        xp = np.zeros(PATCH, np.float32)
        xp[:w.shape[0], :w.shape[1], :w.shape[2]] = w
        logits = model({"sax": torch.from_numpy(xp)[None, None].to(dev)})["sax"]
        prob[..., s0:s0 + w.shape[2]] += torch.softmax(logits.float(), 1)[0, :, :w.shape[0], :w.shape[1], :w.shape[2]].cpu().numpy()
        cnt[s0:s0 + w.shape[2]] += 1
    prob /= cnt
    full = np.zeros((4,) + tuple(rs.GetSize()), np.float32)
    full[0] = 1.0
    full[(slice(None),) + tuple(slice(lo[i], rs.GetSize()[i] - up[i]) for i in range(3))] = prob
    out = []
    for c in range(4):
        pc = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(full[c])))
        pc.CopyInformation(rs)
        out.append(from_sitk(sitk.Resample(pc, src, sitk.Transform(), sitk.sitkLinear, 0.0 if c else 1.0)))
    lab = np.argmax(np.stack(out), 0)
    res = np.zeros(lab.shape, np.uint8)
    for k, v in TO_OURS.items():
        res[lab == k] = v
    return res


def roi_path(cohort, subject):
    for r in ROOTS:
        p = os.path.join(r, cohort, "out", subject, ROI)
        if os.path.isfile(p):
            return p
    sys.exit(f"seg_cinema: no {ROI} for {cohort}/{subject} under {ROOTS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("seg_dir")
    a = ap.parse_args()
    # Two input layouts. ef_dice dump: ef_manifest.json + <cohort>__s<sidx>__<arm>__t<tt>_0000, ROI from
    # the cohort bundle. Training EF val (training/monitor/ef_eval.py): <subject>_t<tt>_0000 with the
    # subject's canonical heart ROI written next to it as <subject>_roi.nii.gz.
    dump = os.path.isfile(os.path.join(a.input_dir, "ef_manifest.json"))
    who = {}
    if dump:
        man = json.load(open(os.path.join(a.input_dir, "ef_manifest.json")))
        subs = man["subjects"] if isinstance(man, dict) else man
        who = {(s["cohort"], int(s["sidx"])): s for s in subs}
    files = sorted(f for f in os.listdir(a.input_dir) if f.endswith("_0000.nii.gz"))
    os.makedirs(a.seg_dir, exist_ok=True)
    dev = torch.device("cuda")
    model = ConvUNetR.from_finetuned(
        repo_id="mathpluscode/CineMA",
        model_filename="finetuned/segmentation/acdc_sax/acdc_sax_0.safetensors",
        config_filename="finetuned/segmentation/acdc_sax/config.yaml").to(dev).eval()
    boxes, done, skipped = {}, 0, 0
    for f in files:
        dst = os.path.join(a.seg_dir, f.replace("_0000.nii.gz", ".nii.gz"))
        if os.path.exists(dst):
            continue
        stem = f[:-len("_0000.nii.gz")]
        if dump:
            cohort, s, arm, _t = stem.split("__")
            ent = who.get((cohort, int(s[1:])))
            if ent is None:
                sys.exit(f"seg_cinema: {f} has no ef_manifest entry")
            # optional per-arm "roi_subject": volumes in another subject's geometry (eval_phase_static x60)
            key = (cohort, ent.get("roi_subject", {}).get(arm, ent["subject"]))
            rp = None
        else:
            key = stem.rsplit("_t", 1)[0]
            rp = os.path.join(a.input_dir, f"{key}_roi.nii.gz")
            if not os.path.isfile(rp):   # training EF: one subject without a ROI is skipped, not fatal
                print(f"[seg_cinema] WARNING: no {rp}; skipping {f}", flush=True)
                skipped += 1
                continue
        im = nib.load(os.path.join(a.input_dir, f))
        sp = tuple(float(v) for v in im.header.get_zooms()[:3])
        if key not in boxes:
            if dump:
                rp = roi_path(*key)
            roi = np.asarray(nib.load(rp).dataobj).astype(np.float32)
            if roi.sum() == 0:
                sys.exit(f"seg_cinema: empty ROI {rp}")
            boxes[key] = crop_box(roi, sp)
        lo, up = boxes[key]
        vol = np.asarray(im.dataobj, np.float32)
        with torch.no_grad():   # zflip: our apex-at-z0 -> CineMA's base-first order, label flipped back
            lab = segment(model, vol[:, :, ::-1].copy(), sp, lo, up, dev)[:, :, ::-1].copy()
        tmp = os.path.join(a.seg_dir, "." + os.path.basename(dst))
        nib.save(nib.Nifti1Image(lab, im.affine), tmp)
        os.replace(tmp, dst)
        done += 1
        if done % 500 == 0:
            print(f"[seg_cinema] {done} segmented", flush=True)
    n = sum(f.endswith(".nii.gz") and not f.startswith(".") for f in os.listdir(a.seg_dir))
    print(f"[seg_cinema] {n} segs in {a.seg_dir} ({len(files)} inputs, {skipped} skipped for a missing ROI)")
    if n < len(files) - skipped:
        sys.exit("seg_cinema: fewer segs than inputs")


if __name__ == "__main__":
    main()
