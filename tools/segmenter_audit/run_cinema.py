"""CineMA SAX segmentation (HF mathpluscode/CineMA, finetuned/segmentation/<ckpt>_sax) applied to
every audit input (docs/147). Runs in the disposable /tmp cinema env, NOT svr:

    HF_HOME=/tmp/$USER/hf /tmp/$USER/envs/cinema/bin/python tools/segmenter_audit/run_cinema.py \
        --ckpt mnms --seed 0

Preprocessing reproduces CineMA's documented protocol (cinema/data/mnms/preprocess.py +
cinema/segmentation/dataset.py val transforms), with ONE deliberate deviation:
  1. resample to (1.0, 1.0, 10.0) mm, linear            [cinema.data.sitk.resample_spacing_3d]
  2. crop 192 x 192 in-plane centred on a bbox          [get_center_crop_size_from_bbox]
     DEVIATION: CineMA centres on the GROUND-TRUTH LV bbox at ED. No label exists at test time,
     so we centre on the subject's eval heart ROI (mask_heart_pad10, the same ROI every method
     is cropped with). Identical crop for every condition/frame of a subject.
  3. clip to the 0.95 / 99.5 percentiles, z-normalise, rescale to [0, 1]
                                                         [clip_and_normalise_intensity_3d]
  4. x255 -> uint8 (truncating, as their preprocess writes it), ScaleIntensityd -> [0, 1]
  5. SpatialPad to (192, 192, 16), method="end"; logits = model({"sax": x})["sax"]
Back-mapping: softmax probs are un-cropped (outside = background prob 1) and resampled LINEARLY
back to the input grid (1.4 x 1.4 x dz), then argmax. CineMA labels (cinema/__init__.py:
RV=1, MYO=2, LV=3) are mapped to ours (LV=1, MYO=2, RV=3).
"""
import argparse
import os

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from cinema import ConvUNetR, LV_LABEL, MYO_LABEL, RV_LABEL
from cinema.data.sitk import (clip_and_normalise_intensity_3d, get_center_crop_size_from_bbox,
                              resample_spacing_3d)

ROOT = "/home/minsukc/vggt/scratch/eval/_segmenter_audit"
VOL = "/home/minsukc/vggt/evaluation/volumes"
SPACING = (1.0, 1.0, 10.0)
PATCH = (192, 192, 16)
TO_OURS = {LV_LABEL: 1, MYO_LABEL: 2, RV_LABEL: 3}


def to_sitk(a_xyz, spacing):
    im = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(a_xyz)).astype(np.float32))
    im.SetSpacing([float(s) for s in spacing])
    im.SetOrigin((0.0, 0.0, 0.0))
    return im


def from_sitk(im):
    return np.transpose(sitk.GetArrayFromImage(im))


def crop_box(roi_xyz, spacing):
    """(crop_lower, crop_upper) on the 1 mm grid from the ROI bbox (z: keep all slices)."""
    r = resample_spacing_3d(to_sitk(roi_xyz, spacing), is_label=True, target_spacing=SPACING)
    a = from_sitk(r) > 0.5
    nz = np.argwhere(a)
    bmin, bmax = nz.min(0), nz.max(0) + 1
    size = r.GetSize()
    lo, up = get_center_crop_size_from_bbox(bmin, bmax, size, (PATCH[0], PATCH[1], size[2]))
    return lo, up, size


@torch.no_grad()
def segment(model, vol_xyz, spacing, lo, up, dev):
    src = to_sitk(vol_xyz, spacing)
    rs = resample_spacing_3d(src, is_label=False, target_spacing=SPACING)
    cr = sitk.Crop(rs, lo, up)
    nrm = clip_and_normalise_intensity_3d(cr, intensity_range=None)
    u8 = sitk.Cast(nrm * 255, sitk.sitkUInt8)
    x = from_sitk(u8).astype(np.float32)                       # (192, 192, n)
    n = x.shape[2]
    x = (x - x.min()) / max(x.max() - x.min(), 1e-8)            # ScaleIntensityd
    # > 16 slices (z extent > 160 mm, some CMRx stacks): overlapping 16-slice windows over z,
    # softmax averaged where they overlap (CineMA's patch is 16 slices deep).
    starts = [0] if n <= PATCH[2] else sorted({0, n - PATCH[2]} | set(range(0, n - PATCH[2], PATCH[2] // 2)))
    prob = np.zeros((4, x.shape[0], x.shape[1], n), np.float32)
    cnt = np.zeros(n, np.float32)
    for s0 in starts:
        w = x[:, :, s0:s0 + PATCH[2]]
        xp = np.zeros(PATCH, np.float32)
        xp[:w.shape[0], :w.shape[1], :w.shape[2]] = w           # SpatialPadd method="end"
        t = torch.from_numpy(xp)[None, None].to(dev)
        logits = model({"sax": t})["sax"]                       # (1, 4, 192, 192, 16)
        prob[..., s0:s0 + w.shape[2]] += torch.softmax(logits.float(), 1)[0, :, :w.shape[0], :w.shape[1], :w.shape[2]].cpu().numpy()
        cnt[s0:s0 + w.shape[2]] += 1
    prob /= cnt
    # un-crop into the 1 mm grid
    full = np.zeros((4,) + tuple(rs.GetSize()), np.float32)
    full[0] = 1.0
    sl = tuple(slice(lo[i], rs.GetSize()[i] - up[i]) for i in range(3))
    full[(slice(None),) + sl] = prob
    # resample each class prob back onto the input grid
    out = []
    for c in range(4):
        pc = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(full[c])))
        pc.CopyInformation(rs)
        back = sitk.Resample(pc, src, sitk.Transform(), sitk.sitkLinear, 0.0 if c else 1.0)
        out.append(from_sitk(back))
    lab = np.argmax(np.stack(out), 0)
    res = np.zeros(lab.shape, np.uint8)
    for k, v in TO_OURS.items():
        res[lab == k] = v
    return res, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="mnms", choices=["mnms", "acdc", "mnms2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-inputs", action="store_true", help="also save the 192^2 model input")
    ap.add_argument("--center", default="roi", choices=["roi", "expert_lv"],
                    help="expert_lv = CineMA's own protocol (crop on the expert ED LV bbox; uses the "
                         "label, so NOT deployable) — run on gtfull/gtroi only, to measure what the "
                         "ROI-centred deviation costs")
    ap.add_argument("--set", default="main",
                    help="main | af12 = inputs_af12/ (paper cohort, pseudo-truth only; build_af12_inputs.py) | "
                         "vote<ARM> = latent-fusion vote arm volumes in /tmp (extract_vote.sh, build_vote_manifest.py)")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th manifest row from i")
    ap.add_argument("--zflip", default="auto", choices=["auto", "yes", "no"],
                    help="feed slices base-first (CineMA's raw order; our canonical is apex-at-z0). "
                         "auto = yes for acdc (measured: ~0.10 mean Dice lost without it), no for mnms "
                         "(measured insensitive; the mnms run was made without it).")
    args = ap.parse_args()
    zflip = (args.ckpt == "acdc") if args.zflip == "auto" else args.zflip == "yes"
    print(f"ckpt={args.ckpt} center={args.center} zflip={zflip}", flush=True)
    dev = torch.device("cuda")
    model = ConvUNetR.from_finetuned(
        repo_id="mathpluscode/CineMA",
        model_filename=f"finetuned/segmentation/{args.ckpt}_sax/{args.ckpt}_sax_{args.seed}.safetensors",
        config_filename=f"finetuned/segmentation/{args.ckpt}_sax/config.yaml").to(dev).eval()
    sfx = "" if args.set == "main" else f"_{args.set}"
    out = f"{ROOT}/seg_cinema_{args.ckpt}_s{args.seed}" + ("_lvcenter" if args.center == "expert_lv" else "") + sfx
    os.makedirs(out, exist_ok=True)
    man = pd.read_csv(f"{ROOT}/inputs{sfx}_manifest.csv")
    if args.center == "expert_lv":
        man = man[man.cond.isin(["gtfull", "gtroi"])]
    si, sn = (int(v) for v in args.shard.split("/"))
    man = man.iloc[si::sn]
    if args.limit:
        man = man.head(args.limit)
    vote = "inp" in man.columns          # vote sets: explicit input/ROI paths, one seg subdir per task
    boxes = {}
    done = 0
    for _, r in man.iterrows():
        dst = f"{out}/{r.task}/{r.case}.nii.gz" if vote else f"{out}/{r.case}.nii.gz"
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im = nib.load(r.inp if vote else f"{ROOT}/inputs{sfx}/{r.case}_0000.nii.gz")
        sp = tuple(float(s) for s in im.header.get_zooms()[:3])
        key = (r.cohort, r.id)               # af60 / hrv60 bundles of one subject have their own ROI file
        if key not in boxes:
            if args.center == "expert_lv":
                roi = np.asarray(nib.load(f"{ROOT}/aligned/{r.id}/lab_ED.nii.gz").dataobj) == 1
            elif vote:
                roi = np.asarray(nib.load(r.roi).dataobj)
            else:
                roi = np.asarray(nib.load(f"{VOL}/{r.cohort}/out/{r.id}/mask_heart_pad10.nii.gz").dataobj)
            boxes[key] = crop_box(roi.astype(np.float32), sp)
        lo, up, _ = boxes[key]
        vol = np.asarray(im.dataobj, np.float32)
        if zflip:   # our apex-at-z0 -> CineMA's raw base-first order, then flip the label back
            lab, x = segment(model, vol[:, :, ::-1].copy(), sp, lo, up, dev)
            lab = lab[:, :, ::-1].copy()
        else:
            lab, x = segment(model, vol, sp, lo, up, dev)
        tmp = f"{os.path.dirname(dst)}/.{r.case}.tmp.nii.gz"
        nib.save(nib.Nifti1Image(lab, im.affine), tmp)
        os.replace(tmp, dst)
        if args.save_inputs:
            os.makedirs(f"{out}_modelinput", exist_ok=True)
            nib.save(nib.Nifti1Image(x, np.eye(4)), f"{out}_modelinput/{r.case}.nii.gz")
        done += 1
        if done % 200 == 0:
            print(f"{done} segmented", flush=True)
    n = sum(f.endswith(".nii.gz") and not f.startswith(".") for _, _, fs in os.walk(out) for f in fs)
    print(f"done: {n} segs in {out} (manifest {len(man)})")


if __name__ == "__main__":
    main()
