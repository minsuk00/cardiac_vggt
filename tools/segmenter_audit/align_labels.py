"""Step 1 of the segmenter audit (docs/147): bring the EXPERT ED/ES labels of every test-split
ACDC / M&Ms subject into the exact canonical frame of its scored `cine_gt`.

The chain is the same code path the training cache and the eval bundle use:
    native 4D frame --(convert_to_sax_layout reframe: permute+flip, LPS-stamped affine)-->
    --(preprocess.get_canonical_transforms: Orientationd LPS, Spacingd 1.4x1.4x(native dz),
       ResizeWithPadOrCropd 256x256, phase_00(=ED) percentile normalisation)--> canonical (X,Y,Z)
Images use bilinear, labels nearest. The NATIVE ED/ES frames are converted directly, so the ES
label lands on its own image even when ES is not on the 12-phase grid.

Proof of alignment (hard asserts, per subject):
  * the re-framed native ED frame == the on-disk sax_frame_00 (bit-exact), and
  * the canonical ED image == cine_gt[..., 0] (and ES == cine_gt[..., j] when ES is on-grid),
    to float16 storage precision.
Labels follow the identical transforms, so they inherit that alignment.

Label maps -> ours (LV=1, MYO=2, RV=3, = ef_dice.py / Task114):
  ACDC  README: 1 RV, 2 MYO, 3 LV         M&Ms README: 1 LV, 2 MYO, 3 RV
  verified empirically below (LV is the label most enclosed by MYO).

Usage (svr env):  python tools/segmenter_audit/align_labels.py [--limit N] [--inject-fault ID]
"""
import argparse
import json
import os
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.transforms import (Compose, EnsureChannelFirstd, LoadImaged, Orientationd,
                              ResizeWithPadOrCropd, Spacingd)
from scipy.ndimage import binary_dilation

from training.data.preprocess import (TARGET_SHAPE, TARGET_SPACING, AddOnesMaskD,
                                      ScaleIntensityByT0PercentilesD)

REPO = "/home/minsukc/vggt"
DATA = f"{REPO}/scratch/data"
VOL = f"{REPO}/evaluation/volumes"
OUT = f"{REPO}/scratch/eval/_segmenter_audit/aligned"
SRC_TO_OURS = {"ACDC": {1: 3, 2: 2, 3: 1}, "MNMs": {1: 1, 2: 2, 3: 3}}
COHORT = {"ACDC": "acdc", "MNMs": "mnms"}
LV, MYO, RV = 1, 2, 3


def test_subjects():
    m = pd.read_csv(f"{REPO}/training/splits/manifest.csv")
    m = m[(m.split_curated_v2 == "test") & m.source.isin(["ACDC", "MNMs"])]
    return m.sort_values("id").reset_index(drop=True)


def native_labels(row, meta):
    """(ed_label, es_label) native (X,Y,Z) arrays in the SOURCE label convention."""
    src = os.path.join(DATA, meta["source_file"])
    ed, es = meta["ed_native"], meta["es_native"]
    if row.source == "ACDC":
        d = os.path.dirname(src)
        pid = os.path.basename(d)
        get = lambda f: np.asarray(nib.load(f"{d}/{pid}_frame{f + 1:02d}_gt.nii.gz").dataobj)
        # voxel volume from header ZOOMS: ACDC *_gt affines are identity (det 1), zooms are real
        z = nib.load(f"{d}/{pid}_frame{ed + 1:02d}_gt.nii.gz").header.get_zooms()[:3]
        return get(ed), get(es), float(np.prod(z))
    gt = nib.load(src.replace("_sa.nii.gz", "_sa_gt.nii.gz"))
    a = np.asarray(gt.dataobj)
    return a[..., ed], a[..., es], float(np.prod(gt.header.get_zooms()[:3]))


def reframe(vol, meta):
    perm = [1, 0, 2] if meta["reframe"]["swapped_inplane"] else [0, 1, 2]
    out = np.transpose(vol, perm)
    for ax, f in enumerate(meta["reframe"]["flips"]):
        if f:
            out = np.flip(out, axis=ax)
    return np.ascontiguousarray(out)


def lps_affine(shape_xyz, spacing_xyz):  # identical to tools/convert_to_sax_layout.py
    sx, sy, sz = spacing_xyz
    A = np.diag([-sx, -sy, sz, 1.0]).astype(np.float64)
    A[:3, 3] = -A[:3, :3] @ ((np.asarray(shape_xyz, float) - 1) / 2.0)
    return A


def remap(lab, source):
    # M&Ms *_sa_gt are stored float with a scl_slope (values 1.00000002 ...): round first.
    assert np.abs(lab - np.round(lab)).max() < 1e-3, "non-integer label values"
    lab = np.round(lab).astype(np.int64)
    out = np.zeros(lab.shape, np.uint8)
    for s, o in SRC_TO_OURS[source].items():
        out[lab == s] = o
    if set(np.unique(lab).tolist()) - {0, 1, 2, 3}:
        raise ValueError(f"unexpected label values {np.unique(lab)}")
    return out


def enclosure_by_myo(lab):
    """Fraction of each label's outer 1-voxel shell (in-plane) that is MYO. LV ~1, RV << 1."""
    st = np.zeros((3, 3, 1), bool); st[:, :, 0] = True
    r = {}
    for L in (LV, RV):
        m = lab == L
        if m.sum() == 0:
            r[L] = float("nan"); continue
        shell = binary_dilation(m, st) & ~m
        r[L] = float((lab[shell] == MYO).mean())
    return r


def canonical(img_ed, img_es, lab_ed, lab_es, aff, tmp):
    keys_img, keys_lab = ["phase_00", "img_es"], ["lab_ed", "lab_es"]
    d = {}
    for k, a in zip(keys_img + keys_lab, [img_ed, img_es, lab_ed, lab_es]):
        p = f"{tmp}/{k}.nii.gz"
        nib.save(nib.Nifti1Image(a, aff), p)
        d[k] = p
    allk = keys_img + keys_lab
    sp = keys_img + keys_lab + ["content_mask"]
    t = Compose([
        LoadImaged(keys=allk, image_only=True),
        EnsureChannelFirstd(keys=allk),
        AddOnesMaskD(ref_key="phase_00", output_key="content_mask"),
        Orientationd(keys=sp, axcodes="LPS"),
        Spacingd(keys=sp, pixdim=TARGET_SPACING,
                 mode=["bilinear", "bilinear", "nearest", "nearest", "nearest"]),
        ResizeWithPadOrCropd(keys=sp, spatial_size=TARGET_SHAPE, mode="constant", value=0),
        ScaleIntensityByT0PercentilesD(keys=keys_img, ref_key="phase_00", lower=0.5, upper=99.9),
    ])
    o = t(d)
    f = lambda k: np.asarray(o[k][0].detach().cpu() if torch.is_tensor(o[k]) else o[k][0])
    return f("phase_00"), f("img_es"), f("lab_ed").round().astype(np.uint8), f("lab_es").round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inject-fault", default=None,
                    help="subject id whose LABEL gets an extra z-flip (fault-injection proof); "
                         "written to aligned_FAULT/, never to aligned/")
    args = ap.parse_args()
    subs = test_subjects()
    if args.limit:
        subs = subs.head(args.limit)
    out_root = OUT + ("_FAULT" if args.inject_fault else "")
    rows = []
    for _, row in subs.iterrows():
        if args.inject_fault and row.id != args.inject_fault:
            continue
        sax = f"{DATA}/{row.rel_path}/sax"
        meta = json.load(open(f"{sax}/convert_meta.json"))
        src = nib.load(os.path.join(DATA, meta["source_file"]))
        arr = np.asarray(src.dataobj)
        ed, es = meta["ed_native"], meta["es_native"]
        # --- check A: reframe reproduces the on-disk 12-phase frame 0 bit-exactly
        img_ed_r = reframe(arr[..., ed], meta)
        disk0 = np.asarray(nib.load(f"{sax}/3d_recon/sax_frame_00.nii.gz").dataobj)
        assert img_ed_r.shape == disk0.shape and np.array_equal(img_ed_r, disk0), f"{row.id}: reframe != sax_frame_00"
        img_es_r = reframe(arr[..., es], meta)
        led, les, laff = native_labels(row, meta)
        assert led.shape == arr.shape[:3], f"{row.id}: label shape {led.shape} != image {arr.shape[:3]}"
        led_r, les_r = reframe(led, meta), reframe(les, meta)
        if args.inject_fault:
            led_r, les_r = led_r[:, :, ::-1].copy(), les_r[:, :, ::-1].copy()
        aff = lps_affine(img_ed_r.shape, meta["out_spacing_xyz"])
        with tempfile.TemporaryDirectory(dir=f"/tmp") as tmp:
            c_ed, c_es, c_led, c_les = canonical(img_ed_r.astype(np.float32), img_es_r.astype(np.float32),
                                                led_r.astype(np.float32), les_r.astype(np.float32), aff, tmp)
        # --- check B: canonical ED (and on-grid ES) == the eval bundle's cine_gt
        cohort = COHORT[row.source]
        # The GATED cohort's cine_gt: af12/af24 cine_gt are rhythm-warped (phase k != grid frame k),
        # so only the gated bundle has phase j == the j-th 12-grid native frame.
        cine_img = nib.load(f"{VOL}/{cohort}/out/{row.id}/cine_gt.nii.gz")
        cine = np.asarray(cine_img.dataobj, np.float32)
        err_ed = float(np.abs(c_ed - cine[..., 0]).max())
        assert c_ed.shape == cine.shape[:3] and err_ed < 2e-3, f"{row.id}: canonical ED != cine_gt t0 ({err_ed})"
        idx = meta["frame_indices_native"]
        es_j = idx.index(es) if es in idx else None
        err_es = float(np.abs(c_es - cine[..., es_j]).max()) if es_j is not None else None
        if es_j is not None:
            assert err_es < 2e-3, f"{row.id}: canonical ES != cine_gt t{es_j} ({err_es})"
        # labels -> our convention
        led_o, les_o = remap(c_led, row.source), remap(c_les, row.source)
        nled, nles = remap(led, row.source), remap(les, row.source)
        nvox = laff
        dz_c = float(cine_img.header.get_zooms()[2])
        assert abs(dz_c - meta["pitch_mm"]) < 1e-3, f"{row.id}: cine dz {dz_c} != pitch {meta['pitch_mm']}"
        cvox = 1.4 * 1.4 * dz_c
        vol = lambda a, L, v: float((a == L).sum() * v / 1000.0)
        r = {"id": row.id, "source": row.source, "cohort": cohort, "D": int(cine.shape[2]),
             "dz_mm": float(meta["pitch_mm"]), "T_native": meta["native_T"], "ed_native": ed, "es_native": es,
             "es_on_grid": es_j is not None, "es_j": es_j, "err_ed": err_ed, "err_es": err_es,
             "pathology": row.pathology_label, "vendor": row.vendor}
        for nm, L in (("lv", LV), ("myo", MYO), ("rv", RV)):
            r[f"{nm}_ed_native_ml"], r[f"{nm}_es_native_ml"] = vol(nled, L, nvox), vol(nles, L, nvox)
            r[f"{nm}_ed_canon_ml"], r[f"{nm}_es_canon_ml"] = vol(led_o, L, cvox), vol(les_o, L, cvox)
        enc = enclosure_by_myo(nled)
        r["enc_lv"], r["enc_rv"] = enc[LV], enc[RV]
        assert enc[LV] > enc[RV], f"{row.id}: label map wrong? LV enclosure {enc[LV]:.2f} <= RV {enc[RV]:.2f}"
        od = f"{out_root}/{row.id}"
        os.makedirs(od, exist_ok=True)
        A = cine_img.affine   # identical frame to the scored cine (diag 1.4, 1.4, dz)
        for nm, a in (("img_ED", c_ed.astype(np.float32)), ("img_ES", c_es.astype(np.float32)),
                      ("lab_ED", led_o), ("lab_ES", les_o)):
            nib.save(nib.Nifti1Image(a, A), f"{od}/{nm}.nii.gz")
        json.dump(r, open(f"{od}/meta.json", "w"), indent=1)
        rows.append(r)
        print(f"{row.id:<20} D={r['D']:<2} dz={r['dz_mm']:<5} ES_on_grid={str(r['es_on_grid']):<5} "
              f"errED={err_ed:.1e} LV EDV nat/can {r['lv_ed_native_ml']:.1f}/{r['lv_ed_canon_ml']:.1f} "
              f"enc LV/RV {enc[LV]:.2f}/{enc[RV]:.2f}", flush=True)
    if not args.inject_fault:
        pd.DataFrame(rows).to_csv(f"{OUT}/../aligned_subjects.csv", index=False)
    print(f"done: {len(rows)} subjects -> {out_root}")


if __name__ == "__main__":
    main()
