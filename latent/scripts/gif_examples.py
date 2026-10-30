#!/usr/bin/env python
"""Example cine GIFs of the R (224) vote model from the volumes the evals already saved (no inference).
4 z planes over the heart, incl. the reference plane. The saved volumes are heart-ROI masked (as scored).

test : hrv60 full test (latent/eval_vote_full.py -> temp/owned1/vote_full/R/tasks/*/ef_nifti.tar), 2 subjects per
       source (rng 0), all 60 targets. Rows: GT, N = 1, N = 60.
miitt: the 3 MIITT real-time subjects (latent/eval_miitt_rt.py -> temp/owned1/miitt_rt/nifti_s00k.tar), 120 RT
       targets. Rows: the RT input (RT frame of target t on every plane) and R at N = 60.

    python -m latent.scripts.gif_examples   ->  figs/gifs/{test_hrv60_<subj>,miitt_rtinput_<subj>}.gif
"""
import glob
import gzip
import io
import json
import os
import tarfile

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "figs", "gifs")
VF = os.path.join(ROOT, "temp", "owned1", "vote_full", "R", "tasks")
EVAL60 = os.path.join(ROOT, "temp", "owned1", "eval60_full")
MI = os.path.join(ROOT, "temp", "owned1", "miitt_rt")
SOURCES = ("acdc", "cmrx2023", "cmrx2024", "cmrx2025", "mnms")
MIITT = ["Volunteer1", "Volunteer2", "Patient_2024Jan04_Cardiomyopathy_AFib"]   # sidx order of eval_miitt_rt


class Tar:
    def __init__(self, path):
        self.tf = tarfile.open(path)
        self.names = set(self.tf.getnames())

    def vol(self, name):
        """-> (D, H, W) float32 (NIfTI stored X, Y, Z)."""
        raw = self.tf.extractfile(name).read()
        im = nib.Nifti1Image.from_bytes(gzip.decompress(raw) if name.endswith(".gz") else raw)
        return np.asarray(im.dataobj, np.float32).transpose(2, 1, 0)


def pick_planes(zs, k=4, ref=None):
    """k planes spread over the z range zs, the one nearest the reference plane replaced by it."""
    zz = [int(round(x)) for x in np.linspace(zs.min(), zs.max(), k)]
    if ref is not None:
        zz[int(np.argmin([abs(z - ref) for z in zz]))] = ref
    return sorted(set(zz))


def crop_box(any2d, margin=12):
    ys, xs = np.nonzero(any2d)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    h = min(max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + margin, 128)
    y0, x0 = int(np.clip(cy - h, 0, 256 - 2 * h)), int(np.clip(cx - h, 0, 256 - 2 * h))
    return y0, y0 + 2 * h, x0, x0 + 2 * h


def write_gif(path, rows, title, ms, side=176, levels=64):
    """rows: list of dicts(label, vols (T, k, 256, 256), planes, ref, box). Tiles resized to side px and quantised
    to `levels` grey levels (keeps the GIF a few MB); each row scaled to its own 99.5th percentile."""
    k = max(len(r["planes"]) for r in rows)
    lab_w, top, q = 92, 20, 256 // levels
    W, H = lab_w + side * k, top + (side + 16) * len(rows)
    T = max(r["vols"].shape[0] for r in rows)                  # shorter rows (gated) loop
    for r in rows:
        y0, y1, x0, x1 = r["box"]
        r["vmax"] = float(np.percentile(r["vols"][..., y0:y1, x0:x1][r["vols"][..., y0:y1, x0:x1] > 0], 99.5))
    frames = []
    for t in range(T):
        im = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(im)
        d.text((4, 4), f"{title}   frame {t + 1}/{T}", fill=255)
        for i, r in enumerate(rows):
            y0, y1, x0, x1 = r["box"]
            yy = top + i * (side + 16)
            d.text((4, yy + 16 + side // 2 - 6), r["label"], fill=255)
            for j, z in enumerate(r["planes"]):
                d.text((lab_w + j * side + 4, yy + 2), f"z{z}" + ("  (ref plane)" if z == r["ref"] else ""), fill=255)
                a = np.clip(r["vols"][t % r["vols"].shape[0], j, y0:y1, x0:x1] / r["vmax"], 0, 1)
                tile = Image.fromarray((a * 255).astype(np.uint8)).resize((side, side), Image.BILINEAR)
                tile = Image.fromarray((np.asarray(tile) // q * q).astype(np.uint8))
                im.paste(tile, (lab_w + j * side, yy + 16))
        frames.append(im)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print("gif", path, f"{os.path.getsize(path) / 2 ** 20:.1f} MB", flush=True)


def test(per_source=2):
    rng = np.random.default_rng(0)
    for src in SOURCES:
        cohort = f"{src}_hrv60"
        allsub = sorted(os.listdir(os.path.join(EVAL60, cohort, "out")))
        for sidx in sorted(rng.choice(len(allsub), per_source, replace=False)):
            subj = allsub[sidx]
            if os.path.exists(os.path.join(OUT, f"test_hrv60_{subj}.gif")):
                continue
            ref = int(json.load(open(os.path.join(EVAL60, cohort, "out", subj, "manifest.json")))["scatter"]["ref_plane"])
            tar = Tar(os.path.join(VF, f"{cohort}_p{sidx % 3}", "ef_nifti.tar"))   # eval_vote_full: allsub[k::3]
            stem = lambda arm, t: f"ef_in/{cohort}__s{sidx:03d}__{arm}__t{t:02d}_0000.nii.gz"   # noqa: E731
            assert stem("m60", 0) in tar.names, (cohort, sidx)
            gt = np.stack([tar.vol(stem("gt", t)) for t in range(60)])
            nz = gt.max(0) > 0
            planes = pick_planes(np.nonzero(nz.any((1, 2)))[0], ref=ref)
            box = crop_box(nz.any(0))
            rows = [dict(label=lab, vols=(gt if arm == "gt" else np.stack([tar.vol(stem(arm, t)) for t in range(60)]))[:, planes],
                         planes=planes, ref=ref, box=box) for arm, lab in (("gt", "GT"), ("m1", "N = 1"), ("m60", "N = 60"))]
            write_gif(os.path.join(OUT, f"test_hrv60_{subj}.gif"), rows, f"{subj}  hrv60 (simulated)  R 224", ms=80)


def miitt(subjects=tuple(MIITT)):
    """Rows: the real-time input itself (RT frame 30 + t on every plane, latent/build_miitt_rt.py rt.npy, masked like
    the recon) and R at N = 60 for target t. Same scan, so the planes are aligned."""
    for s in subjects:
        sidx = MIITT.index(s)
        if os.path.exists(os.path.join(OUT, f"miitt_rtinput_{s}.gif")):
            continue
        tar = Tar(os.path.join(MI, f"nifti_s{sidx:03d}.tar"))
        rec = json.load(open(os.path.join(MI, "recon", "R", f"{s}.json")))
        ref, tg = int(rec["ref_plane"]), rec["targets"]
        vols = np.stack([tar.vol(f"ef_in/miitt__s{sidx:03d}__R__t{t:02d}_0000.nii.gz") for t in range(len(tg))])
        lv = np.stack([tar.vol(f"ef_seg/miitt__s{sidx:03d}__R__t{t:02d}.nii.gz") for t in range(len(tg))]) == 1
        planes = pick_planes(np.nonzero(lv.any((0, 2, 3)))[0], ref=ref)
        mask = vols.max(0) > 0                                     # content x heart ROI, as the saved recon
        inp = np.load(os.path.join(MI, "inputs", s, "rt.npy")).astype(np.float32)[tg] * mask
        box = crop_box(mask.any(0))
        rows = [dict(label="real-time\ninput", vols=inp[:, planes], planes=planes, ref=ref, box=box),
                dict(label="R, N = 60", vols=vols[:, planes], planes=planes, ref=ref, box=box)]
        write_gif(os.path.join(OUT, f"miitt_rtinput_{s}.gif"), rows, f"MIITT {s}  R 224", ms=50)


if __name__ == "__main__":
    test()
    miitt()
