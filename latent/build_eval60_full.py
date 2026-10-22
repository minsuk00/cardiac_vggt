#!/usr/bin/env python
"""af60 / hrv60 bundles for the FULL test split (180 subjects), for the N sweep of docs/138 §8.

Same builder and same arms as tools/writer/build_eval60.py (which built only the 20 probe subjects): af60 / hrv60
are registered on build_af_bundle.ARMS at runtime and the builder's own main() runs unchanged -- evaluation/ is
not edited. Subjects = every subject of the existing full-test 24-frame cohorts (scratch/eval/<src>_af24/out,
180 = the test split). Output only under --root (default temp/owned1/eval60_full).

check : (1) the 20 probe subjects must be bit-identical to scratch/interp/eval60 (all 60 frames, all 60 GT
        targets, pos_per_plane); (2) every subject's frames 0..23 and pos_per_plane[:, :24] must be bit-identical
        to its af24 / hrv24 bundle (per-plane RNG streams do not depend on n_frames, build_af_bundle.simulate).

    python -m latent.build_eval60_full build --sources acdc
    python -m latent.build_eval60_full check
"""
import argparse
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "engine"), ROOT]
import build_af_bundle as B                                                       # noqa: E402

B.ARMS["af60"] = ("af", False, 5 * B.T)
B.ARMS["hrv60"] = ("hrv", False, 5 * B.T)

SOURCES = ("acdc", "cmrx2023", "cmrx2024", "cmrx2025", "mnms")
EVAL = os.path.join(ROOT, "scratch", "eval")
PROBE60 = os.path.join(ROOT, "scratch", "interp", "eval60")


def test_subjects(src):
    return sorted(os.listdir(os.path.join(EVAL, f"{src}_af24", "out")))


def build(a):
    real_eval = os.path.realpath(EVAL)
    os.makedirs(a.root, exist_ok=True)
    for src in a.sources:
        link = os.path.join(a.root, src)
        if not os.path.lexists(link):
            os.symlink(os.path.join(real_eval, src), link)
        subs = a.subjects or test_subjects(src)
        assert subs, src
        sys.argv = ["build_af_bundle.py", "--source", src, "--subjects", ",".join(subs),
                    "--arms", "af60", "hrv60", "--eval-root", a.root]
        B.main()


def stack(d, f):
    return np.asarray(nib.load(f"{d}/breath/stack_t{f:02d}.nii.gz").dataobj)


def pos(d):
    return np.asarray(json.load(open(f"{d}/manifest.json"))["rhythm"]["pos_per_plane"])


def check(a):
    bad = n = n_probe = 0
    for src in a.sources:
        for rh in ("af60", "hrv60"):
            for s in a.subjects or test_subjects(src):
                d = os.path.join(a.root, f"{src}_{rh}", "out", s)
                if not os.path.exists(f"{d}/manifest.json"):
                    print(f"MISSING {src}_{rh}/{s}"); bad += 1
                    continue
                n += 1
                p = pos(d)
                assert p.shape[1] == 60, p.shape
                d24 = os.path.join(EVAL, f"{src}_{rh.replace('60', '24')}", "out", s)
                ok24 = np.array_equal(pos(d24), p[:, :24]) and all(np.array_equal(stack(d24, f), stack(d, f)) for f in range(24))
                okp = True
                dp = os.path.join(PROBE60, f"{src}_{rh}", "out", s)
                if os.path.exists(f"{dp}/manifest.json"):
                    n_probe += 1
                    okp = (np.array_equal(pos(dp), p) and all(np.array_equal(stack(dp, f), stack(d, f)) for f in range(60))
                           and all(np.array_equal(np.asarray(nib.load(f"{dp}/gt/gt_t{t:02d}.nii.gz").dataobj),
                                                  np.asarray(nib.load(f"{d}/gt/gt_t{t:02d}.nii.gz").dataobj)) for t in range(60)))
                if not (ok24 and okp):
                    bad += 1
                print(f"{src}_{rh}/{s}: prefix-24 {ok24}  probe {'-' if not os.path.exists(dp) else okp}", flush=True)
    print(f"{n} bundles checked ({n_probe} vs the probe set); {'ALL CHECKS PASSED' if not bad else f'{bad} FAILED'}")
    raise SystemExit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--root", default=os.path.join(ROOT, "temp", "owned1", "eval60_full"))
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--subjects", nargs="*", default=[], help="SMOKE only: these subjects of the one --sources")
    a = ap.parse_args()
    (build if a.cmd == "build" else check)(a)


if __name__ == "__main__":
    main()
