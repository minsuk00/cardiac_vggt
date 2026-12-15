#!/usr/bin/env python
"""Build af60 / hrv60 rhythm arms (5 nominal beats per slice ≈ one breath, T_BREATH = 5 beats) for the
multi-frame writer study, WITHOUT editing evaluation/: the two arms are registered on
build_af_bundle.ARMS at runtime and the builder's own main() runs unchanged.

Output goes ONLY under --eval-root (default scratch/interp/eval60), following the af48 precedent
(scratch/interp/eval48, docs/126). Source cohorts are read-only symlinks to scratch/eval/<source>.
Per-plane RNG streams do not depend on n_frames (build_af_bundle.simulate), so frames 0..47 must be
bit-identical to af48/hrv48 wherever both exist -- checked by tools/writer/check_eval60.py.

Default subjects = the 20 composite-probe subjects (4 per source), as in temp/framesel/render_floor.
    python tools/writer/build_eval60.py                 # all 5 sources, af60 + hrv60
"""
import argparse
import glob
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "evaluation", "src", "engine"), ROOT]
import build_af_bundle as B                                                       # noqa: E402

B.ARMS["af60"] = ("af", False, 5 * B.T)
B.ARMS["hrv60"] = ("hrv", False, 5 * B.T)

PROBE = "/home/minsukc/vggt-frameselector/temp/framesel/composite_probe"
SOURCES = ("acdc", "cmrx2023", "cmrx2024", "cmrx2025", "mnms")


def probe_subjects(src):
    return sorted({os.path.basename(p)[:-5] for p in glob.glob(f"{PROBE}/{src}_af12/*.json")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default=os.path.join(ROOT, "scratch", "interp", "eval60"))
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--arms", nargs="+", default=["af60", "hrv60"])
    a = ap.parse_args()
    real_eval = os.path.realpath(os.path.join(ROOT, "scratch", "eval"))
    os.makedirs(a.eval_root, exist_ok=True)
    for src in a.sources:
        link = os.path.join(a.eval_root, src)
        if not os.path.lexists(link):
            os.symlink(os.path.join(real_eval, src), link)
        subs = probe_subjects(src)
        assert subs, f"no probe subjects for {src}"
        for arm in a.arms:
            if os.path.exists(os.path.join(a.eval_root, f"{src}_{arm}")):
                print(f"  {src}_{arm} exists -> builder skips already-built subjects (no --overwrite)")
        sys.argv = ["build_af_bundle.py", "--source", src, "--subjects", ",".join(subs),
                    "--arms", *a.arms, "--eval-root", a.eval_root]
        B.main()


if __name__ == "__main__":
    main()
