"""The split flags really pick the split, and the full eval keeps arm P's q60 sweep and refuses to overwrite.
CPU only; needs scratch/data.

    python -m pytest -q latent/test_eval_guards.py
"""
import json
import os
import subprocess
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

import latent.eval_vote_full as EVF
import latent.train_splat as S
from inference.load_run import read_run_config
from latent import train as L

SPLITS = "training/splits/pooled_curated_%s.txt"


@pytest.mark.parametrize("path,n_train,n_val", [("", 628, 90), (SPLITS % "v4", 550, 75), (SPLITS % "v5", 518, 75)])
def test_split_flag_is_used(path, n_train, n_val):
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
    assert len(S.split_ds(cfg, "train", path).subjects) == n_train
    assert len(S.split_ds(cfg, "val", path).subjects) == n_val


def test_make_ds_default_is_the_live_split():
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
    assert len(L.make_ds(cfg, "train").subjects) == 518


def make_task(out, sidx=1, drop=None):
    """One scored task of one subject 's' with a 24-point q60 sweep: LV voxels = 10 + q."""
    td = os.path.join(out, "tasks", "acdc_af60_p0")
    for d in ("test", "ef_in", "ef_seg_cinema_acdc", "ef_cinema_acdc"):
        os.makedirs(os.path.join(td, d))
    json.dump({"subject": "s", "sidx": sidx, "n_sweep": 24}, open(f"{td}/test/s.json", "w"))
    json.dump([], open(f"{td}/ef_cinema_acdc/rows.json", "w"))
    open(f"{td}/ef_in/x", "w").close()
    for q in range(24):
        a = np.zeros((8, 8, 2), np.uint8); a.reshape(-1)[:10 + q] = 1
        if q != drop:
            nib.save(nib.Nifti1Image(a, np.diag([1.0, 1.0, 10.0, 1.0])),
                     f"{td}/ef_seg_cinema_acdc/acdc_af60__s{sidx:03d}__q60__t{q:02d}.nii.gz")
    return td


def args(out, **k):
    return SimpleNamespace(out=str(out), task=0, nparts=3, ef="ef_cinema_acdc", ns="60", max_targets=1, **k)


def test_sweep_survives_packing(tmp_path):
    td = make_task(str(tmp_path))
    EVF.sweep(args(tmp_path))
    subprocess.run(["bash", "latent/scripts/pack_ef.sh", td], check=True, cwd=L.ROOT, env={**os.environ, "SFX": "_cinema_acdc"})
    assert not os.path.exists(f"{td}/ef_seg_cinema_acdc")
    got = json.load(open(f"{td}/ef_cinema_acdc/sweep.json"))["s"]
    np.testing.assert_allclose(got, (10 + np.arange(24)) * 10 / 1000)


def test_sweep_fails_on_a_missing_seg(tmp_path):
    make_task(str(tmp_path), drop=5)
    with pytest.raises(AssertionError, match="1 q60 segs missing"):
        EVF.sweep(args(tmp_path))


def test_resume_with_another_root_is_refused(tmp_path):
    root = tmp_path / "root"
    for s in ("a", "b", "c", "s"):                                    # here 's' has index 3, the stored json says 1
        os.makedirs(root / "acdc_af60" / "out" / s)
    make_task(str(tmp_path / "out"), sidx=1)
    with pytest.raises(AssertionError, match="another --root"):
        EVF.test(args(tmp_path / "out", root=str(root)), None, None, None)
