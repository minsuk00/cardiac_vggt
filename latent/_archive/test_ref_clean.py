"""docs/143 Stage 1 tests for --ref-clean (arm Rclean): the anchored reference frame without breathing.

(a) same seed: the ref-clean episode equals the normal one everywhere except bundle[f_ref, ref], and the RNG
    stream after the episode is identical;
(b) that frame equals the unbreathed GT plane at the target phase (gt[ref]);
each check is also run on a fault-injected episode and must FAIL there. Real val subjects (GPU).

    python -m pytest latent/test_ref_clean.py -q -s
"""
import copy

import numpy as np
import pytest
import torch

import latent.train_splat as S
from latent import train as L
from inference.load_run import read_run_config

dev = torch.device("cuda:0")
N_SUBJ, K = 4, 12
TOL_B = 2e-3          # (b): reslice at zero displacement vs the GT blend, intensity in [0, 1]


@pytest.fixture(scope="module")
def subjects():
    cfg, _ = read_run_config(L.os.path.join(L.ROOT, L.VGGT_CKPT))
    vds = L.make_ds(cfg, "val")
    sub = L.Subjects(vds, len(vds.subjects), seeded=True)
    return [sub[i] for i in range(N_SUBJ)], dict(cfg["data"]["augmentation"]["respiratory"])


def pair(b, resp, seed, mode="rand", episode=S.episode):
    """(normal, ref-clean) episodes from the same seed, plus each RNG's next draw (stream check)."""
    r0, r1 = np.random.default_rng(seed), np.random.default_rng(seed)
    e0 = S.episode(b, resp, r0, dev, 60, K, mode)
    e1 = episode(b, resp, r1, dev, 60, K, mode, ref_clean=True)
    return e0, e1, r0.random(), r1.random()


def f_ref_of(ep):
    return int(ep["cand"][ep["ref"], ep["tslot"]])


def check_a(e0, e1, n0, n1):
    """Everything identical except bundle[f_ref, ref]; that frame changed (non-trivially breathed here)."""
    ref, f = e0["ref"], f_ref_of(e0)
    if n0 != n1 or ref != e1["ref"] or f != f_ref_of(e1) or e0["tslot"] != e1["tslot"]:
        return False
    if not (np.array_equal(e0["cand"], e1["cand"]) and torch.equal(e0["gt"], e1["gt"])):
        return False
    m = torch.ones(e0["bundle"].shape[:2], dtype=torch.bool, device=dev)
    m[f, ref] = False
    return bool(torch.equal(e0["bundle"][m], e1["bundle"][m]))


def check_b(e1):
    ref, f = e1["ref"], f_ref_of(e1)
    return float((e1["bundle"][f, ref] - e1["gt"][ref]).abs().max()) < TOL_B


# ---- fault-injected implementations -------------------------------------------------------------------------
def ep_leak(b, resp, rng, dev, n, k, mode, ref_clean=False):
    """BROKEN: also cleans the frame f_ref on a neighbouring plane."""
    ep = S.episode(b, resp, rng, dev, n, k, mode, ref_clean=ref_clean)
    ref, f = ep["ref"], f_ref_of(ep)
    nb = ref + 1 if ref + 1 < ep["gt"].shape[0] else ref - 1
    ep["bundle"][f, nb] = ep["gt"][nb]
    return ep


def ep_rng(b, resp, rng, dev, n, k, mode, ref_clean=False):
    """BROKEN: consumes one extra RNG draw when ref_clean (shifts every later sample)."""
    rng.random()
    return S.episode(b, resp, rng, dev, n, k, mode, ref_clean=ref_clean)


def ep_noop(b, resp, rng, dev, n, k, mode, ref_clean=False):
    """BROKEN: the flag does nothing (reference still breathed)."""
    return S.episode(b, resp, rng, dev, n, k, mode, ref_clean=False)


def ep_wrongphase(b, resp, rng, dev, n, k, mode, ref_clean=False):
    """BROKEN: the clean frame is the unbreathed plane at the WRONG phase (target + 3 frames)."""
    ep = S.episode(b, resp, rng, dev, n, k, mode, ref_clean=ref_clean)
    ph = torch.as_tensor(np.asarray(b["phases"]), dtype=torch.float32, device=dev)
    ref = ep["ref"]
    t = int(np.argmin([float((ph[i, ref] - ep["gt"][ref]).abs().mean()) for i in range(ph.shape[0])]))
    ep["bundle"][f_ref_of(ep), ref] = ph[(t + 3) % ph.shape[0], ref]
    return ep


def ref_shift_mm(b, resp, seed):
    """|disp| of the anchored frame in the normal episode (re-derived: same RNG calls as oracle_episode)."""
    rng = np.random.default_rng(seed)
    D = np.asarray(b["phases"]).shape[1]
    L.hrv_positions(D, 60, rng)
    disp = L.fd.sample_breathing(D, 60, resp, rng)
    f = int(rng.integers(60))
    ref = int(round(float(np.asarray(b["slice_indices"][0]).reshape(-1)[0])))
    return float(np.linalg.norm(disp[ref, f]))


SEEDS = [11, 12, 13, 14, 15, 16]


@pytest.mark.parametrize("mode", ["rand", "seq"])
def test_a_b_real(subjects, mode):
    subs, resp = subjects
    n_shifted, worst_b = 0, 0.0
    for b in subs:
        for s in SEEDS:
            e0, e1, n0, n1 = pair(b, resp, s, mode)
            assert check_a(e0, e1, n0, n1)
            assert check_b(e1)
            worst_b = max(worst_b, float((e1["bundle"][f_ref_of(e1), e1["ref"]] - e1["gt"][e1["ref"]]).abs().max()))
            if ref_shift_mm(b, resp, s) > 1.0:
                n_shifted += 1
                assert not torch.equal(e0["bundle"][f_ref_of(e0), e0["ref"]], e1["bundle"][f_ref_of(e1), e1["ref"]])
                # the breathed reference is NOT the GT plane (else the test is vacuous)
                assert float((e0["bundle"][f_ref_of(e0), e0["ref"]] - e0["gt"][e0["ref"]]).abs().max()) > TOL_B
    print(f"[{mode}] episodes {len(subs) * len(SEEDS)}, |disp_ref|>1mm {n_shifted}, worst (b) diff {worst_b:.2e}")
    assert n_shifted >= 3


@pytest.mark.parametrize("broken,which", [(ep_leak, "a"), (ep_rng, "a"), (ep_noop, "b"), (ep_wrongphase, "b")])
def test_faults_detected(subjects, broken, which):
    subs, resp = subjects
    caught = 0
    for b in subs:
        for s in SEEDS:
            if ref_shift_mm(b, resp, s) <= 1.0 and broken is ep_noop:
                continue                       # an unbreathed draw makes the no-op indistinguishable (by design)
            e0, e1, n0, n1 = pair(b, resp, s, "rand", episode=broken)
            ok = check_a(e0, e1, n0, n1) if which == "a" else check_b(e1)
            caught += not ok
    assert caught > 0, f"{broken.__name__}: check_{which} never fired"
    print(f"{broken.__name__}: check_{which} fired on {caught} episodes")
