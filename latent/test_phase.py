"""Arm P tests (docs/145, latent/phase_label.py + train_splat --phase).

CPU (all 898 LV curves): phi in [0, 1); ED -> 0, ES -> 0.5 (time3: D50 -> 0.75); time2/time3 strictly
increasing in time from ED; each check also FAILS on a fault-injected phi.
GPU (real val subjects + the 224 init): every val seq_name is in the LV table; with the zero-init conditioning
the output equals the unconditioned (no-anchor) output exactly; once the layer is nonzero, phi changes it;
with --phase on no frame carries the anchor.

    python -m pytest latent/test_phase.py -q -s
"""
import numpy as np
import pytest
import torch

import latent.phase_label as PL

CURVES = list(PL.load_table().values())
U = np.linspace(0, 12, 2401)[:-1]


def anchors_ok(phi_fn, mode):
    for v in CURVES:
        ed, es = int(v.argmax()), int(v.argmin())
        p = phi_fn(v, U + ed, mode)
        if not (np.all(p >= 0) and np.all(p < 1)):
            return False
        if abs(phi_fn(v, ed, mode)) > 1e-9 or abs(phi_fn(v, es, mode) - 0.5) > 1e-9:
            return False
    return True


def monotone_ok(phi_fn, mode):
    """Strictly increasing over one cycle starting at ED (the wrap 1 -> 0 happens only at ED)."""
    for v in CURVES:
        p = phi_fn(v, U + int(v.argmax()), mode)
        if not np.all(np.diff(p) > 0):
            return False
    return True


def d50_ok(phi_fn):
    for v in CURVES:
        ed, es = int(v.argmax()), int(v.argmin())
        f = (v - v.min()) / (v.max() - v.min())
        Ls = (es - ed) % 12
        g = U[U >= Ls]
        uD = g[np.argmax(PL._interp(f, ed + g) >= 0.5)]
        if abs(phi_fn(v, ed + uD, "time3") - 0.75) > 2e-3:
            return False
    return True


def phi_noshift(v, pos, mode):
    """BROKEN: ignores the subject's ED (phi from stored index 0)."""
    return PL.phi(np.roll(v, -int(np.asarray(v).argmax())), pos, mode)


def phi_nolegs(v, pos, mode):
    """BROKEN: folded (ED = 0, ES = 1 on both legs, halved): not monotone."""
    p = PL.phi(v, pos, "time2")
    return np.where(p < 0.5, p, 1 - p)


@pytest.mark.parametrize("mode", PL.MODES)
def test_anchors(mode):
    assert anchors_ok(PL.phi, mode)
    assert not anchors_ok(phi_noshift, mode)


@pytest.mark.parametrize("mode", ["time2", "time3"])
def test_monotone(mode):
    assert monotone_ok(PL.phi, mode)
    assert not monotone_ok(phi_nolegs, mode)


def test_d50():
    assert d50_ok(PL.phi)
    assert not d50_ok(lambda v, p, m: PL.phi(v, p, "time2"))


def vol_ok(phi_fn):
    """At integer AND fractional positions, vol phi encodes the blended LV fraction and the leg."""
    pos = np.linspace(0, 12, 97)[:-1]
    for v in CURVES:
        ed = int(v.argmax())
        f = (v - v.min()) / (v.max() - v.min())
        fp = PL._interp(f, pos)                                  # oracle_episode's floor / floor+1 blend
        p = phi_fn(v, pos, "vol")
        sys_ = (pos - ed) % 12 < (int(v.argmin()) - ed) % 12
        want = np.where(sys_, 0.5 * (1 - fp), 0.5 + 0.5 * fp) % 1
        if not np.allclose(p, want, atol=1e-9):
            return False
    return True


def test_vol_is_volume_fraction():
    assert vol_ok(PL.phi)
    assert not vol_ok(lambda v, p, m: 1 - PL.phi(v, p, m))                         # BROKEN: legs swapped
    assert not vol_ok(lambda v, p, m: PL.phi(v, np.round(p), m))                 # BROKEN: ignores the blend


# ---- GPU: real subjects + model --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def setup():
    import latent.train_splat as S
    from latent import train as L
    from inference.load_run import read_run_config
    dev = torch.device("cuda:0")
    cfg, _ = read_run_config(L.os.path.join(L.ROOT, L.VGGT_CKPT))
    vds = L.make_ds(cfg, "val")
    sub = L.Subjects(vds, len(vds.subjects), seeded=True)
    torch.manual_seed(0)
    trunk, head, _ = S.build(dev, phase="time3")
    trunk.eval(); head.eval()
    return S, dev, vds, sub, trunk, head, dict(cfg["data"]["augmentation"]["respiratory"])


def test_table_covers_val(setup):
    S, dev, vds, sub, *_ = setup
    names = [sub[i]["seq_name"] for i in range(len(vds.subjects))]
    assert all(PL.rel_path(n) in PL.load_table() for n in names), [n for n in names if PL.rel_path(n) not in PL.load_table()][:3]


@torch.no_grad()
def test_conditioning(setup):
    S, dev, vds, sub, trunk, head, resp = setup
    b = sub[0]
    ep = S.episode(b, resp, np.random.default_rng(0), dev, 60, 4, "seq")
    images, z_idx, is_ref, z_plane, frames = S.inputs(b, ep, dev, "time3")
    assert not is_ref.any()
    _, _, is_ref_off, _, _ = S.inputs(b, ep, dev, "off")
    assert int(is_ref_off.sum()) == 1
    # the TRUNK's per-depth tokens: at init the vote head's last conv is zero (Delta = 0, c = 0), so V itself
    # does not depend on the trunk yet (measured: a nonzero phase layer left V unchanged to 1.8e-7)
    K = frames.shape[1]
    run = lambda: torch.cat([o.float().flatten() for o in
                             trunk(images, z_idx, is_ref, z_plane.repeat_interleave(K), z_plane, K)])
    pc = trunk.phase_cond
    trunk.phi = torch.tensor(0.3, device=dev)
    v_zero = run()
    trunk.phase_cond = None
    v_none = run()
    trunk.phase_cond = pc
    v_none2 = run()
    noise = float((v_none - v_none2).abs().max())            # measured: ~2e-7 (fp32 kernels not bitwise repeatable)
    d0 = float((v_zero - v_none).abs().max())
    print("run-to-run", noise, "zero-init vs none", d0)
    assert noise < 1e-5 and d0 < 1e-5                        # zero-init == unconditioned, to the kernel noise floor
    torch.nn.init.normal_(pc.weight, std=0.02)
    v_a = run()
    trunk.phi = torch.tensor(0.8, device=dev)
    v_b = run()
    da, dab = float((v_a - v_zero).abs().max()), float((v_a - v_b).abs().max())
    print("nonzero layer vs zero", da, "phi 0.3 vs 0.8", dab)
    assert da > 1e-3 and dab > 1e-3                          # phi reaches the output
    torch.nn.init.zeros_(pc.weight)
