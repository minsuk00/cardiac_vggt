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


def int_density(pick):
    """Share of picked labels in the fast mid-stroke phi ranges [0.1, 0.4) u [0.6, 0.9) (0.6 if uniform);
    all curves, u on a grid. ED / ES themselves are exact point masses at 0 and 0.5 for every subject."""
    us = np.linspace(0, 1, 400, endpoint=False)
    P = np.concatenate([PL.phi(v, np.array([pick(v, u) for u in us]), "vol") for v in CURVES])
    return float(np.mean(((P >= 0.1) & (P < 0.4)) | ((P >= 0.6) & (P < 0.9))))


def pick_uniform12(v, u):
    """BROKEN for the purpose: every acquired phase equally likely (piles at ED/ES)."""
    return int(u * 12)


def test_int_phase():
    """Pvol_int: the pick is an integer phase whose phi is the circularly nearest to u, and the picked
    labels spread ~uniformly over phi (measured below; the uniform-over-12 pick must not)."""
    for v in CURVES[:50]:
        p = PL.phi(v, np.arange(12), "vol")
        for u in (0.0, 0.13, 0.5, 0.77, 0.99):
            j = PL.int_phase(v, u, "vol")
            d = np.abs(p - u); d = np.minimum(d, 1 - d)
            assert isinstance(j, int) and d[j] == d.min()
    good, bad = int_density(lambda v, u: PL.int_phase(v, u, "vol")), int_density(pick_uniform12)
    print("mid-stroke share (uniform = 0.6): nearest", round(good, 3), "uniform-over-12", round(bad, 3))
    assert bad < 0.45 < 0.5 < good                           # measured: 0.399 vs 0.529 (12 points cannot reach 0.6)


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
    cin = PL.load_table(S.os.path.join(S.L.ROOT, "latent/phase_lv_curves_cinema.json"))      # --phase's default
    assert all(PL.rel_path(n) in cin for n in names)


def test_int_target(setup):
    """--target int: GT is exactly an acquired phase, the trained phi is that phase's label, inputs untouched."""
    S, dev, vds, sub, *_, resp = setup
    for i in range(3):
        b = sub[i]
        ep = S.episode(b, resp, np.random.default_rng(i), dev, 60, 4, "rand")
        bundle, cand, gt0 = ep["bundle"].clone(), ep["cand"].copy(), ep["gt"].clone()
        S.int_target(b, ep, np.random.default_rng(100 + i), dev, "vol")
        j = int(ep["target"])
        ph = torch.as_tensor(np.asarray(b["phases"]), dtype=torch.float32, device=dev)
        assert ep["target"] == j and torch.equal(ep["gt"], ph[j])
        assert S.episode_phi(b, ep, "vol") == float(PL.phi(PL.lv_curve(b["seq_name"]), j, "vol"))
        assert torch.equal(ep["bundle"], bundle) and np.array_equal(ep["cand"], cand)
        print("subject", i, "picked phase", j, "phi", round(S.episode_phi(b, ep, "vol"), 3),
              "blend-vs-acquired GT L1", float((gt0 - ph[j]).abs().mean()))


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
