"""Goal Step 1 tests for latent/iter_corrector.py (GPU). Each check_* is also run against a broken copy of the
code by latent/test_iter_faults.py (fault injection: every check must fire).

    python -m pytest latent/test_iter_corrector.py latent/test_iter_faults.py -q
"""
import os

import pytest
import torch

import latent.iter_corrector as IC
from latent.splat_v0 import GRID

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# the splat's CUDA scatter_add is atomic (run-to-run ~3e-7 noise, docs/139 §2): bit-identity needs determinism
torch.use_deterministic_algorithms(True)
dev = torch.device("cuda:0")
DZ = 10.0


def synth(D=4, K=5, seed=0, d_scale=0.01):
    g = torch.Generator().manual_seed(seed)
    frames = torch.rand(D * K, GRID, GRID, generator=g).to(dev)
    frames.view(D, K, GRID, GRID)[:, :, :20] = 0.0                                   # out-of-FOV rows
    z_plane = ((torch.arange(D) - (D - 1) / 2) * DZ / 90.0).to(dev)
    z_frame = z_plane.repeat_interleave(K)
    d0 = (torch.randn(D * K, GRID, GRID, 3, generator=g) * d_scale).to(dev)
    c0 = (torch.randn(D * K, GRID, GRID, generator=g) * 2).to(dev)
    gt = torch.rand(D, GRID, GRID, generator=g).to(dev)
    return frames, z_frame, float(1.0 / (z_plane[1] - z_plane[0])), d0, c0, gt


def randomize(corr, seed=3, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        corr.out.weight.copy_(torch.randn(corr.out.weight.shape, generator=g) * scale)
        corr.out.bias.copy_(torch.randn(corr.out.bias.shape, generator=g) * scale)


def check_init_identity():
    """Zero-init corrector: every iterate is bit-identical to the base vote, in every mode."""
    frames, zf, zs, d0, c0, gt = synth()
    corr = IC.Corrector().to(dev).eval()
    for mode in ("iter", "zero", "oracle"):
        Vs, d, c = IC.iterate(corr, frames, zf, d0, c0, zs, 4, 3, mode, gt)
        for V in Vs[1:]:
            assert torch.equal(V, Vs[0]), mode
        assert torch.equal(d, d0) and torch.equal(c, c0), mode


def check_loo_brute_force():
    """y_hat of frame f == splat of every frame except f (same weights), sampled at f's landing points."""
    D, K = 4, 5
    frames, zf, zs, d0, c0, _ = synth(D, K, d_scale=0.02)
    yh, wl = IC.loo_sim(frames, zf, d0, c0, zs, D, chunk=7)
    w, _ = IC.vote_weights(frames, c0, D)
    pos = IC.landing(zf, d0)
    for f in (0, 6, 13, 19):
        keep = torch.arange(D * K, device=dev) != f
        a, c = IC._splat_sums(pos[keep].reshape(1, -1, 3), frames[keep], w[keep], D, zs)
        p = pos[f].reshape(1, -1, 3)
        ws = IC.sample_volume(c, p, zs).view(GRID, GRID)
        ys = IC.sample_volume(a, p, zs).view(GRID, GRID) / ws.clamp(min=1e-6)
        ok = ws > 1e-3
        assert ok.float().mean() > 0.5
        err = (yh[f] - ys).abs()[ok].max()
        assert err < 1e-3, (f, float(err))
        assert (wl[f] - ws).abs()[ok].max() < 1e-3


def check_zero_has_no_feedback():
    """Mode 'zero': a frame's input does not change when the OTHER frames change; mode 'iter' does."""
    D, K, f = 4, 5, 7
    frames, zf, zs, d0, c0, _ = synth(D, K)
    other = frames.clone()
    keep = torch.ones(D * K, dtype=torch.bool, device=dev); keep[f] = False
    other[keep] = (other[keep] * 0.5 + 0.25) * (frames[keep] > 1e-3)             # same FOV, new content
    xz0 = IC.features(frames, zf, d0, c0, zs, D, "zero")
    xz1 = IC.features(other, zf, d0, c0, zs, D, "zero")
    assert torch.equal(xz0[f], xz1[f])
    xi0 = IC.features(frames, zf, d0, c0, zs, D, "iter")
    xi1 = IC.features(other, zf, d0, c0, zs, D, "iter")
    assert not torch.equal(xi0[f], xi1[f])
    assert torch.equal(xz0[:, list(IC.FEEDBACK)], torch.zeros_like(xz0[:, list(IC.FEEDBACK)]))


def check_cap():
    """|dDelta| <= CAP_MM per axis per pass, even for a saturated output layer."""
    frames, zf, zs, d0, c0, _ = synth()
    corr = IC.Corrector().to(dev).eval()
    with torch.no_grad():
        corr.out.bias.fill_(100.0)
    dd, dc = corr(IC.features(frames, zf, d0, c0, zs, 4))
    mm = (dd * torch.tensor(IC.MM_PER_NORM, device=dev)).abs()
    assert mm.max() <= IC.CAP_MM + 1e-4, float(mm.max())
    assert mm.max() > IC.CAP_MM - 1e-2
    assert dc.abs().max() <= IC.C_MAX + 1e-4


def check_permutation():
    """Permuting the frames within each plane leaves every iterate unchanged (non-zero corrector; fp32 convs --
    in bf16 the batch order adds ~1-ulp conv noise, as run_vote's amp note)."""
    D, K = 4, 5
    frames, zf, zs, d0, c0, _ = synth(D, K)
    corr = IC.Corrector(amp=False).to(dev).eval()
    randomize(corr)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False   # fp32: the logic, not rounding
    Vs, _, _ = IC.iterate(corr, frames, zf, d0, c0, zs, D, 2)
    g = torch.Generator().manual_seed(5)
    perm = torch.cat([p * K + torch.randperm(K, generator=g) for p in range(D)]).to(dev)
    Vp, _, _ = IC.iterate(corr, frames[perm], zf[perm], d0[perm], c0[perm], zs, D, 2)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    assert not torch.equal(Vs[2], Vs[0])                                           # the corrector does act
    for a, b in zip(Vs, Vp):
        assert (a - b).abs().max() < 1e-4, float((a - b).abs().max())


def check_grads_only_corrector():
    """Gradient of an iterate's loss reaches the corrector, never the base d0 / c0 (inputs detached)."""
    frames, zf, zs, d0, c0, gt = synth()
    d0, c0 = d0.clone().requires_grad_(True), c0.clone().requires_grad_(True)
    corr = IC.Corrector().to(dev).train()
    V, d, c = IC.step(corr, frames, zf, d0, c0, zs, 4)
    V2, _, _ = IC.step(corr, frames, zf, d, c, zs, 4)
    ((V2 - gt).abs().mean() + (V - gt).abs().mean()).backward()
    assert d0.grad is None and c0.grad is None
    assert corr.out.weight.grad is not None and corr.out.weight.grad.abs().sum() > 0


def check_oracle_feedback_is_gt():
    """Mode 'oracle': y_hat is the GT volume sampled at the landing points."""
    frames, zf, zs, d0, c0, gt = synth()
    x = IC.features(frames, zf, d0, c0, zs, 4, "oracle", gt)
    ref = IC.sample_volume(gt[None], IC.landing(zf, d0).reshape(1, -1, 3), zs).view(-1, GRID, GRID)
    assert torch.equal(x[:, 1], ref)


CHECKS = [check_init_identity, check_loo_brute_force, check_zero_has_no_feedback, check_cap, check_permutation,
          check_grads_only_corrector, check_oracle_feedback_is_gt]


@pytest.mark.parametrize("check", CHECKS, ids=[c.__name__ for c in CHECKS])
def test_check(check):
    check()


def test_init_equals_run_vote():
    """With the real vote head (perturbed, as after training) the zero-init iterates equal run_vote's V."""
    from latent.splat_v0 import run_vote
    from latent.test_splat_v0 import inputs, perturb
    from latent.train_splat import build
    torch.manual_seed(0)
    trunk, head, _ = build(dev)
    perturb(head)
    trunk.eval(); head.eval()
    D, K = 5, 4
    images, z_idx, is_ref, z_plane, frames = inputs(D, K)
    with torch.no_grad():
        V, aux = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
    corr = IC.Corrector().to(dev).eval()
    Vs, _, _ = IC.iterate(corr, frames.reshape(D * K, GRID, GRID), aux["z_frame"], aux["d"], aux["logc"],
                          aux["z_scale"], D, 3)
    assert aux["logc"].std() > 0.1
    for Vk in Vs:
        assert torch.equal(Vk, V)
