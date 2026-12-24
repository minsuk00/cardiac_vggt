"""Tests for latent/head_corrector.py (GPU); each check_* also runs against a broken copy (test_check_fires).

    python -m pytest latent/test_head_corrector.py -q
"""
import pytest
import torch

import latent.head_corrector as HC
import latent.iter_corrector as IC
import latent._archive.test_iter_corrector as T                     # sets deterministic algorithms
from latent.splat_v0 import GRID
from vggt.utils.splat import sample_volume

dev = T.dev
D, K, REF = 4, 5, 2 * 5 + 3


def check_ref_residual():
    """Channel 10 = I_ref - (every frame except the reference, splatted) at the reference's landing points, for
    every frame; channel 9 = I_ref."""
    frames, zf, zs, d0, c0, _ = T.synth(D, K, d_scale=0.02)
    x = HC.features(frames, zf, d0, c0, zs, D, REF).float()
    w, _ = IC.vote_weights(frames, c0, D)
    pos = IC.landing(zf, d0)
    keep = torch.arange(D * K, device=dev) != REF
    a, c = IC._splat_sums(pos[keep].reshape(1, -1, 3), frames[keep], w[keep], D, zs)
    p = pos[REF].reshape(1, -1, 3)
    ws = sample_volume(c, p, zs).view(GRID, GRID)
    ys = sample_volume(a, p, zs).view(GRID, GRID) / ws.clamp(min=1e-6)
    ok = ws > 1e-3
    want = frames[REF] - ys
    for f in (0, 7, REF, 19):
        assert (x[f, 10] - want).abs()[ok].max() < 2e-2, f                           # bf16 storage
        assert (x[f, 9] - frames[REF]).abs().max() < 1e-2


def check_zero_mode():
    """'zero': every current-volume channel is 0 and the rest equals 'iter'; 'iter' feedback depends on the others."""
    frames, zf, zs, d0, c0, _ = T.synth(D, K)
    xi, xz = HC.features(frames, zf, d0, c0, zs, D, REF), HC.features(frames, zf, d0, c0, zs, D, REF, "zero")
    fb = list(HC.FEEDBACK_H)
    rest = [i for i in range(HC.N_FB) if i not in fb]
    assert torch.equal(xz[:, fb], torch.zeros_like(xz[:, fb]))
    assert torch.equal(xz[:, rest], xi[:, rest])
    assert xi[:, fb].abs().sum() > 0


def build():
    from latent.test_splat_v0 import inputs, perturb
    from latent.train_splat import build as tsb
    torch.manual_seed(0)
    trunk, head, _ = tsb(dev)
    perturb(head)
    trunk.eval(); head.eval()
    Dm, Km = 5, 4
    images, z_idx, is_ref, z_plane, frames = inputs(Dm, Km)
    return trunk, head, images, z_idx, is_ref, z_plane, frames


def base(trunk, head, images, z_idx, is_ref, z_plane, frames):
    Dm, Km = frames.shape[:2]
    zf = z_plane.repeat_interleave(Km)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outs = trunk(images, z_idx, is_ref, zf, z_plane, Km)
        d0, c0 = head(outs, images)
    return outs, frames.reshape(Dm * Km, GRID, GRID), zf, float(1 / (z_plane[1] - z_plane[0])), d0, c0


def check_init_identity_and_grads():
    """Zero-init: every iterate == run_vote's V bit-for-bit; one training step's gradient reaches the copy's last
    conv and never the base (d0, c0); after a nudge of the last conv the injection gets gradient too."""
    from latent.splat_v0 import run_vote
    trunk, head, images, z_idx, is_ref, z_plane, frames = build()
    with torch.no_grad():
        V = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames)
    outs, fr, zf, zs, d0, c0 = base(trunk, head, images, z_idx, is_ref, z_plane, frames)
    Dm = frames.shape[0]
    ri = int(is_ref.nonzero()[0, 0])
    corr = HC.HeadCorrector(head).to(dev).eval()
    Vs, _, _ = HC.iterate(corr, outs, images, fr, zf, d0, c0, zs, Dm, ri, 3)
    for Vk in Vs:
        assert torch.equal(Vk, V)
    corr.train()
    d0g, c0g = d0.clone().requires_grad_(True), c0.clone().requires_grad_(True)
    gt = torch.rand(Dm, GRID, GRID, device=dev)
    Vn, _, _ = HC.step(corr, outs, images, fr, zf, d0g, c0g, zs, Dm, ri)
    (Vn - gt).abs().mean().backward()
    last = corr.dpt.scratch.output_conv2[-1]
    assert d0g.grad is None and c0g.grad is None
    assert last.weight.grad is not None and last.weight.grad.abs().sum() > 0
    # the feedback reaches the last conv's gradient from step 0: its grad changes when only the feedback changes
    g_iter = last.weight.grad.clone()
    corr.zero_grad()
    Vz, _, _ = HC.step(corr, outs, images, fr, zf, d0, c0, zs, Dm, ri, "zero")
    (Vz - gt).abs().mean().backward()
    assert not torch.allclose(last.weight.grad, g_iter)
    with torch.no_grad():
        last.weight.normal_(0, 1e-2)
    corr.zero_grad()
    Vn, _, _ = HC.step(corr, outs, images, fr, zf, d0, c0, zs, Dm, ri)
    (Vn - gt).abs().mean().backward()
    assert corr.inj.weight.grad.abs().sum() > 0 and all(p.grad is None for p in head.parameters())


CHECKS = [check_ref_residual, check_zero_mode, check_init_identity_and_grads]


@pytest.mark.parametrize("check", CHECKS, ids=[c.__name__ for c in CHECKS])
def test_check(check):
    check()


_feat = HC.features


def _feat_wrong_ref(frames, z_frame, d, logc, z_scale, D, ref_idx, mode="iter", gt=None):
    return _feat(frames, z_frame, d, logc, z_scale, D, ref_idx + 1, mode, gt)        # BROKEN: wrong frame


def _feat_zero_ignored(frames, z_frame, d, logc, z_scale, D, ref_idx, mode="iter", gt=None):
    return _feat(frames, z_frame, d, logc, z_scale, D, ref_idx, "iter" if mode == "zero" else mode, gt)


_init = HC.HeadCorrector.__init__


def _no_zero_init(self, *a, **k):
    _init(self, *a, **k)
    torch.nn.init.normal_(self.dpt.scratch.output_conv2[-1].weight, std=1e-2)


def _starved_inj(self, *a, **k):
    _init(self, *a, **k)
    torch.nn.init.zeros_(self.inj.weight)                                              # BROKEN: overfit-1 bug


FAULTS = [("features", _feat_wrong_ref, check_ref_residual), ("features", _feat_zero_ignored, check_zero_mode),
          ("init", _no_zero_init, check_init_identity_and_grads), ("init", _starved_inj, check_init_identity_and_grads)]


@pytest.mark.parametrize("name,broken,check", FAULTS, ids=[f"{f[0]}-{f[2].__name__}" for f in FAULTS])
def test_check_fires(monkeypatch, name, broken, check):
    if name == "init":
        monkeypatch.setattr(HC.HeadCorrector, "__init__", broken)
    else:
        monkeypatch.setattr(HC, name, broken)
    with pytest.raises(AssertionError):
        check()
