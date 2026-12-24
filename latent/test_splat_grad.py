"""vote(): an empty voxel next to a pixel must not blow up the gradient (docs/148 §8h). CPU, synthetic.

    python -m pytest -q latent/test_splat_grad.py
"""
import torch

import latent.splat_v0 as SV


def run(w_grad, monkeypatch):
    """3 planes, 1 frame each, plane 1 all zero (out of FOV): its voxels are empty and border planes 0 and 2."""
    monkeypatch.setattr(SV, "W_GRAD", w_grad)
    g = torch.Generator().manual_seed(0)
    frames = torch.rand(3, SV.GRID, SV.GRID, generator=g) * .9 + .1
    frames[1] = 0
    d = torch.zeros(3, SV.GRID, SV.GRID, 3, requires_grad=True)
    V, _, _ = SV.vote(frames, torch.tensor([-1., 0., 1.]), d, torch.zeros_like(frames), 1.0, 3)
    V.sum().backward()
    return V.detach(), float(d.grad.abs().max())


def test_empty_voxel_gradient(monkeypatch):
    default = SV.W_GRAD
    V0, g0 = run(0.0, monkeypatch)
    V1, g1 = run(default, monkeypatch)
    assert torch.equal(V0, V1)      # the output does not change
    assert g0 > 1e10                # the problem is real without the threshold
    assert 0 < g1 < 1e4             # and gone with it; normal voxels still pass gradient
