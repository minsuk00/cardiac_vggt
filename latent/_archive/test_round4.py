"""docs/143 round 4: CBoost (c-only lr), its fold into a plain VoteHead, the phase-supervised c loss, the param
groups, and the probe variants' undo. GPU; synthetic inputs (no data).

    python -m pytest -q latent/test_round4.py
"""
import gc

import numpy as np
import pytest
import torch

from latent import train_splat as TSP
from latent import train_trunk as TT
from latent.splat_v0 import GRID
from latent._archive.test_splat_r3 import inputs

dev = torch.device("cuda:0")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    trunk, head, _ = TSP.build(dev)
    trunk.eval(); head.eval()
    yield trunk, head
    del trunk, head
    gc.collect(); torch.cuda.empty_cache()


def run(trunk, head, D=4, K=3):
    images, z_idx, is_ref, z_plane, frames = inputs(D, K, 224)
    with torch.no_grad():
        outs = trunk(images, z_idx, is_ref, z_plane.repeat_interleave(K), z_plane, K)
        return head(outs, images)


def test_cboost_identity_and_fold(model):
    trunk, head = model
    last = head.dpt.scratch.output_conv2[2]
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():                                            # a trained-looking head
        last.weight.copy_(torch.randn(last.weight.shape, generator=g) * 1e-2)
        last.bias.copy_(torch.randn(last.bias.shape, generator=g) * 1e-2)
    d0, c0 = run(trunk, head)
    head.cboost = TSP.CBoost(head).to(dev)
    try:
        d1, c1 = run(trunk, head)
        assert torch.equal(d0, d1) and torch.equal(c0, c1)           # zero-init: identical function
        with torch.no_grad():
            head.cboost.w.copy_(torch.randn(head.cboost.w.shape, generator=g) * 1e-2)
            head.cboost.b.fill_(0.3)
        d2, c2 = run(trunk, head)
        assert torch.equal(d0, d2) and not torch.allclose(c0, c2)    # boost moves c only
        sd = TSP.export_state(trunk, head)
        assert not any(k.startswith("head.cboost.") for k in sd)
        groups = TSP.param_groups(trunk, head, 2e-4, 1e-5, 1e-5, 1e-4)
        assert len(groups) == 4 and groups[3]["lr"] == 1e-4
        assert {id(p) for p in groups[3]["params"]} == {id(head.cboost.w), id(head.cboost.b)}
        assert any(p is last.weight for p in groups[2]["params"])
    finally:
        del head.cboost
        last._forward_hooks.clear()
    saved = {k: v.clone() for k, v in head.state_dict().items()}
    TT.load_trainable(trunk, head, sd)                               # the folded weights in a plain head
    d3, c3 = run(trunk, head)
    torch.testing.assert_close(d3, d2)
    torch.testing.assert_close(c3, c2, atol=2e-3, rtol=2e-3)         # bf16 head: one conv vs two summed
    head.load_state_dict(saved)
    assert len(TSP.param_groups(trunk, head, 2e-4, 1e-5, 1e-5)) == 3  # default: no boost group


def test_csup_loss_and_rho():
    D, K = 3, 5
    frames = torch.rand(D, K, GRID, GRID, device=dev)
    frames[:, :, :10] = 0                                            # out of FOV rows
    s_full = np.random.default_rng(0).normal(size=(D, 60))
    cand = np.stack([np.arange(K) + 7 * z for z in range(D)])
    ep = {"s": s_full, "cand": cand, "ref": 1}
    s = torch.as_tensor(s_full[np.arange(D)[:, None], cand], dtype=torch.float32, device=dev)
    logc = (s[..., None, None] + 2.0).expand(D, K, GRID, GRID).reshape(D * K, GRID, GRID).contiguous()
    assert float(TSP.csup_loss(logc, frames, ep)) < 1e-6             # c-bar = s + const -> KL 0
    assert abs(TSP.rho_c(logc, frames, ep) - 1.0) < 1e-6
    flat = torch.zeros_like(logc)
    l1 = float(TSP.csup_loss(flat, frames, ep))
    assert l1 > 0
    bad = logc.clone().view(D, K, GRID, GRID)
    bad[1] = -bad[1] * 5                                             # wrong only on the reference plane
    assert float(TSP.csup_loss(bad.reshape(D * K, GRID, GRID), frames, ep)) < 1e-6
    logc_r = logc.clone().requires_grad_(True)
    TSP.csup_loss(-logc_r, frames, ep).backward()
    gref = logc_r.grad.view(D, K, GRID, GRID)[1]
    assert float(gref.abs().max()) == 0.0                            # no gradient into the reference plane


def test_probe_variants_undo(model):
    from latent import probe_vote as PV
    trunk, head = model
    g0 = trunk.gate.data.clone()
    f0, i0 = head.forward, TSP.inputs
    for name in PV.variants():
        undo = PV.apply(name, trunk, head)
        if name.startswith("gate"):
            a, b = (int(x) for x in name[4:].split("-"))
            assert float(trunk.gate.data[a:b + 1].abs().max()) == 0
        if name.startswith("tau"):
            d, c = run(trunk, head)
            undo()
            d0, c0 = run(trunk, head)
            torch.testing.assert_close(c, c0 / float(name[3:]))
        elif name == "noref":                                        # called as train_splat.forward does (4 args)
            assert TSP.inputs.__code__.co_argcount == i0.__code__.co_argcount
            undo()
        else:
            undo()
        assert torch.equal(trunk.gate.data, g0) and TSP.inputs is i0 and head.forward == f0
