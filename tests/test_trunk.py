"""Latent trunk (latent/trunk.py): window mask, shapes/grad, zero read gate, frame-permutation invariance."""
import pytest
import torch

import latent.trunk as T
from latent.model import _flex
from vggt.models.aggregator import Aggregator

dev = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention needs CUDA")


def test_window_mask37_matches_dense():
    """flex with window_mask37 == dense attention with the 37x37 xy window + pad masks materialised."""
    torch.manual_seed(0)
    n_q, n_k, w, h, d = 2, 3, 2, 2, 16
    q = torch.randn(1, h, n_q * T.PP, d, device=dev)
    k = torch.randn(1, h, n_k * T.PP, d, device=dev)
    v = torch.randn(1, h, n_k * T.PP, d, device=dev)
    out = _flex(q, k, v, block_mask=T.window_mask37(n_q, n_k, w, dev))
    tq, tk = torch.arange(n_q * T.PP, device=dev) % T.PP, torch.arange(n_k * T.PP, device=dev) % T.PP
    ok = (tq[:, None] < T.P) & (tk[None] < T.P) & ((tq[:, None] // 37 - tk[None] // 37).abs() <= w) \
        & ((tq[:, None] % 37 - tk[None] % 37).abs() <= w)
    s = (q @ k.transpose(-1, -2) / d ** 0.5).masked_fill(~ok, float("-inf"))
    ref = s.softmax(-1) @ v
    valid = tq < T.P
    assert torch.allclose(out[..., valid, :], ref[..., valid, :], atol=1e-4), (out[..., valid, :] - ref[..., valid, :]).abs().max()


@pytest.fixture(scope="module", params=["eager", "opt"])
def trunk(request):
    """Every trunk test runs on latent/trunk.py and on the compiled latent/trunk_opt.py."""
    from latent.trunk_opt import LatentTrunkOpt
    torch.manual_seed(0)
    agg = Aggregator(depth=2).to(dev)
    cls = T.LatentTrunk if request.param == "eager" else LatentTrunkOpt
    tr = cls(agg, window=3).to(dev)
    return tr


def _inputs(D, K, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    images = torch.rand(D * K, 3, 518, 518, device=dev, generator=g)
    z_plane = torch.linspace(-0.3, 0.3, D, device=dev)
    z_frame = z_plane.repeat_interleave(K)
    is_ref = torch.zeros(D, K, dtype=torch.bool, device=dev); is_ref[D // 2] = True
    return images, z_frame.clone(), is_ref.flatten(), z_frame, z_plane


def _run(tr, inp, K, keep=None, bf16=True):
    """-> acc (sum over 'DPT' layers 0,1 of a fixed random projection of the 2048-d tokens)."""
    torch.manual_seed(1)
    W = torch.randn(2048, 8, device=dev) / 45
    old = T.DPT_INTERMEDIATE_LAYERS
    T.DPT_INTERMEDIATE_LAYERS = [0, 1]
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            def proj(j, t):
                if keep is not None:
                    keep.append(t.float())
                return t.float() @ W
            return tr(*inp, K, proj=proj)
    finally:
        T.DPT_INTERMEDIATE_LAYERS = old


def test_shapes_and_grad(trunk):
    trunk.train()
    D, K = 2, 3
    with torch.no_grad():
        trunk.gate.fill_(0.5)
    acc = _run(trunk, _inputs(D, K), K)
    assert acc.shape == (D * K, T.P, 8) and torch.isfinite(acc).all()
    acc.square().mean().backward()
    g = trunk.mix[0].attn.qkv.weight.grad
    assert g is not None and g.abs().sum() > 0                           # write/self/read weights
    assert trunk.agg.frame_blocks[0].attn.qkv.weight.grad.abs().sum() > 0
    assert trunk.gate.grad.abs().sum() > 0 and not trunk.log_b.requires_grad          # fixed |dz| slopes
    assert all(p.grad is None for p in trunk.agg.patch_embed.parameters())
    trunk.zero_grad(set_to_none=True)
    with torch.no_grad():
        trunk.gate.zero_()


@pytest.mark.parametrize("kind", ["eager", "opt"])
def test_read_gate_zero_at_init_isolates_frames(kind):
    """Fresh trunk: gate == 0, so a frame's tokens do not depend on any OTHER frame (the read is the
    only cross-frame path into frame tokens); with the gate open they do (the check can fail)."""
    from latent.trunk_opt import LatentTrunkOpt
    torch.manual_seed(0)
    cls = T.LatentTrunk if kind == "eager" else LatentTrunkOpt
    tr = cls(Aggregator(depth=2).to(dev), window=3).to(dev).eval()
    assert (tr.gate == 0).all()
    D, K = 2, 2
    inp = _inputs(D, K)
    inp2 = (inp[0].clone(),) + inp[1:]
    inp2[0][1:] = torch.rand_like(inp2[0][1:])                           # change every frame but frame 0
    with torch.no_grad():
        a, b = [], []
        _run(tr, inp, K, a); _run(tr, inp2, K, b)
        assert (a[-1][0] - b[-1][0]).abs().max() < 1e-5, (a[-1][0] - b[-1][0]).abs().max()
        tr.gate.fill_(1.0)                                                # random init: ls1 = 0.01 scales the read
        a, b = [], []
        _run(tr, inp, K, a); _run(tr, inp2, K, b)
        assert (a[-1][0] - b[-1][0]).abs().max() > 1e-3


@pytest.mark.parametrize("K", [2, 3, 5])
def test_frame_permutation_invariant(trunk, K):
    """Permuting each plane's K frames permutes the outputs the same way (no slot order), for variable K,
    gate open; fault case: swapping two frames ACROSS planes changes the output."""
    trunk.eval()
    with torch.no_grad():
        trunk.gate.fill_(0.5)
        D = 3
        inp = _inputs(D, K, seed=K)
        perm = torch.randperm(K)
        idx = (torch.arange(D)[:, None] * K + perm[None]).flatten().to(dev)
        a = _run(trunk, inp, K, bf16=False)                              # fp32: bf16 ulp would hide a real error
        b = _run(trunk, (inp[0][idx],) + tuple(x[idx] for x in inp[1:4]) + (inp[4],), K, bf16=False)
        assert torch.allclose(a[idx], b, atol=1e-4, rtol=0), (K, (a[idx] - b).abs().max())
        bad = torch.arange(D * K, device=dev)
        bad[0], bad[K] = K, 0                                            # frame of plane 0 <-> plane 1
        c = _run(trunk, (inp[0][bad],) + inp[1:], K, bf16=False)
        r = (a[idx] - b).abs().max()
        assert (a - c).abs()[1:K].max() > max(10 * r, 2e-4), (r, (a - c).abs()[1:K].max())   # plane 0's untouched frames change
        trunk.gate.zero_()
