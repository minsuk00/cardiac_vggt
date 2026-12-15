"""Any-grid latent trunk (latent/trunk_g.py): equals latent/trunk.py at the 37 grid (fp32); at the 224
input's 16 grid: window mask, shapes/grad, zero read gate, frame-permutation invariance (+ fault cases)."""
import copy

import pytest
import torch

import latent.trunk as T
import latent.trunk_g as TG
from latent.model import _flex
from vggt.models.aggregator import Aggregator

dev = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention needs CUDA")


@pytest.mark.parametrize("gs,w", [(16, 3), (16, 1), (37, 2)])
def test_window_mask_matches_dense(gs, w):
    torch.manual_seed(0)
    P, PP = gs * gs, -(-gs * gs // 128) * 128
    n_q, n_k, h, d = 2, 3, 2, 16
    q = torch.randn(1, h, n_q * PP, d, device=dev)
    k = torch.randn(1, h, n_k * PP, d, device=dev)
    v = torch.randn(1, h, n_k * PP, d, device=dev)
    out = _flex(q, k, v, block_mask=TG.window_mask(n_q, n_k, w, gs, dev))
    tq, tk = torch.arange(n_q * PP, device=dev) % PP, torch.arange(n_k * PP, device=dev) % PP
    ok = (tq[:, None] < P) & (tk[None] < P) & ((tq[:, None] // gs - tk[None] // gs).abs() <= w) \
        & ((tq[:, None] % gs - tk[None] % gs).abs() <= w)
    ref = (q @ k.transpose(-1, -2) / d ** 0.5).masked_fill(~ok, float("-inf")).softmax(-1) @ v
    valid = tq < P
    assert torch.allclose(out[..., valid, :], ref[..., valid, :], atol=1e-4), (out[..., valid, :] - ref[..., valid, :]).abs().max()


def _inputs(D, K, R, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    images = torch.rand(D * K, 3, R, R, device=dev, generator=g)
    z_plane = torch.linspace(-0.3, 0.3, D, device=dev)
    z_frame = z_plane.repeat_interleave(K)
    is_ref = torch.zeros(D, K, dtype=torch.bool, device=dev); is_ref[D // 2] = True
    return images, z_frame.clone(), is_ref.flatten(), z_frame, z_plane


def _run(tr, inp, K, keep=None, bf16=False):
    """-> acc (sum over 'DPT' layers 0,1 of a fixed random projection of the 2048-d tokens)."""
    torch.manual_seed(1)
    W = torch.randn(2048, 8, device=dev) / 45
    old = T.DPT_INTERMEDIATE_LAYERS, TG.DPT_INTERMEDIATE_LAYERS
    T.DPT_INTERMEDIATE_LAYERS = TG.DPT_INTERMEDIATE_LAYERS = [0, 1]
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            def proj(j, t):
                if keep is not None:
                    keep.append(t.float())
                return t.float() @ W
            return tr(*inp, K, proj=proj)
    finally:
        T.DPT_INTERMEDIATE_LAYERS, TG.DPT_INTERMEDIATE_LAYERS = old


def test_equals_trunk_py_at_37():
    """Same weights, gs=37: LatentTrunkG == trunk.LatentTrunk in fp32 (outputs and grads), gate open."""
    torch.manual_seed(0)
    agg = Aggregator(depth=2).to(dev)
    a = T.LatentTrunk(copy.deepcopy(agg), window=3).to(dev).train()
    b = TG.LatentTrunkG(copy.deepcopy(agg), gs=37, window=3).to(dev).train()
    with torch.no_grad():
        a.gate.fill_(0.5); b.gate.fill_(0.5)
    K = 3
    inp = _inputs(2, K, 518)
    oa, ob = _run(a, inp, K), _run(b, inp, K)
    assert torch.allclose(oa, ob, atol=1e-4, rtol=0), (oa - ob).abs().max()
    oa.square().mean().backward(); ob.square().mean().backward()
    for n, p in a.named_parameters():
        if p.grad is None:
            continue
        q = dict(b.named_parameters())[n].grad
        assert torch.allclose(p.grad, q, atol=1e-5, rtol=1e-3), (n, (p.grad - q).abs().max())


@pytest.fixture(scope="module")
def trunk16():
    torch.manual_seed(0)
    return TG.LatentTrunkG(Aggregator(img_size=224, depth=2).to(dev), gs=16, window=3).to(dev)


def test_shapes_and_grad_224(trunk16):
    tr = trunk16.train()
    D, K = 2, 3
    with torch.no_grad():
        tr.gate.fill_(0.5)
    acc = _run(tr, _inputs(D, K, 224), K, bf16=True)
    assert acc.shape == (D * K, 256, 8) and torch.isfinite(acc).all()
    acc.square().mean().backward()
    assert tr.mix[0].attn.qkv.weight.grad.abs().sum() > 0
    assert tr.agg.frame_blocks[0].attn.qkv.weight.grad.abs().sum() > 0
    assert tr.gate.grad.abs().sum() > 0 and not tr.log_b.requires_grad
    assert all(p.grad is None for p in tr.agg.patch_embed.parameters())
    tr.zero_grad(set_to_none=True)
    with torch.no_grad():
        tr.gate.zero_()


def test_read_gate_zero_at_init_isolates_frames_224():
    torch.manual_seed(0)
    tr = TG.LatentTrunkG(Aggregator(img_size=224, depth=2).to(dev), gs=16, window=3).to(dev).eval()
    assert (tr.gate == 0).all()
    K = 2
    inp = _inputs(2, K, 224)
    inp2 = (inp[0].clone(),) + inp[1:]
    inp2[0][1:] = torch.rand_like(inp2[0][1:])
    with torch.no_grad():
        a, b = [], []
        _run(tr, inp, K, a); _run(tr, inp2, K, b)
        assert (a[-1][0] - b[-1][0]).abs().max() < 1e-5, (a[-1][0] - b[-1][0]).abs().max()
        tr.gate.fill_(1.0)
        a, b = [], []
        _run(tr, inp, K, a); _run(tr, inp2, K, b)
        assert (a[-1][0] - b[-1][0]).abs().max() > 1e-3


@pytest.mark.parametrize("K", [2, 3, 5])
def test_frame_permutation_invariant_224(trunk16, K):
    tr = trunk16.eval()
    with torch.no_grad():
        tr.gate.fill_(0.5)
        D = 3
        inp = _inputs(D, K, 224, seed=K)
        perm = torch.randperm(K)
        idx = (torch.arange(D)[:, None] * K + perm[None]).flatten().to(dev)
        a = _run(tr, inp, K)
        b = _run(tr, (inp[0][idx],) + tuple(x[idx] for x in inp[1:4]) + (inp[4],), K)
        r = (a[idx] - b).abs().max()
        assert torch.allclose(a[idx], b, atol=1e-4, rtol=0), (K, r)
        bad = torch.arange(D * K, device=dev)
        bad[0], bad[K] = K, 0
        c = _run(tr, (inp[0][bad],) + inp[1:], K)
        assert (a - c).abs()[1:K].max() > max(10 * r, 2e-4), (r, (a - c).abs()[1:K].max())
        tr.gate.zero_()
