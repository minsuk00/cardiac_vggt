"""Shape / identity checks for the E1 shared-latent decoder (latent/model.py)."""
import pytest
import torch

from latent.model import PATCH, TOK_DIM, Attn, LatentDecoder
from vggt.heads.dpt_head import DPTHead

dev = "cuda" if torch.cuda.is_available() else "cpu"


def _inputs(D, K):
    toks = [torch.randn(D * K, PATCH * PATCH, TOK_DIM, device=dev) for _ in range(4)]
    z_plane = torch.linspace(-0.5, 0.5, D, device=dev)
    frames = torch.rand(D, K, 256, 256, device=dev)
    return toks, z_plane, z_plane.repeat_interleave(K), frames


@pytest.fixture(scope="module")
def dpt():
    return DPTHead(dim_in=TOK_DIM, output_dim=4).to(dev)


def test_paint_shape_and_grad(dpt):
    m = LatentDecoder(dpt, mode="paint", dim=128, heads=4).to(dev)
    toks, zp, zf, fr = _inputs(2, 3)
    V, _ = m(toks, zp, zf, fr)
    assert V.shape == (2, 256, 256)
    V.mean().backward()
    assert m.stages[0].cross.q.weight.grad is not None and m.pe2d.grad is not None


def test_paint_does_not_touch_source_head(dpt):
    w0 = dpt.scratch.output_conv2[-1].weight.clone()
    m = LatentDecoder(dpt, mode="paint", dim=128, heads=4).to(dev)
    with torch.no_grad():
        m.dpt.scratch.output_conv2[-1].weight.add_(1.0)
    assert torch.equal(dpt.scratch.output_conv2[-1].weight, w0)


def test_gtae_path_k1(dpt):
    """gtae = paint with one frame per plane."""
    m = LatentDecoder(dpt, mode="paint", dim=128, heads=4).to(dev)
    V, _ = m(*_inputs(3, 1))
    assert V.shape == (3, 256, 256) and torch.isfinite(V).all()


def test_fine_is_identity_at_init_and_trains(dpt):
    """FineLatent's head is zero-init: output == the coarse-only decoder at init; its stem gets grad."""
    torch.manual_seed(0)
    m = LatentDecoder(dpt, mode="paint", dim=128, heads=4, fine=True).to(dev)
    inp = _inputs(3, 2)
    V, _ = m(*inp)
    fine, m.fine = m.fine, None
    V0, _ = m(*inp)
    m.fine = fine
    assert torch.allclose(V, V0, atol=1e-6)
    V.mean().backward()
    assert m.fine.head[-1].weight.grad.abs().sum() > 0


def test_copy_is_convex_combination():
    m = LatentDecoder(None, mode="copy", dim=128, heads=4).to(dev)
    toks, zp, zf, fr = _inputs(2, 4)
    V, aux = m(toks, zp, zf, fr)
    assert V.shape == (2, 256, 256)
    assert torch.allclose(aux["w"].sum(1), torch.ones(2, 256, 256, device=dev), atol=1e-5)
    assert (V >= fr.min(1).values - 1e-5).all() and (V <= fr.max(1).values + 1e-5).all()


def test_copy_k1_returns_the_frame():
    m = LatentDecoder(None, mode="copy", dim=128, heads=4).to(dev)
    toks, zp, zf, fr = _inputs(3, 1)
    V, _ = m(toks, zp, zf, fr)
    assert torch.allclose(V, fr[:, 0], atol=1e-6)


def _geom(D, K, dz=0.1):
    """Latent (D planes) and key (D*K frames, K per plane) geometry, as LatentDecoder builds it."""
    grid = torch.cartesian_prod(*(torch.arange(PATCH, device=dev),) * 2)
    zp = torch.arange(D, device=dev, dtype=torch.float32) * dz
    zf = zp.repeat_interleave(K)
    P = PATCH * PATCH
    return grid.repeat(D, 1), grid.repeat(D * K, 1), zp.repeat_interleave(P), zf.repeat_interleave(P)


def _dense_probs(a, x, y, pq, pk, zq, zk):
    """Reference attention probabilities (h, Nq, Nk) with the bias materialised."""
    def split(t):
        return t.view(t.shape[0], a.h, -1).transpose(0, 1)[None]
    q, k = a.rope(split(a.q(x)), pq[None])[0], a.rope(split(a.k(y)), pk[None])[0]
    d2 = ((pq[:, None].float() - pk[None].float()) ** 2).sum(-1)
    bias = -a.g[:, None, None] * d2 - a.log_b.exp()[:, None, None] * (zq[:, None] - zk[None]).abs()
    return (q @ k.transpose(1, 2) / q.shape[-1] ** 0.5 + bias).softmax(-1)


def test_attn_flex_matches_dense_reference():
    torch.manual_seed(0)
    a = Attn(64, 4).to(dev)
    D, K = 2, 2
    pq, pk, zq, zk = _geom(D, K)
    x, y = torch.randn(len(pq), 64, device=dev), torch.randn(len(pk), 64, device=dev)
    p = _dense_probs(a, x, y, pq, pk, zq, zk)
    v = a.v(y).view(len(pk), a.h, -1).transpose(0, 1)
    ref = a.o((p @ v).transpose(0, 1).reshape(len(pq), -1))
    out = a(x, y, pq, pk, zq, zk)
    assert torch.allclose(out, ref, atol=1e-4)
    w = torch.randn_like(ref)
    g_ref = torch.autograd.grad((ref * w).sum(), a.log_b)[0]
    g_out = torch.autograd.grad((out * w).sum(), a.log_b)[0]
    assert torch.allclose(g_out, g_ref, rtol=1e-3, atol=1e-5), (g_out, g_ref)


def test_window_attn_matches_dense_masked_reference():
    """Attn with the 64x64 xy-window BlockMask == dense attention with the window mask materialised,
    and a key outside every query's window gets zero gradient (window locality)."""
    from latent.model64 import N, window_mask
    torch.manual_seed(0)
    a = Attn(64, 4).to(dev)
    D, K, w = 2, 1, 3
    grid = torch.cartesian_prod(*(torch.arange(N, device=dev),) * 2)
    pq, pk = grid.repeat(D, 1), grid.repeat(D * K, 1)
    zq = torch.arange(D, device=dev, dtype=torch.float32).repeat_interleave(N * N) * 0.1
    zk = zq.clone()
    x = torch.randn(len(pq), 64, device=dev)
    y = torch.randn(len(pk), 64, device=dev, requires_grad=True)
    out = a(x, y, pq, pk, zq, zk, window_mask(D, D * K, w, dev))
    with torch.no_grad():
        def split(t):
            return t.view(t.shape[0], a.h, -1).transpose(0, 1)
        q, k = a.rope(split(a.q(x))[None], pq[None])[0], a.rope(split(a.k(y))[None], pk[None])[0]
        d = (pq[:, None] - pk[None]).abs()
        inside = (d <= w).all(-1)
        bias = -a.g[:, None, None] * (d.float() ** 2).sum(-1) - a.log_b.exp()[:, None, None] * (zq[:, None] - zk[None]).abs()
        s = (q @ k.transpose(1, 2) / q.shape[-1] ** 0.5 + bias).masked_fill(~inside, float("-inf"))
        ref = a.o((s.softmax(-1) @ split(a.v(y))).transpose(0, 1).reshape(len(pq), -1))
    assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()
    q0 = 10 * N + 10                                       # query cell (10, 10) of plane 0
    gy = torch.autograd.grad(out[q0].sum(), y)[0].abs().sum(-1)
    assert gy[inside[q0]].sum() > 0 and gy[~inside[q0]].sum() == 0


def test_latent64_shape_and_grad():
    from latent.model64 import Latent64
    m = Latent64(dim=64, heads=4, stages=1).to(dev).train()
    toks, zp, zf, fr = _inputs(2, 2)
    V, _ = m(toks, zp, zf, fr)
    assert V.shape == (2, 256, 256) and torch.isfinite(V).all()
    V.mean().backward()
    assert m.stem[0].weight.grad.abs().sum() > 0 and m.proj[0][1].weight.grad.abs().sum() > 0
    assert m.stages[0].cross.log_b.grad is not None


def test_latent64_frame_permutation_invariant_with_log_n():
    """No slot order: permuting each plane's K frames (tokens + pixels together) leaves the latent
    unchanged, for several K (variable N), with log-N scaling on. Checked on the latent, not V: at init
    the decoder output barely depends on the input (a mis-paired permutation moved V by only 8e-5,
    vs 3e-3 on the latent -- measured)."""
    from latent.model64 import Latent64
    torch.manual_seed(0)
    m = Latent64(dim=64, heads=4, stages=1, log_n=True).to(dev).eval()
    lat = []
    m.stages[0].register_forward_hook(lambda mod, i, o: lat.append(o))
    for K in (2, 3, 5):
        D = 2
        toks, zp, zf, fr = _inputs(D, K)
        perm = torch.randperm(K)
        idx = (torch.arange(D)[:, None] * K + perm[None]).flatten().to(dev)
        lat.clear()
        with torch.no_grad():
            m(toks, zp, zf, fr)
            m([t[idx] for t in toks], zp, zf, fr[:, perm.to(dev)])
            m([t[idx] for t in toks], zp, zf, fr)                      # fault: tokens and pixels mis-paired
        assert torch.allclose(lat[0], lat[1], atol=1e-5), (K, (lat[0] - lat[1]).abs().max())
        assert (lat[0] - lat[2]).abs().max() > 1e-3                    # the check can fail


def test_rand_cand_uniform_distinct():
    import numpy as np
    from latent.train import rand_cand
    c = rand_cand(7, 60, 8, np.random.default_rng(0))
    assert c.shape == (7, 8) and c.min() >= 0 and c.max() < 60
    assert all(len(set(r)) == 8 for r in c.tolist())


def test_attn_is_local_at_init_with_identical_content():
    """Every query and every key carries the SAME content, so only position can route attention:
    a latent token must put far more than chance mass on its own (plane, patch) key and own plane."""
    torch.manual_seed(0)
    a = Attn(256, 16).to(dev)
    D, K = 3, 2
    pq, pk, zq, zk = _geom(D, K)
    x = torch.randn(1, 256, device=dev).expand(len(pq), -1)
    y = torch.randn(1, 256, device=dev).expand(len(pk), -1)
    with torch.no_grad():
        p = _dense_probs(a, x, y, pq, pk, zq, zk).mean(0)                         # head-averaged
    P = PATCH * PATCH
    qi = torch.arange(len(pq), device=dev)
    own = torch.stack([p[qi, (qi // P) * K * P + j * P + qi % P] for j in range(K)], 1).sum(1)   # own key(s)
    own_plane = p.view(len(pq), D, K * P)[qi, qi // P].sum(-1)
    chance_key, chance_plane = K / len(pk), 1 / D
    assert own.mean() > 50 * chance_key, (own.mean(), chance_key)
    assert own_plane.mean() > 2 * chance_plane, (own_plane.mean(), chance_plane)
