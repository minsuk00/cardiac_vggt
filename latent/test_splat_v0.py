"""Goal Step 1 tests for latent/splat_v0.py (real CardioStitch 224 weights, synthetic inputs; GPU).

    python -m pytest latent/test_splat_v0.py -q
"""
import numpy as np
import pytest
import torch

from latent.splat_v0 import C_MAX, GRID, fetch, run_vote, vote
from latent.train_splat import build

dev = torch.device("cuda:0")
DZ = 10.0


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    trunk, head, _ = build(dev)
    return trunk, head


def inputs(D, K, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(D * K, 3, 224, 224, generator=g).to(dev)
    frames = torch.rand(D, K, GRID, GRID, generator=g).to(dev)
    frames[:, :, :20] = 0.0                                                         # out-of-FOV rows (gated)
    z_plane = ((torch.arange(D) - (D - 1) / 2) * DZ / 90.0).to(dev)
    z_idx = z_plane.repeat_interleave(K)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev)
    is_ref[(D // 2) * K + K // 2] = True
    return images, z_idx, is_ref, z_plane, frames


def stack_err(V, frames, w=None):
    """max |V - weighted mean of ALL the plane's frames| over the plane's field of view (pixels where any frame
    is > 1e-3; dark pixels inside it vote). Outside it no frame votes (V there = float-rounding trilinear bleed)."""
    m = (frames > 1e-3).any(1)
    g = torch.ones_like(frames) * (1.0 if w is None else w)
    ref = (frames * g).sum(1) / g.sum(1)
    return float((V - ref).abs()[m].max())


def perturb(head, scale=1e-2, seed=1):
    """Non-zero last conv so Delta and c depend on the tokens (as after training)."""
    last = head.dpt.scratch.output_conv2[2]
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        last.weight.copy_(torch.randn(last.weight.shape, generator=g) * scale)
        last.weight[3] *= 30.0                                                       # c: O(1) spread
    return last


def reset(last):
    with torch.no_grad():
        last.weight.zero_(); last.bias.zero_()


def test_init_is_equal_weight_stack(model):
    trunk, head = model
    trunk.eval(); head.eval()
    images, z_idx, is_ref, z_plane, frames = inputs(4, 3)
    with torch.no_grad():
        V, x = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
    assert V.shape == (4, GRID, GRID)
    assert float(x["d"].abs().max()) == 0.0 and float(x["logc"].abs().max()) == 0.0
    err = stack_err(V, frames)
    assert err < 1e-4, err


def test_weights_normalised():
    D, K = 3, 5
    frames = torch.rand(D * K, GRID, GRID, device=dev)
    z = ((torch.arange(D) - (D - 1) / 2) * DZ / 90.0).to(dev).repeat_interleave(K)
    d = torch.zeros(D * K, GRID, GRID, 3, device=dev)
    # weight ratios up to ~e^8: a neighbour's float-rounding trilinear bleed (~1e-6 of its weight) stays < 1e-3
    logc = torch.randn(D * K, GRID, GRID, device=dev)
    with torch.no_grad():
        V, wsum, _ = vote(frames, z, d, logc, 90.0 / DZ, D)
        V2, _, _ = vote(frames, z, d, logc + 7.0, 90.0 / DZ, D)                      # a constant shift cancels
    w = logc.exp().view(D, K, GRID, GRID)
    assert stack_err(V, frames.view(D, K, GRID, GRID), w) < 1e-3
    assert stack_err(V, frames.view(D, K, GRID, GRID)) > 1e-2                        # weights matter (fault check)
    assert (V - V2).abs().max() < 1e-4


def test_shapes_grad(model):
    trunk, head = model
    trunk.train(); head.train()
    images, z_idx, is_ref, z_plane, frames = inputs(4, 3)
    V = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames)
    V.mean().backward()
    last = head.dpt.scratch.output_conv2[2]
    assert last.weight.grad is not None and float(last.weight.grad.abs().sum()) > 0   # zero-init layer learns
    for p in list(trunk.parameters()) + list(head.parameters()):
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    trunk.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
    # after a non-zero last layer, gradient reaches the trunk (write/read weights, gates)
    lst = perturb(head)
    V = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames)
    V.mean().backward()
    assert float(trunk.gate.grad.abs().sum()) > 0              # read gates are zero-init: they open first
    with torch.no_grad():
        trunk.gate.fill_(0.05)
    trunk.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
    V = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames)
    V.mean().backward()
    with torch.no_grad():
        trunk.gate.zero_()
    assert float(trunk.mix[23].attn.qkv.weight.grad.abs().sum()) > 0                 # then write/self/read learn
    assert float(trunk.agg.frame_blocks[0].attn.qkv.weight.grad.abs().sum()) > 0
    trunk.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
    reset(lst)


def test_permutation_invariant_within_plane(model):
    trunk, head = model
    trunk.eval(); head.eval()
    D, K = 4, 6
    images, z_idx, is_ref, z_plane, frames = inputs(D, K, seed=3)
    last = perturb(head)
    with torch.no_grad():
        trunk.gate.fill_(0.05)          # open the reads: the latent write/self/read path is exercised (gate 0 = per-frame)
    rng = np.random.default_rng(0)
    perm = torch.as_tensor(np.concatenate([z * K + rng.permutation(K) for z in range(D)]), device=dev)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False   # fp32: the logic, not rounding
    with torch.no_grad():
        V, x = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True, amp=False)
        Vp = run_vote(trunk, head, images[perm], z_idx[perm], is_ref[perm], z_plane,
                      frames.reshape(D * K, GRID, GRID)[perm].view(D, K, GRID, GRID), amp=False)
        # fault case: pixels permuted but tokens not -> each frame's Delta / c applied to another frame
        Vf = run_vote(trunk, head, images, z_idx, is_ref, z_plane,
                      frames.reshape(D * K, GRID, GRID)[perm].view(D, K, GRID, GRID), amp=False)
        trunk.gate.zero_()
        V0 = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, amp=False)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    reset(last)
    assert (V - V0).abs().max() > 1e-3                                               # the opened reads change V
    assert float(x["d"].abs().mean()) > 1e-3 and float(x["logc"].std()) > 0.1      # the test is not vacuous
    ok, bad = (V - Vp).abs().max().item(), (V - Vf).abs().max().item()
    print(f"perm max|dV| {ok:.2e}  fault {bad:.2e}")
    assert ok < 2e-2 and (V - Vp).abs().mean() < 1e-3
    assert bad > 10 * ok


@pytest.mark.parametrize("K", [1, 2, 7, 17])
def test_any_n(model, K):
    trunk, head = model
    trunk.eval(); head.eval()
    images, z_idx, is_ref, z_plane, frames = inputs(3, K, seed=K)
    with torch.no_grad():
        V = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames)
    assert V.shape == (3, GRID, GRID) and torch.isfinite(V).all()
    assert stack_err(V, frames) < 1e-4                                                # init: equal-weight stack, any K


def test_large_confidence_finite(model):
    """c is read in the log domain and soft-bounded: a raw 100 (e^100 overflows) gives c ~ C_MAX, finite V."""
    trunk, head = model
    trunk.eval(); head.eval()
    last = head.dpt.scratch.output_conv2[2]
    with torch.no_grad():
        last.bias[3] = 100.0
    images, z_idx, is_ref, z_plane, frames = inputs(3, 4, seed=9)
    with torch.no_grad():
        V, x = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
    reset(last)
    assert C_MAX - 0.1 < float(x["logc"].min()) and float(x["logc"].max()) <= C_MAX and torch.isfinite(V).all()
    assert stack_err(V, frames) < 1e-4                                                # constant c: equal weights


def test_dark_pixel_votes():
    """A dark (0) frame inside the plane's FOV votes: V = mean incl. the 0 (the old per-frame intensity gate
    dropped it and biased V bright)."""
    D, K = 2, 2
    frames = torch.full((D * K, GRID, GRID), 0.6, device=dev)
    frames[0, 100:120, 100:120] = 0.0                                               # dark tissue in frame 0
    z = ((torch.arange(D) - (D - 1) / 2) * DZ / 90.0).to(dev).repeat_interleave(K)
    with torch.no_grad():
        V, _, cov = vote(frames, z, torch.zeros(D * K, GRID, GRID, 3, device=dev), torch.zeros(D * K, GRID, GRID, device=dev), 90.0 / DZ, D)
    assert abs(float(V[0, 110, 110]) - 0.3) < 1e-4 and float(cov[0, 110, 110]) > 1.9


def test_delta_no_starvation():
    """Delta moves the high-c frame away: the voxel it left is reached only by a frame with weight ~e^-28;
    V there must be that frame's value (not pulled to 0 by an absolute eps)."""
    D, K = 1, 2
    frames = torch.stack([torch.full((GRID, GRID), 0.8), torch.full((GRID, GRID), 0.4)]).to(dev)
    d = torch.zeros(K, GRID, GRID, 3, device=dev)
    d[0, ..., 0] = 0.5                                                               # frame 0 shifted +x
    logc = torch.zeros(K, GRID, GRID, device=dev)
    logc[0] = 14.0; logc[1] = -14.0
    with torch.no_grad():
        V, wsum, _ = vote(frames, torch.zeros(K, device=dev), d, logc, 90.0 / DZ, D)
    assert float(wsum[0, 128, 10]) < 1e-11                                            # only frame 1 reaches x << 0
    assert abs(float(V[0, 128, 10]) - 0.4) < 1e-4
    assert abs(float(V[0, 128, 250]) - 0.8) < 1e-3                                    # frame 0 wins where both land


def test_no_starvation():
    """One plane's c far below another's (spread 300) must not black out that plane (global-shift fault)."""
    D, K = 3, 4
    frames = torch.rand(D * K, GRID, GRID, device=dev) + 0.01
    z = ((torch.arange(D) - (D - 1) / 2) * DZ / 90.0).to(dev).repeat_interleave(K)
    d = torch.zeros(D * K, GRID, GRID, 3, device=dev)
    logc = torch.randn(D * K, GRID, GRID, device=dev)
    logc[:K] += 150.0; logc[-K:] -= 150.0
    with torch.no_grad():
        V, _, _ = vote(frames, z, d, logc, 90.0 / DZ, D)
    w = torch.softmax(logc.view(D, K, GRID, GRID), 1)
    assert stack_err(V, frames.view(D, K, GRID, GRID), w) < 1e-3
    assert float(V[-1].mean()) > 0.2                                                  # not blacked out


def test_fetch_v4():
    """V4 fetch: zero offset + equal logits + neighbours excluded -> the plane's frame mean; neighbours enter
    with the bias; frame order within a plane does not matter."""
    D, K = 4, 3
    frames = torch.rand(D * K, GRID, GRID, device=dev) + 0.01
    d = torch.zeros(D * K, GRID, GRID, 3, device=dev)
    logc = torch.zeros(D * K, GRID, GRID, device=dev)
    V, own = fetch(frames, d, logc, D, K, torch.tensor(-1e4, device=dev))
    # 1e-4: grid_sample at linspace grid points is off-node by float rounding (measured 2.3e-5)
    assert (V - frames.view(D, K, GRID, GRID).mean(1)).abs().max() < 1e-4 and (own - 1).abs().max() < 1e-6
    V0, own0 = fetch(frames, d, logc, D, K, torch.tensor(0.0, device=dev))           # z, z+-1 all equal
    f = frames.view(D, K, GRID, GRID).mean(1)
    assert (V0[1] - (f[0] + f[1] + f[2]) / 3).abs().max() < 1e-4
    assert (V0[0] - (f[0] + f[1]) / 2).abs().max() < 1e-4                              # edge plane: no z-1
    logc = torch.randn(D * K, GRID, GRID, device=dev)
    d = torch.randn(D * K, GRID, GRID, 3, device=dev) * 0.01
    perm = torch.cat([z * K + torch.randperm(K) for z in range(D)]).to(dev)
    V1, _ = fetch(frames, d, logc, D, K, torch.tensor(-2.0, device=dev))
    V2, _ = fetch(frames[perm], d[perm], logc[perm], D, K, torch.tensor(-2.0, device=dev))
    assert (V1 - V2).abs().max() < 1e-5


def test_arms_run(model):
    """V1 confidence term and V2 rigid shift: finite, grad reaches c / the shift layer."""
    from latent.splat_v0 import VoteHead
    from latent.train_splat import conf_loss
    trunk, head = model
    trunk.train(); head.train()
    D, K = 3, 4
    images, z_idx, is_ref, z_plane, frames = inputs(D, K, seed=5)
    last = perturb(head)
    V, x = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
    lc = conf_loss(frames, x, torch.rand(D, GRID, GRID, device=dev), 1.0, 0.01)
    lc.backward()
    assert torch.isfinite(lc) and float(last.weight.grad[3].abs().sum()) > 0
    assert float(last.weight.grad[:3].abs().sum()) == 0                               # no gradient into Delta
    trunk.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
    reset(last)
    rig = VoteHead(head.dpt, rigid=True).to(dev)
    V = run_vote(trunk, rig, images, z_idx, is_ref, z_plane, frames)
    V.mean().backward()
    assert float(rig.shift.weight.grad.abs().sum()) > 0
    trunk.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
