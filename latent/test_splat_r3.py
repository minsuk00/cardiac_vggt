"""docs/139 Step 1 tests: input resolution 224 / 336 / 518, splat_res, random reference plane (arm Rref). GPU;
real CardioStitch weights (224 ckpt at 224, the 518 paper ckpt at 336 / 518), synthetic images.

    python -m pytest latent/test_splat_r3.py -q -s
"""
import gc

import numpy as np
import pytest
import torch

from latent import train as L
from latent import train_splat as TSP
import latent.train_trunk_seq as TS
from latent.splat_v0 import GRID, run_vote, vote

dev = torch.device("cuda:0")
DZ = 10.0
ARMS = [(224, 0), (336, 336), (518, 518), (224, 518)]      # (img, splat_res): R, R336, R518, R224s518


@pytest.fixture(scope="module", params=ARMS, ids=[f"img{i}_s{s}" for i, s in ARMS])
def model(request):
    img, sr = request.param
    torch.manual_seed(0)
    trunk, head, cfg = TSP.build(dev, img=img, splat_res=sr)
    yield img, sr or GRID, trunk, head
    del trunk, head
    gc.collect(); torch.cuda.empty_cache()


def inputs(D, K, img, seed=0, smooth=False):
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(D * K, 3, img, img, generator=g).to(dev)
    if smooth:                                    # low-frequency content: resample-then-splat ~ identity
        yy, xx = torch.meshgrid(torch.linspace(0, 1, GRID), torch.linspace(0, 1, GRID), indexing="ij")
        a = torch.rand(D, K, 3, generator=g)
        frames = (0.5 + 0.2 * a[..., :1, None] * torch.sin(3 * xx + 6 * a[..., 1:2, None])
                  + 0.2 * a[..., 2:3, None] * torch.cos(2 * yy)).to(dev)                # (D, K, 256, 256)
    else:
        frames = torch.rand(D, K, GRID, GRID, generator=g).to(dev)
    frames[:, :, :20] = 0.0                                                         # out-of-FOV rows
    z_plane = ((torch.arange(D) - (D - 1) / 2) * DZ / 90.0).to(dev)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev)
    is_ref[(D // 2) * K + K // 2] = True
    return images, z_plane.repeat_interleave(K), is_ref, z_plane, frames


def perturb(head, seed=1):
    last = head.dpt.scratch.output_conv2[2]
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        last.weight.copy_(torch.randn(last.weight.shape, generator=g) * 1e-2)
        last.weight[3] *= 30.0
    return last


def reset(last):
    with torch.no_grad():
        last.weight.zero_(); last.bias.zero_()


def test_shapes_grad(model):
    img, S, trunk, head = model
    trunk.train(); head.train()
    D, K = 4, 3
    images, z_idx, is_ref, z_plane, frames = inputs(D, K, img)
    last = perturb(head)
    V, x = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
    assert V.shape == (D, GRID, GRID) and x["d"].shape == (D * K, S, S, 3) and x["logc"].shape == (D * K, S, S)
    V.mean().backward()
    assert float(last.weight.grad.abs().sum()) > 0
    assert float(trunk.gate.grad.abs().sum()) > 0                                   # reaches the trunk
    for p in list(trunk.parameters()) + list(head.parameters()):
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    trunk.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
    reset(last)


def test_init_equal_weight_stack(model):
    """Delta = 0, c = 0 at init: V = the splat of the plane's frame MEAN (linearity, any S), which at S = 256 is
    the mean itself and at S != 256 is within resample-then-splat error of it on smooth content."""
    img, S, trunk, head = model
    trunk.eval(); head.eval()
    D, K = 3, 4
    images, z_idx, is_ref, z_plane, frames = inputs(D, K, img, seed=2, smooth=True)
    with torch.no_grad():
        V, x = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
        mean = frames.mean(1, keepdim=True)                                           # (D, 1, 256, 256)
        Vm = run_vote(trunk, head, images[::K], z_idx[::K], is_ref[::K], z_plane, mean)
    assert float(x["d"].abs().max()) == 0.0 and float(x["logc"].abs().max()) == 0.0
    fov = (frames > 1e-3).any(1)
    fov[:, 20:23] = False; fov[:, :, :2] = False; fov[:, :, -2:] = False; fov[:, -2:] = False   # borders
    e_lin = float((V - Vm).abs()[fov].max())
    e_mean = float((V - mean[:, 0]).abs()[fov].max())
    print(f"img {img} S {S}: |V - splat(mean)| {e_lin:.2e}  |V - mean| {e_mean:.2e}")
    assert e_lin < 1e-4
    assert e_mean < (1e-4 if S == GRID else 1e-2)


def check_ref(cand_row, slot, f_ref, n_frames):
    k = len(cand_row)
    assert cand_row[slot] == f_ref, (cand_row, slot, f_ref)
    assert len(set(cand_row.tolist())) == k and cand_row.min() >= 0 and cand_row.max() < n_frames


def test_rand_ref_window():
    rng = np.random.default_rng(0)
    slots, consecutive = set(), 0
    for i in range(2000):
        k = int(rng.integers(1, 13)); f = int(rng.integers(60))
        row, slot = TSP.rand_ref_window(f, 60, k, rng)
        check_ref(row, slot, f, 60)
        slots.add((k, slot)) if k == 12 else None
        consecutive += k > 2 and np.array_equal(np.sort(row), np.arange(row.min(), row.min() + k))
    assert len(slots) == 12                                                          # every slot occurs
    assert consecutive < 5                                                           # random, not a window
    with pytest.raises(AssertionError):                                              # fault case fires
        row, slot = TSP.rand_ref_window(7, 60, 6, np.random.default_rng(1))
        check_ref(row, (slot + 1) % 6, 7, 60)


def test_episode_rref_real_data():
    """Real val subject: Rref keeps R's target / GT (same rng stream up to the reference draw), its reference
    plane holds the target frame at tslot, and build_inputs marks exactly that frame."""
    from inference.load_run import read_run_config
    import os
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))
    resp = dict(cfg["data"]["augmentation"]["respiratory"])
    b = L.Subjects(L.make_ds(cfg, "val"), 1, seeded=True)[0]
    n_nonconsec = 0
    for s in range(6):
        k = 2 + 2 * s
        e_r = TSP.episode(b, resp, np.random.default_rng(s), dev, 60, k, "rand")
        e_x = TSP.episode(b, resp, np.random.default_rng(s), dev, 60, k, "rand", "rand")
        ref, f_ref = e_x["ref"], int(e_x["oracle1"][e_x["ref"]])
        assert torch.equal(e_r["gt"], e_x["gt"]) and int(e_r["oracle1"][ref]) == f_ref   # same target
        assert int(e_r["cand"][ref, e_r["tslot"]]) == f_ref                              # R: consecutive window
        assert np.array_equal(np.diff(e_r["cand"][ref]), np.ones(k - 1))
        check_ref(e_x["cand"][ref], e_x["tslot"], f_ref, 60)
        n_nonconsec += not np.array_equal(np.diff(np.sort(e_x["cand"][ref])), np.ones(k - 1))
        _, _, is_ref, _, _ = TSP.inputs(b, e_x, dev)
        assert int(is_ref.sum()) == 1 and int(is_ref.nonzero()) == ref * k + e_x["tslot"]
    assert n_nonconsec >= 4
    with pytest.raises(AssertionError):                                                  # seq + rand ref refused
        TSP.episode(b, resp, np.random.default_rng(0), dev, 60, 4, "seq", "rand")


def test_offload_exact(model, monkeypatch):
    """No-grad offload of the DPT-input tokens to host RAM (518 at N=60): Delta / c identical to the GPU path,
    V to the splat's atomic-add noise; offload really happens, and never under grad."""
    import latent.splat_v0 as SV
    img, S, trunk, head = model
    trunk.eval(); head.eval()
    D, K = 3, 4
    images, z_idx, is_ref, z_plane, frames = inputs(D, K, img, seed=3)
    last = perturb(head)
    g0 = trunk.gate.detach().clone()
    with torch.no_grad():
        trunk.gate.fill_(0.05)
        V0, x0 = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
        monkeypatch.setattr(SV, "OFFLOAD_GB", 0.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = trunk(images, z_idx, is_ref, z_idx, z_plane, K)
        assert all(o.device.type == "cpu" for o in outs)
        V1, x1 = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert all(o.is_cuda for o in trunk(images, z_idx, is_ref, z_idx, z_plane, K))  # grad on: no offload
    assert torch.equal(x0["d"], x1["d"]) and torch.equal(x0["logc"], x1["logc"])
    assert float((x0["d"]).abs().max()) > 0 and float(x0["logc"].std()) > 0           # non-trivial head output
    assert (V0 - V1).abs().max() < 1e-5
    with torch.no_grad():
        trunk.gate.copy_(g0)
    reset(last)


def test_k_cap():
    """R518 --max-frames: off = R's k_hi; on = min(12, 160 // D), never below k_lo; D*K <= 160 for every D."""
    assert all(TSP.k_cap(2, 12, 0, D) == 12 for D in range(1, 30))
    assert [TSP.k_cap(2, 12, 160, D) for D in (6, 13, 14, 16, 20, 21)] == [12, 12, 11, 10, 8, 7]
    assert all(D * TSP.k_cap(2, 12, 160, D) <= 160 for D in range(1, 81))
    with pytest.raises(AssertionError):
        TSP.k_cap(2, 12, 160, 81)
