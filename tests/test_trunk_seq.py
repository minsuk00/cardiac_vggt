"""latent/train_trunk_seq: the 224 trunk with ONE anchored frame (not the whole reference plane) is
frame-permutation invariant when the anchor flag moves with its frame, and the flag matters
(moving the anchor to another frame of the same plane changes the output)."""
import pytest
import torch

import latent.trunk_g as TG
from vggt.models.aggregator import Aggregator
from tests.test_trunk_g import _inputs, _run

dev = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention needs CUDA")


@pytest.mark.parametrize("K", [2, 5])
def test_single_anchor_permutation_invariant(K):
    torch.manual_seed(0)
    tr = TG.LatentTrunkG(Aggregator(img_size=224, depth=2).to(dev), gs=16, window=3).to(dev).eval()
    D, ref, ts = 3, 1, K - 1
    images, z_idx, _, z_frame, z_plane = _inputs(D, K, 224, seed=K)
    is_ref = torch.zeros(D * K, dtype=torch.bool, device=dev)
    is_ref[ref * K + ts] = True
    with torch.no_grad():
        tr.gate.fill_(0.5)
        tr.agg.camera_token.normal_(); tr.agg.register_token.normal_()      # init is std 1e-6: anchor ~ ordinary
        a = _run(tr, (images, z_idx, is_ref, z_frame, z_plane), K)
        perm = torch.randperm(K)
        idx = (torch.arange(D)[:, None] * K + perm[None]).flatten().to(dev)
        b = _run(tr, (images[idx], z_idx[idx], is_ref[idx], z_frame[idx], z_plane), K)
        r = (a[idx] - b).abs().max()
        assert torch.allclose(a[idx], b, atol=1e-4, rtol=0), r
        moved = torch.zeros_like(is_ref)
        moved[ref * K] = True                                                   # anchor on another frame
        c = _run(tr, (images, z_idx, moved, z_frame, z_plane), K)
        assert (a - c).abs().max() > max(10 * r, 2e-4), (r, (a - c).abs().max())
