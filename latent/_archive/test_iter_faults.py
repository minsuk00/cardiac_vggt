"""Fault injection for latent/test_iter_corrector.py: each check_* must FAIL on a deliberately broken copy.

    python -m pytest latent/test_iter_faults.py -q
"""
import pytest
import torch

import latent.iter_corrector as IC
import latent._archive.test_iter_corrector as T


def _loo_no_subtract(frames, z_frame, d, logc, z_scale, D, chunk=32):
    """BROKEN: the frame's own share is not removed (plain current volume at the landing points)."""
    n, S = frames.shape[0], frames.shape[-1]
    w, _ = IC.vote_weights(frames, logc, D)
    pos = IC.landing(z_frame, d)
    a, c = IC._splat_sums(pos.reshape(1, -1, 3), frames.float(), w, D, z_scale)
    p = pos.reshape(1, -1, 3)
    wa = IC.sample_volume(c, p, z_scale)
    y = IC.sample_volume(a, p, z_scale) / wa.clamp(min=1e-6)
    return y.view(n, S, S), wa.view(n, S, S)


def _no_zero_init(self, *a, **k):
    _orig_init(self, *a, **k)
    torch.nn.init.normal_(self.out.weight, std=0.05)


_orig_init = IC.Corrector.__init__


def _step_no_detach(corr, frames, z_frame, d, logc, z_scale, D, mode="iter", gt=None):
    x = IC.features(frames, z_frame, d.detach(), logc.detach(), z_scale, D, mode, gt)
    dd, dc = corr(x)
    d_new, c_new = d + dd, logc + dc                                     # BROKEN: graph flows into the previous state
    V, _, _ = IC.vote(frames, z_frame, d_new, c_new, z_scale, D)
    return V, d_new, c_new


_orig_features = IC.features


def _features_asym(frames, z_frame, d, logc, z_scale, D, mode="iter", gt=None):
    """BROKEN: the 'min' pool takes the plane's FIRST frame (order-dependent)."""
    x = _orig_features(frames, z_frame, d, logc, z_scale, D, mode, gt)
    K = frames.shape[0] // D
    e = x[:, 2].abs().view(D, K, *x.shape[2:])
    x[:, 10] = e[:, :1].expand_as(e).reshape(x[:, 10].shape)
    return x


def _features_oracle_ignored(frames, z_frame, d, logc, z_scale, D, mode="iter", gt=None):
    """BROKEN: mode 'oracle' silently falls back to the model's own LOO feedback."""
    return _orig_features(frames, z_frame, d, logc, z_scale, D, "iter" if mode == "oracle" else mode, gt)


FAULTS = [
    ("features_oracle", _features_oracle_ignored, T.check_oracle_feedback_is_gt),
    ("Corrector.__init__", _no_zero_init, T.test_init_equals_run_vote),
    ("loo_sim", _loo_no_subtract, T.check_loo_brute_force),
    ("FEEDBACK", (1, 2, 8, 9), T.check_zero_has_no_feedback),           # forgets the min pool
    ("cap", 10.0, T.check_cap),
    ("Corrector.__init__", _no_zero_init, T.check_init_identity),
    ("step", _step_no_detach, T.check_grads_only_corrector),
    ("features", _features_asym, T.check_permutation),
]


@pytest.mark.parametrize("name,broken,check", FAULTS, ids=[f"{f[0]}-{f[2].__name__}" for f in FAULTS])
def test_check_fires(monkeypatch, name, broken, check):
    if name == "features_oracle":
        monkeypatch.setattr(IC, "features", broken)
    elif name == "Corrector.__init__":
        monkeypatch.setattr(IC.Corrector, "__init__", broken)
    elif name == "cap":
        def init(self, *a, **k):                                         # the cap buffer 10x too loose; the
            _orig_init(self, *a, **k)                                    # check still asserts IC.CAP_MM = 3 mm
            self.cap.mul_(broken)
        monkeypatch.setattr(IC.Corrector, "__init__", init)
    else:
        monkeypatch.setattr(IC, name, broken)
    with pytest.raises(AssertionError):
        check()
