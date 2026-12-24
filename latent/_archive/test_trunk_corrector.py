"""Tests for latent/trunk_corrector.py (GPU, base-VGGT trunk with a perturbed head and open reads), every check for
each kind (loop / inter / conf) where it applies; each check also runs against a broken copy (test_check_fires).

    python -m pytest latent/test_trunk_corrector.py -q
"""
import functools

import pytest
import torch

import latent._archive.test_iter_corrector  # noqa: F401  (deterministic algorithms: the splat's scatter-add)
import latent.trunk_corrector as TC
from latent.splat_v0 import GRID

dev = torch.device("cuda:0")
Dm, Km = 5, 4


@functools.lru_cache(maxsize=1)
def model():
    from latent.test_splat_v0 import inputs, perturb
    from latent.train_splat import build as tsb
    torch.manual_seed(0)
    trunk, head, _ = tsb(dev)
    perturb(head)
    with torch.no_grad():
        trunk.gate.fill_(0.05)                         # open the reads: frames interact through the plane latents
    trunk.requires_grad_(False); head.requires_grad_(False)
    trunk.eval(); head.eval()
    images, z_idx, is_ref, z_plane, frames = inputs(Dm, Km)
    zf = z_plane.repeat_interleave(Km)
    zs = float(1 / (z_plane[1] - z_plane[0]))
    return trunk, head, images, z_idx, is_ref, z_plane, frames.reshape(Dm * Km, GRID, GRID), zf, zs


def corrector(trunk, head, kind="loop", seed=None):
    c = TC.TrunkCorrector(trunk, head, 224, kind=kind).to(dev)
    if seed is not None:                               # trained-like feedback parameters (non-zero zero-init layers)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            ps = {"conf": lambda: [c.upper.lam], "xref": lambda: [c.xref.mlp[2].weight],
                  "xref2": lambda: [c.xref.gain]}.get(kind, lambda: [m.out.weight for m in c.inject])()
            for p in ps:
                p.copy_(torch.randn(p.shape, generator=g) * {"conf": 2.0, "xref2": 1.0}.get(kind, 0.05))
    return c.eval()


def run(corr, mode="iter", frames=None, n_iter=2, out=0):
    """-> TC.iterate(...)[out]: 0 the volumes, 2 the final c."""
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    return TC.iterate(corr, trunk, head, images, z_idx, is_ref, zf, z_plane, Km, fr if frames is None else frames, zs,
                      n_iter, mode)[out]


def check_split_identity():
    """lower + r_rest == SplatTrunk.forward + head, bit for bit."""
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        d, c = head(trunk(images, z_idx, is_ref, zf, z_plane, Km), images)
        st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, Km)
        d1, c1 = TC.r_rest(trunk, head, st, images)
    assert torch.equal(d, d1) and torch.equal(c, c1)


def check_init_identity(kind):
    """At init the output equals R exactly (copies == R, new parts 0), in every mode: loop every iterate; inter /
    conf the final (the readouts are partial-depth estimates, not R)."""
    trunk, head = model()[:2]
    corr = corrector(trunk, head, kind)
    for mode in {"loop": ("self", "iter", "zero", "ft"), "inter": ("self", "iter", "zero"), "conf": ("iter", "zero"),
                 "xref": ("ft",), "xref2": ("ft",)}[kind]:
        Vs = run(corr, mode)
        if kind in ("inter", "conf"):
            assert len(Vs) == len(TC.INTER) + 2
        for V in Vs[1:] if kind in ("loop", "xref", "xref2") else Vs[-1:]:
            assert torch.equal(V, Vs[0]), mode


def check_zero_no_feedback(kind):
    """ZERO receives nothing: with trained-like feedback parameters its final c does not depend on the feedback's
    source (loop / inter: the frame pixels, which reach the trunk only through E; conf: lam, i.e. a bias that is
    constant over keys), while ITER's does."""
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    corr = corrector(trunk, head, kind, seed=1)
    if kind == "conf":
        corr0 = corrector(trunk, head, kind)                                          # lam = 0: no bias at all
        out = {(m, k): run(c_, m, out=2) for m in ("zero", "iter") for k, c_ in enumerate((corr, corr0))}
    else:
        g = torch.Generator().manual_seed(3)
        fr2 = (fr + 0.3 * torch.rand(fr.shape, generator=g).to(dev)) * (fr > 1e-3)  # other pixels, same FOV
        out = {(m, k): run(corr, m, frames=f, out=2) for m in ("zero", "iter", "self") for k, f in enumerate((fr, fr2))}
        assert (out[("self", 0)] - out[("self", 1)]).abs().max() > 1e-3
    assert torch.equal(out[("zero", 0)], out[("zero", 1)])
    assert (out[("iter", 0)] - out[("iter", 1)]).abs().max() > 1e-3


def check_permutation(kind, mode="iter"):
    """Permuting the frames within each plane permutes every (Delta, c) and leaves the volumes unchanged (fp32):
    loop every iterate's volume; inter / conf R's and the final volume (readout volumes have near-empty voxels,
    cov ~1e-6, that amplify fp noise) + every readout's (Delta, c)."""
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    corr = corrector(trunk, head, kind, seed=1)
    g = torch.Generator().manual_seed(5)
    perm = torch.cat([p * Km + torch.randperm(Km, generator=g) for p in range(Dm)]).to(dev)
    inv = torch.argsort(perm)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False   # fp32: the logic, not rounding
    try:
        Vs = TC.iterate(corr, trunk, head, images, z_idx, is_ref, zf, z_plane, Km, fr, zs, 2, mode, amp=False)[0]
        Vp = TC.iterate(corr, trunk, head, images[perm], z_idx[perm], is_ref[perm], zf[perm], z_plane, Km, fr[perm], zs,
                        2, mode, amp=False)[0]
        if kind in ("inter", "conf"):
            with torch.no_grad():
                st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, Km)
                p0 = corr.interleaved(st, images, fr, zf, zs, Dm, mode)
                st = TC.lower(trunk, images[perm], z_idx[perm], is_ref[perm], zf[perm], z_plane, Km)
                pp = corr.interleaved(st, images[perm], fr[perm], zf[perm], zs, Dm, mode)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    acts = float((Vs[-1] - Vs[0]).abs().max())
    assert acts > 1e-3                                                                # the feedback acts
    vs = (Vs, Vp) if kind in ("loop", "xref", "xref2") else (Vs[::len(Vs) - 1], Vp[::len(Vp) - 1])
    err = max(float((a - b).abs().max()) for a, b in zip(*vs))
    assert err < 0.05 * acts, (err, acts)
    if kind in ("inter", "conf"):
        err = max(float((a[i] - b[i][inv]).abs().max()) for a, b in zip(p0, pp) for i in (0, 1))
        assert err < 1e-3 * max(float(c.abs().max()) for _, c in p0), ("readouts", err)


def check_grads(kind):
    """The training path's loss gives gradient to the new feedback parameters, the upper copy and the head copy,
    never to R (whose params stay without grad) -- a compiled copy calling R's own forward would leave the copy
    without gradient."""
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    corr = corrector(trunk, head, kind, seed=1).train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, Km)
        if kind in ("loop", "xref", "xref2"):
            d0, c0 = TC.r_rest(trunk, head, st, images)
            preds = [corr.step(st, images, fr, zf, d0, c0, zs, Dm, "iter" if kind == "loop" else "ft")]
        else:                                         # readout losses backpropagated inside, as in training
            preds = corr.interleaved(st, images, fr, zf, zs, Dm, "iter",
                                     readout_loss=lambda d, c: (d.float().abs().mean() + c.float().abs().mean()).backward())
            assert all(not d.requires_grad for d, _ in preds[:-1])
            preds = preds[-1:]
    if kind == "xref2":       # a frame-constant dL/dc (|c|) is blind to a K-centred offset by design: use the vote
        from latent.splat_v0 import vote
        sum(d.float().abs().mean() + vote(fr, zf, d.float(), c.float(), zs, Dm)[0].abs().mean() for d, c in preds).backward()
    else:
        sum(d.float().abs().mean() + c.float().abs().mean() for d, c in preds).backward()
    mods = [("upper.fb", corr.upper.fb[-1]), ("upper.mix", corr.upper.mix[0]), ("head", corr.head)]
    if kind == "conf":
        assert corr.upper.lam.grad is not None and float(corr.upper.lam.grad.abs().sum()) > 0, "lam"
    elif kind == "xref":
        mods += [("xref.attn", corr.xref.attn), ("xref.nk", corr.xref.nk), ("xref.mlp", corr.xref.mlp)]
    elif kind == "xref2":
        mods += [(f"xref.{m}", getattr(corr.xref, m)) for m in ("nx", "nr", "q", "k", "v", "p")]
        assert corr.xref.gain.grad is not None and float(corr.xref.gain.grad.abs().sum()) > 0, "gain"
    else:
        mods += [(f"inject{k}", m.conv) for k, m in enumerate(corr.inject)]
    for name, mod in mods:
        gs = [p.grad for p in mod.parameters() if p.grad is not None]
        assert gs and sum(float(x.abs().sum()) for x in gs) > 0, name
    assert all(p.grad is None for p in list(trunk.parameters()) + list(head.parameters()))


def check_readouts(kind):
    """inter / conf at init: the readout before block b == R's head on the taps through block b-1 (the missing
    deeper taps filled with block b-1's output), recomputed by a plain run of the upper copy -- each readout sees
    the current depth, not a stale one."""
    from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    corr = corrector(trunk, head, kind)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, Km)
        preds = corr.interleaved(st, images, fr, zf, zs, Dm, "iter")
        tokens, lat, outs, cur = st["tokens"], st["lat"], list(st["outs"]), st["outs"][-1]
        lo = TC.SPLIT
        for k, b in enumerate(TC.INTER):                # the upper copy == R's blocks at init (check_init_identity)
            if b > lo:
                tokens, lat, o, cur = corr.upper.run(tokens, lat, st["ctx"], st["dt"], st["ps"], lo, b)
                outs += o
            lo = b
            d, c = head(outs + [cur] * (len(DPT_INTERMEDIATE_LAYERS) - len(outs)), images)
            assert torch.equal(d, preds[k][0]) and torch.equal(c, preds[k][1]), b
    assert not torch.equal(preds[0][0], preds[-1][0])


def check_self_full_vote():
    """mode 'self': E = (I - the FULL vote, frame included, at the frame's landing points) * fov, independently
    recomputed; it differs from the leave-one-out E ('iter')."""
    from latent.splat_v0 import vote
    from vggt.utils.splat import sample_volume
    import latent.iter_corrector as IC
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        d, c = head(trunk(images, z_idx, is_ref, zf, z_plane, Km), images)
    E = TC.feedback(fr, zf, d.float(), c, zs, Dm, "self")[:, 0]
    V = vote(fr, zf, d.float(), c.float(), zs, Dm)[0]
    y = sample_volume(V[None], IC.landing(zf, d.float()).reshape(1, -1, 3), zs).view_as(fr)
    fov = IC.vote_weights(fr, c.float(), Dm)[1]
    assert (E - (fr.float() - y) * fov).abs().max() < 1e-4
    assert (E - TC.feedback(fr, zf, d.float(), c, zs, Dm, "iter")[:, 0]).abs().max() > 1e-3


def _k(check, kind, mode=None):
    f = functools.partial(check, kind) if mode is None else functools.partial(check, kind, mode)
    f.__name__ = f"{check.__name__}[{kind}{'' if mode is None else ',' + mode}]"
    return f


def check_xref_reads_ref():
    """T1: the confidence offset depends on the REFERENCE frame's tokens (replacing its image changes the non-ref
    frames' offsets through the cross-attention alone), and is 0 for every frame at init."""
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    corr = corrector(trunk, head, "xref", seed=1)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, Km)
        t = corr.upper(st["tokens"], st["lat"], st["ctx"], st["dt"], st["ps"])[-1]
        r = int(st["ref"][0])
        assert r == int(is_ref.nonzero()[0, 0])
        o1 = corr.xref(t, t[r])
        o2 = corr.xref(t, t[(r + 1) % t.shape[0]])
        assert float(corrector(trunk, head, "xref").xref(t, t[r]).abs().max()) == 0.0
    keep = torch.arange(t.shape[0], device=dev) != r
    assert (o1[keep] - o2[keep]).abs().max() > 1e-4


def check_xref2_live():
    """T1-fix: the offset reads the reference, is exactly zero-mean over each plane's K frames (no frame-constant,
    softmax-invariant component), is 0 at init with a non-zero gain gradient, and stays live under large inputs: tokens
    scaled 100x (the scale blow-up that saturated XRef) still give a bounded offset that varies across frames and a
    non-zero gradient."""
    trunk, head, images, z_idx, is_ref, z_plane, fr, zf, zs = model()
    corr = corrector(trunk, head, "xref2", seed=1)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, Km)
        t = corr.upper(st["tokens"], st["lat"], st["ctx"], st["dt"], st["ps"])[-1]
    r = int(st["ref"][0])
    with torch.no_grad():
        o1 = corr.xref(t, t[r], Km)
        o2 = corr.xref(t, t[(r + 1) % t.shape[0]], Km)
        assert float(corrector(trunk, head, "xref2").xref(t, t[r], Km).abs().max()) == 0.0
    keep = torch.arange(t.shape[0], device=dev) != r
    assert (o1[keep] - o2[keep]).abs().max() > 1e-4, "reads the reference"
    assert float(o1.view(Dm, Km, -1).mean(1).abs().max()) < 1e-5, "centred over K"
    assert float(o1.view(Dm, Km, -1).std(1).mean()) > 1e-3, "varies across frames"
    x = (100 * t.float()).requires_grad_(True)
    corr.train()
    o = corr.xref(x, x[r], Km)
    g = torch.Generator().manual_seed(7)
    (o * torch.randn(o.shape, generator=g).to(dev)).sum().backward()
    assert float(o.abs().max()) <= 2 * float(corr.xref.gain.abs().sum()) + 1e-4, "bounded"
    assert float(o.view(Dm, Km, -1).std(1).mean()) > 1e-3, "live at 100x scale"
    assert float(corr.xref.q.weight.grad.abs().sum()) > 0 and float(corr.xref.gain.grad.abs().sum()) > 0, "grad at 100x"


ALL = ("loop", "inter", "conf")
CHECKS = [check_split_identity, check_self_full_vote, check_xref_reads_ref, check_xref2_live] + [
    _k(check_init_identity, "xref2"), _k(check_permutation, "xref2", "ft"), _k(check_grads, "xref2")] + [
    _k(c, k) for c in (check_init_identity, check_zero_no_feedback, check_permutation, check_grads) for k in ALL] + [
    _k(check_permutation, k, "self") for k in ALL[:2]] + [_k(check_readouts, k) for k in ALL[1:]] + [
    _k(check_init_identity, "xref"), _k(check_permutation, "xref", "ft"), _k(check_grads, "xref")]
C = {c.__name__: c for c in CHECKS}


@pytest.mark.parametrize("check", CHECKS, ids=[c.__name__ for c in CHECKS])
def test_check(check):
    check()


_up_init, _up_block, _inj_init, _feedback, _conf_bias, _r_rest = (TC.Upper.__init__, TC.Upper._block, TC.Inject.__init__,
                                                                   TC.feedback, TC.conf_bias, TC.r_rest)
_readout_ok = TC.TrunkCorrector._readout
_lower, _xref_init, _xref_fwd = TC.lower, TC.XRef.__init__, TC.XRef.forward
_x2_init, _x2_fwd = TC.XRef2.__init__, TC.XRef2.forward


def _x2_nonzero(self, *a, **k):
    _x2_init(self, *a, **k)
    torch.nn.init.normal_(self.gain, std=1.0)                                         # BROKEN: no zero init


def _x2_uncentred(self, x, ref, K):
    return _x2_fwd(self, x, ref, K) + 15.0                                            # BROKEN: XRef's frame-constant mode


def _x2_detached(self, x, ref, K):
    return _x2_fwd(self, x, ref, K).detach()                                          # BROKEN: no gradient


def _lower_ref0(*a, **k):
    return dict(_lower(*a, **k), ref=torch.zeros(1, dtype=torch.long, device=dev))   # BROKEN: slot 0, not is_ref


def _xref_nonzero(self, *a, **k):
    _xref_init(self, *a, **k)
    torch.nn.init.normal_(self.mlp[2].weight, std=1e-2)                               # BROKEN: no zero init


def _xref_detached(self, x, ref):
    return _xref_fwd(self, x, ref).detach()                                           # BROKEN: no gradient


def _up_compiled(self, trunk, conf=False):
    _up_init(self, trunk, conf)
    for j, i in enumerate(self.idx):                                                  # BROKEN: R's compiled forward
        self.fb[j]._compiled_call_impl = trunk.agg.frame_blocks[i]._compiled_call_impl


def _lam_nonzero(self, trunk, conf=False):
    _up_init(self, trunk, conf)
    if conf:
        torch.nn.init.normal_(self.lam, std=1.0)                                      # BROKEN: no zero init


def _block_no_bias(self, tokens, lat, j, ctx, dt, ps, kbv=None):
    return _up_block(self, tokens, lat, j, ctx, dt, ps, None)                         # BROKEN: write bias dropped


def _inj_nonzero(self, *a, **k):
    _inj_init(self, *a, **k)
    torch.nn.init.normal_(self.out.weight, std=1e-2)                                 # BROKEN: no zero init


def _fb_zero_ignored(frames, z_frame, d, logc, z_scale, D, mode="iter", gt=None):
    return _feedback(frames, z_frame, d, logc, z_scale, D, "iter" if mode == "zero" else mode, gt)


def _fb_self_is_loo(frames, z_frame, d, logc, z_scale, D, mode="self", gt=None):
    return _feedback(frames, z_frame, d, logc, z_scale, D, "iter" if mode == "self" else mode, gt)  # BROKEN: LOO


def _cb_zero_ignored(logc, mode, gs, PP):
    return _conf_bias(logc, "iter", gs, PP)                                           # BROKEN: zero ignored


def _fb_slot_dependent(frames, z_frame, d, logc, z_scale, D, mode="iter", gt=None):
    x = _feedback(frames, z_frame, d, logc, z_scale, D, mode, gt)
    K = x.shape[0] // D
    return x * (1 + torch.arange(K, device=x.device).repeat(D))[:, None, None, None]  # BROKEN: depends on slot order


def _cb_slot_dependent(logc, mode, gs, PP):
    x = _conf_bias(logc, mode, gs, PP).view(logc.shape[0], PP)
    return (x * (1 + torch.arange(x.shape[0], device=x.device) % Km)[:, None]).reshape(-1)  # BROKEN: slot order


def _r_rest_skip(trunk, head, st, images):
    st = dict(st, outs=st["outs"][:1] + st["outs"][:1])                               # BROKEN: wrong block-11 tap
    return _r_rest(trunk, head, st, images)


def _readout_stale(self, outs, cur, images):
    return _readout_ok(self, outs[:2], outs[1], images)                               # BROKEN: always the block-11 taps


FAULTS = [(TC, "r_rest", _r_rest_skip, "check_split_identity")]
FAULTS += [(TC.Inject, "__init__", _inj_nonzero, f"check_init_identity[{k}]") for k in ("loop", "inter")]
FAULTS += [(TC.Upper, "__init__", _lam_nonzero, "check_init_identity[conf]")]
FAULTS += [(TC, "feedback", _fb_zero_ignored, f"check_zero_no_feedback[{k}]") for k in ("loop", "inter")]
FAULTS += [(TC, "conf_bias", _cb_zero_ignored, "check_zero_no_feedback[conf]")]
FAULTS += [(TC, "feedback", _fb_slot_dependent, f"check_permutation[{k}]") for k in ("loop", "inter")]
FAULTS += [(TC, "feedback", _fb_slot_dependent, f"check_permutation[{k},self]") for k in ("loop", "inter")]
FAULTS += [(TC, "feedback", _fb_self_is_loo, "check_self_full_vote")]
FAULTS += [(TC, "conf_bias", _cb_slot_dependent, "check_permutation[conf]")]
FAULTS += [(TC.Upper, "__init__", _up_compiled, f"check_grads[{k}]") for k in ALL]
FAULTS += [(TC.Upper, "_block", _block_no_bias, "check_grads[conf]")]
FAULTS += [(TC.TrunkCorrector, "_readout", _readout_stale, f"check_readouts[{k}]") for k in ("inter", "conf")]
FAULTS += [(TC, "lower", _lower_ref0, "check_xref_reads_ref"),
           (TC.XRef, "__init__", _xref_nonzero, "check_init_identity[xref]"),
           (TC.XRef, "forward", _xref_detached, "check_grads[xref]")]
FAULTS += [(TC.XRef2, "__init__", _x2_nonzero, "check_init_identity[xref2]"),
           (TC.XRef2, "forward", _x2_uncentred, "check_xref2_live"),
           (TC.XRef2, "forward", _x2_detached, "check_grads[xref2]")]


@pytest.mark.parametrize("obj,name,broken,check", FAULTS, ids=[f"{f[2].__name__}-{f[3]}" for f in FAULTS])
def test_check_fires(monkeypatch, obj, name, broken, check):
    monkeypatch.setattr(obj, name, broken)
    with pytest.raises(AssertionError):
        C[check]()
