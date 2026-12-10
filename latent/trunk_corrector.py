"""In-trunk feedback on the vote arm R (docs/141 §6). R's trunk (latent/splat_v0.SplatTrunk) is split at block
SPLIT = 12: blocks 0-11 frozen and run once per episode under no_grad (`lower`); blocks 12-23 and R's head are
TRAINABLE copies (`Upper`, `TrunkCorrector.head`). Every new part is zero-init, so an untrained corrector == R exactly.

Feedback E (`feedback`, one map per frame): E = (I - y) * fov, y = the confidence-weighted vote at this frame's landing
points. Modes: self (GT-free, the FULL vote, frame included; default, docs/142); iter (GT-free, the leave-one-out vote
of the OTHER frames, §6); zero (E = 0: same model / compute, no feedback);
oracle (y from the GT volume; diagnostic only; ORACLE_NOISE > 0 adds fresh smooth noise = the graded oracle, §6);
ft (loop kind, one pass, no feedback).

Kinds (TrunkCorrector(kind=...)):
  loop   pass 0 = R; pass k: E from pass k-1 -> Inject (patch conv, zero-init last layer) added to the block-11
         tokens -> the copy of blocks 12-23 -> head copy -> (Delta_k, c_k).  `step`
  inter  ONE pass: before each block in INTER, read out (Delta, c) with the head copy on the taps so far, vote,
         E -> its own Inject -> added to the tokens, continue; the head copy gives the final output.  `interleaved`
  conf   ONE pass, the same readouts, but no map: the readout's c, patch-pooled log-sigmoid, is a per-key bias
         lam[block, head] * logsig(c) on the frame -> plane-latent WRITE logits of the blocks up to the next
         readout (lam zero-init); zero mode: c = const, i.e. the bias is constant over keys = no feedback.
  xref   (T1, docs/142) loop kind, one pass, NO feedback (mode 'ft'): after the copy of blocks 12-23, every
         frame's patch tokens cross-attend the REFERENCE frame's patch tokens (the is_ref slot; all its patches:
         the heart ROI comes from GT segmentation, unavailable at inference) -> MLP on [x, a, x - a] -> zero-init
         per-patch logit offset, bilinear to S^2, added to the head copy's c. Delta is untouched by it.
         VOID as a test (docs/142 §9): the offset drifted to a frame-constant, tanh-saturated value at ~step 300.
  xref2  (T1-fix, docs/142 §9) xref with XRef2: fp32, local reference window, bounded cosine score CENTRED over the
         plane's K frames, zero-init per-head gain, no tanh -- a frame-constant (softmax-invariant) offset is impossible.
  dres   (goal 6, docs/142 §15) loop kind, Delta-only ENS residual: c stays R's c0; pass k:
         Delta_k = Delta_{k-1} + BETA * (Delta_copy(E_{k-1}) - Delta_R)  (zero at init: the copy == R).
  dcres  dres + the same residual on the confidence: c_k = c_{k-1} + BETA * (c_copy(E_{k-1}) - c_R).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from torch.utils.checkpoint import checkpoint

import latent.iter_corrector as IC
from latent.splat_v0 import vote
from latent.trunk_g import _mix_c, _pad, _unpad, _xattn, window_mask
from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS
from vggt.utils.splat import sample_volume

SPLIT = 12
INTER = (12, 16, 20)                              # inter / conf kinds: readout + feedback before these blocks
KINDS = ("loop", "inter", "conf", "xref", "xref2", "dres", "dcres")
BETA = 0.05                                       # dres / dcres kinds: ENS step size
ORACLE_NOISE = 0.0                                # oracle mode: std of the added noise (intensity units)
NOISE_GRID = 16                                   # noise is white on this grid, bilinear up to 256 (token-scale)


def smooth_noise(n, S, device):
    """(n, S, S) unit-std noise, white on a NOISE_GRID^2 grid, bilinear-upsampled (correlated at token scale)."""
    z = F.interpolate(torch.randn(n, 1, NOISE_GRID, NOISE_GRID, device=device), size=(S, S), mode="bilinear",
                      align_corners=False)[:, 0]
    return z / z.std()


@torch.no_grad()
def lower(trunk, images, z_idx, is_ref, z_frame, z_plane, K):
    """SplatTrunk.forward up to block SPLIT-1 (same code path) -> state dict."""
    D = z_plane.shape[0]
    n = D * K
    dev = images.device
    P, PP, gs = trunk.P, trunk.PP, trunk.gs
    tokens, pos = trunk.embed(images, z_idx, is_ref)
    ps = trunk.agg.patch_start_idx
    grid = pos[0, ps:]
    pos_f, pos_l = _pad(grid[None].expand(n, -1, -1), PP).long(), _pad(grid[None].expand(D, -1, -1), PP).long()
    zf, zl = z_frame.float().repeat_interleave(PP), z_plane.float().repeat_interleave(PP)
    masks = (window_mask(D, n, trunk.w, gs, dev), window_mask(D, D, trunk.w, gs, dev), window_mask(n, D, trunk.w, gs, dev))
    c = (2 * trunk.w + 1) ** 2
    scale = torch.tensor(math.log(c * K) / math.log(c * trunk.n_ref), device=dev, dtype=torch.float32)
    trunk._dt = torch.bfloat16 if torch.is_autocast_enabled("cuda") else torch.float32
    lat = (tokens[:, ps:].view(D, K, P, -1).float().mean(1) + trunk.lat0).to(trunk._dt)
    tokens = tokens.to(trunk._dt)
    ctx = (pos, pos_f, pos_l, zf, zl, masks, scale)
    outs = []
    for i in range(SPLIT):
        tokens, lat, o = trunk._block2(tokens, lat, i, ctx)
        if i in DPT_INTERMEDIATE_LAYERS:
            outs.append(o)
    return {"tokens": tokens, "lat": lat, "ctx": ctx, "outs": outs, "dt": trunk._dt, "ps": ps,
            "ref": is_ref.reshape(-1).nonzero()[:, 0]}


@torch.no_grad()
def r_rest(trunk, head, st, images):
    """Pass 0 = R: R's own blocks SPLIT..23 + head on the lower state -> (Delta, c)."""
    tokens, lat, outs = st["tokens"], st["lat"], list(st["outs"])
    trunk._dt = st["dt"]
    for i in range(SPLIT, len(trunk.mix)):
        tokens, lat, o = trunk._block2(tokens, lat, i, st["ctx"])
        if i in DPT_INTERMEDIATE_LAYERS:
            outs.append(o)
    d, c = head(outs, images)
    st["d0"], st["c0"] = d, c                       # dres / dcres kinds: R's output, the residuals' reference
    return d, c


def _xattn_kb(blk, x, y, pos_x, pos_y, zx, zy, b, kb, mask, scale):
    """latent.trunk_g._xattn + a per-key additive logit kb[h, key]: (s - b |dz| + kb) * scale."""
    a = blk.attn
    H, d = a.num_heads, a.head_dim
    C = H * d
    wq, wk, wv = a.qkv.weight.split(C)
    bq, bk, bv = a.qkv.bias.split(C)

    def split(t):
        return t.view(t.shape[0], H, d).transpose(0, 1)[None]
    v = split(F.linear(y, wv, bv))
    q = a.rope(a.q_norm(split(F.linear(x, wq, bq))).to(v.dtype), pos_x[None]).to(v.dtype)
    k = a.rope(a.k_norm(split(F.linear(y, wk, bk))).to(v.dtype), pos_y[None]).to(v.dtype)

    def score_mod(s, bi, hi, qi, ki):
        return (s - b[hi, ki] * (zx[qi] - zy[ki]).abs() + kb[hi, ki]) * scale
    o = flex_attention(q, k, v, score_mod=score_mod, block_mask=mask)
    return a.proj(o[0].transpose(0, 1).reshape(x.shape[0], C))


def _mix_kb(g, gate, tokens, lat, pos_f, pos_l, zf, zl, bw, bl, kb, m_w, m_s, m_r, scale, one,
            ps: int, P: int, PP: int, dt: torch.dtype):
    """latent.trunk_g._mix with the write's per-key bias kb (H, n*PP) (the CONF arm)."""
    n, D = tokens.shape[0], lat.shape[0]
    lat = lat.to(tokens.dtype)
    fp = _pad(g.norm1(tokens[:, ps:]).to(dt), PP)
    lp = _pad(g.norm1(lat).to(dt), PP)
    lat = lat + _unpad(g.ls1(_xattn_kb(g, lp, fp, pos_l, pos_f, zl, zf, bw, kb, m_w, scale)), D, P, PP)
    lat = lat + g.ls2(g.mlp(g.norm2(lat)))
    lp = _pad(g.norm1(lat).to(dt), PP)
    lat = lat + _unpad(g.ls1(_xattn(g, lp, lp, pos_l, pos_l, zl, zl, bl, m_s, one)), D, P, PP)
    lp = _pad(g.norm1(lat).to(dt), PP)
    rd = _unpad(g.ls1(_xattn(g, fp, lp, pos_f, pos_l, zf, zl, bl, m_r, one)).to(dt), n, P, PP)
    return torch.cat([tokens[:, :ps], tokens[:, ps:] + gate.to(tokens.dtype) * rd], 1), lat


_mix_kb_c = torch.compile(_mix_kb, dynamic=True)


class Upper(nn.Module):
    """Trainable copy of R's blocks SPLIT..23 (frame blocks, write/self/read mix blocks, their gates); conf=True
    adds lam (blocks, heads), zero-init, the scale of the write bias."""

    def __init__(self, trunk, conf=False):
        super().__init__()
        depth = len(trunk.mix)
        self.idx = list(range(SPLIT, depth))
        self.fb = nn.ModuleList(copy.deepcopy(trunk.agg.frame_blocks[i]) for i in self.idx)
        self.mix = nn.ModuleList(copy.deepcopy(trunk.mix[i]) for i in self.idx)
        for m, src in zip(self.fb, (trunk.agg.frame_blocks[i] for i in self.idx)):
            m._compiled_call_impl = None                # a deepcopied compile wrapper calls the ORIGINAL module
            if getattr(src, "_compiled_call_impl", None) is not None:
                m.compile(dynamic=True)                 # compile like R's (eager bf16 differs from compiled ~1e-3)
        self.gate = nn.Parameter(trunk.gate[SPLIT:].detach().clone())
        self.register_buffer("log_b", trunk.log_b[SPLIT:].clone())
        self.P, self.PP, self.gs, self.chunk = trunk.P, trunk.PP, trunk.gs, trunk.chunk
        if conf:
            self.lam = nn.Parameter(torch.zeros(len(self.idx), self.log_b.shape[1]))
        self.requires_grad_(True)

    def _frames(self, fb, x, pos, dt):
        if self.training and torch.is_grad_enabled():
            return fb(x, pos=pos).to(dt)
        return torch.cat([fb(x[i:i + self.chunk], pos=pos[i:i + self.chunk]).to(dt) for i in range(0, x.shape[0], self.chunk)])

    def _block(self, tokens, lat, j, ctx, dt, ps, kbv=None):
        pos, pos_f, pos_l, zf, zl, (m_w, m_s, m_r), scale = ctx
        tokens = self._frames(self.fb[j], tokens, pos, dt)
        f_out = tokens
        b = self.log_b[j].exp()
        bw = b[:, None].expand(-1, zf.shape[0]).contiguous()
        bl = b[:, None].expand(-1, zl.shape[0]).contiguous()
        if kbv is None:
            tokens, lat = _mix_c(self.mix[j], self.gate[j], tokens, lat, pos_f, pos_l, zf, zl, bw, bl, m_w, m_s, m_r,
                                 scale, torch.ones_like(scale), ps, self.P, self.PP, dt)
        else:
            kb = self.lam[j].float()[:, None] * kbv[None]
            tokens, lat = _mix_kb_c(self.mix[j], self.gate[j], tokens, lat, pos_f, pos_l, zf, zl, bw, bl, kb, m_w, m_s,
                                    m_r, scale, torch.ones_like(scale), ps, self.P, self.PP, dt)
        return tokens.to(dt), lat.to(dt), torch.cat([f_out[:, ps:], tokens[:, ps:]], -1)

    def run(self, tokens, lat, ctx, dt, ps, lo, hi, kbv=None):
        """Blocks lo..hi-1 (global indices) -> tokens, lat, their DPT taps, the last block's tap-format output.
        kbv (n*PP,): the conf write bias per frame token (None = R's write)."""
        outs, o = [], None
        for i in range(lo, hi):
            j = i - SPLIT
            if self.training and torch.is_grad_enabled():
                tokens, lat, o = checkpoint(self._block, tokens, lat, j, ctx, dt, ps, kbv, use_reentrant=False)
            else:
                tokens, lat, o = self._block(tokens, lat, j, ctx, dt, ps, kbv)
            if i in DPT_INTERMEDIATE_LAYERS:
                outs.append(o)
        return tokens, lat, outs, o

    def forward(self, tokens, lat, ctx, dt, ps):
        return self.run(tokens, lat, ctx, dt, ps, SPLIT, SPLIT + len(self.idx))[2]


class Inject(nn.Module):
    """(n, 1, 256, 256) map -> (n, P, C) token offsets: 14-px patch-embed conv on the map resized to the model input
    size, GELU, zero-init linear (so the offset is 0 at init while the first conv still gets gradient)."""

    def __init__(self, img, dim, width=256):
        super().__init__()
        self.img = img
        self.conv = nn.Conv2d(1, width, 14, 14)
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, fb):
        x = F.interpolate(fb.float(), size=(self.img, self.img), mode="bilinear", align_corners=False, antialias=True)
        x = F.gelu(self.conv(x)).flatten(2).transpose(1, 2)
        return self.out(x)


class XRef(nn.Module):
    """T1: frame patch tokens (n, P, C) cross-attend the reference frame's (P, C) -> per-patch confidence offset
    (n, gs, gs). LayerNorm'd q / kv, multi-head attention, MLP on [x, a, x - a], zero-init last linear (offset 0 at
    init); bounded C_MAX * tanh(./C_MAX) like the head's c. chunk: frames per attention call (memory)."""

    def __init__(self, dim, heads=16, hidden=512, chunk=64):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(3 * dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[2].weight); nn.init.zeros_(self.mlp[2].bias)
        self.chunk = chunk

    def _one(self, x, kv):
        q = self.nq(x)
        a = self.attn(q, kv.expand(x.shape[0], -1, -1), kv.expand(x.shape[0], -1, -1), need_weights=False)[0]
        return self.mlp(torch.cat([q, a, q - a], -1))[..., 0]

    def forward(self, x, ref):
        from latent.splat_v0 import C_MAX
        x = x.float()
        kv = self.nk(ref.float())[None]
        o = []
        for s in range(0, x.shape[0], self.chunk):
            if self.training and torch.is_grad_enabled():
                o.append(checkpoint(self._one, x[s:s + self.chunk], kv, use_reentrant=False))
            else:
                o.append(self._one(x[s:s + self.chunk], kv))
        o = torch.cat(o)
        g = int(round(math.sqrt(o.shape[1])))
        return C_MAX * torch.tanh(o.view(-1, g, g) / C_MAX)


class XRef2(nn.Module):
    """T1-fix (docs/142 §9): frame patch tokens (n, P, C) vs the reference frame's (P, C) -> per-patch confidence
    offset (n, gs, gs), K frames per plane (n = D * K, plane-major). fp32 (autocast off). LayerNorm, project to d; each
    frame patch attends (per head) to the reference patches in a WIN x WIN window at its own grid position (no GT ROI);
    score = cosine(projected frame patch, attended reference value) in [-1, 1], CENTRED over the plane's K frames (the
    frame-constant offset that killed XRef -- softmax-invariant, so gradient-free and free to drift -- is impossible),
    times a zero-init per-head gain. No tanh: |offset| <= 2 * sum |gain|. last_off_std: mean across-frame offset std."""

    def __init__(self, dim, d=256, heads=8, win=5, chunk=64):
        super().__init__()
        self.nx, self.nr = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.p = (nn.Linear(dim, d) for _ in range(4))
        self.gain = nn.Parameter(torch.zeros(heads))
        self.d, self.h, self.win, self.chunk = d, heads, win, chunk
        self.last_off_std = 0.0

    def _windows(self, t, g):
        """(P, d) -> (P, win^2, d): each patch's WIN x WIN neighbourhood (zero-padded) on the g x g grid."""
        u = F.unfold(t.T.reshape(1, self.d, g, g), self.win, padding=self.win // 2)
        return u.view(self.d, self.win ** 2, g * g).permute(2, 1, 0)

    def _score(self, x, kw, vw, valid):
        n, P, _ = x.shape
        dh = self.d // self.h
        x = self.nx(x)
        q = self.q(x).view(n, P, self.h, dh)
        att = torch.einsum("nphd,pwhd->nphw", q, kw.view(P, -1, self.h, dh)) / math.sqrt(dh)
        att = att.masked_fill(~valid[None, :, None, :], float("-inf")).softmax(-1)
        a = torch.einsum("nphw,pwhd->nphd", att, vw.view(P, -1, self.h, dh))
        return F.cosine_similarity(self.p(x).view(n, P, self.h, dh), a, dim=-1)          # (n, P, h)

    def forward(self, x, ref, K):
        with torch.autocast("cuda", enabled=False):
            x = x.float()
            n, P, _ = x.shape
            g = int(round(math.sqrt(P)))
            r = self.nr(ref.float())
            kw, vw = self._windows(self.k(r), g), self._windows(self.v(r), g)
            valid = self._windows(torch.ones(P, self.d, device=x.device), g)[..., 0] > 0
            s = []
            for i in range(0, n, self.chunk):
                if self.training and torch.is_grad_enabled():
                    s.append(checkpoint(self._score, x[i:i + self.chunk], kw, vw, valid, use_reentrant=False))
                else:
                    s.append(self._score(x[i:i + self.chunk], kw, vw, valid))
            s = torch.cat(s).view(n // K, K, P, self.h)
            off = ((s - s.mean(1, keepdim=True)) * self.gain).sum(-1)                       # (D, K, P)
            self.last_off_std = float(off.detach().std(1).mean())
            return off.reshape(n, g, g)


@torch.no_grad()
def feedback(frames, z_frame, d, logc, z_scale, D, mode="self", gt=None):
    """-> E (n, 1, 256, 256) fp32 = (I - y) * fov (module doc). gt (D, 256, 256) only for mode 'oracle'.
    y: 'self' = the FULL vote (frame included) at the landing points (docs/142 design choice); 'iter' = leave-one-out."""
    I = frames.float()
    if mode == "zero":
        return torch.zeros_like(I)[:, None]
    n, S = I.shape[0], I.shape[-1]
    c = logc.float()
    _, fov = IC.vote_weights(frames, c, D)
    pos = IC.landing(z_frame, d).reshape(1, -1, 3)
    if mode == "oracle":
        y = sample_volume(gt.float()[None], pos, z_scale).view(n, S, S)
        if ORACLE_NOISE > 0:
            y = y - ORACLE_NOISE * smooth_noise(n, S, I.device)
    elif mode == "self":
        V = vote(frames, z_frame, d, c, z_scale, D, chunk=IC.VOTE_CHUNK)[0]
        y = sample_volume(V.float()[None], pos, z_scale).view(n, S, S)
    else:
        y, _ = IC.loo_sim(frames, z_frame, d, c, z_scale, D)
    return ((I - y) * fov)[:, None]


@torch.no_grad()
def conf_bias(logc, mode, gs, PP):
    """conf kind: c (n, S, S) -> per frame token (n*PP,) log-sigmoid of the patch-mean c (pad tokens 0); zero: 0."""
    n, S = logc.shape[0], logc.shape[-1]
    if mode == "zero":
        return torch.zeros(n * PP, device=logc.device)
    x = F.logsigmoid(F.avg_pool2d(logc.float()[:, None], S // gs)).view(n, gs * gs)
    return F.pad(x, (0, PP - gs * gs)).reshape(-1)


class TrunkCorrector(nn.Module):
    def __init__(self, trunk, head, img, kind="loop"):
        super().__init__()
        assert kind in KINDS, kind
        self.kind = kind
        self.upper = Upper(trunk, conf=kind == "conf")
        self.head = copy.deepcopy(head)
        self.head.requires_grad_(True)
        if kind == "xref":                              # T1: frame -> reference cross-attention on the block-23 tap
            self.xref = XRef(2 * trunk.lat0.shape[-1])
        elif kind == "xref2":                           # T1-fix (docs/142 §9)
            self.xref = XRef2(2 * trunk.lat0.shape[-1])
        elif kind != "conf":                            # loop: one injection; inter: one per readout
            self.inject = nn.ModuleList(Inject(img, trunk.lat0.shape[-1]) for _ in (INTER if kind == "inter" else (0,)))

    def new_parameters(self):
        """The zero-init new parameters (lr 1e-3; everything else is the copy, lr 1e-5)."""
        if self.kind in ("xref", "xref2"):
            return list(self.xref.parameters())
        return [self.upper.lam] if self.kind == "conf" else list(self.inject.parameters())

    def new_w(self):
        """Mean |zero-init weight|: 0 at init, > 0 once the new path is used (logged)."""
        if self.kind == "xref":
            w = [self.xref.mlp[2].weight]
        elif self.kind == "xref2":
            w = [self.xref.gain]
        else:
            w = [self.upper.lam] if self.kind == "conf" else [m.out.weight for m in self.inject]
        return float(torch.cat([x.detach().flatten() for x in w]).abs().mean())

    def _readout(self, outs, cur, images):
        """(Delta, c) from the taps so far, the missing deeper taps filled with the current block's output."""
        taps = list(outs) + [cur] * (len(DPT_INTERMEDIATE_LAYERS) - len(outs))
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.head, taps, images, use_reentrant=False)
        return self.head(taps, images)

    def interleaved(self, st, images, frames, z_frame, z_scale, D, mode, gt=None, readout_loss=None):
        """inter / conf kinds: ONE pass of blocks SPLIT..23 with a readout + feedback before each block in INTER.
        -> [(d, c) per readout] + [final]. readout_loss(d, c) (training): each readout is computed from DETACHED taps
        and readout_loss backpropagates it at once (gradient to the head copy only; holding every readout's graph to
        one backward OOMs at D=12), and the returned readouts are detached; the trunk copy learns from the final."""
        tokens, lat, outs, cur = st["tokens"], st["lat"], list(st["outs"]), st["outs"][-1]
        ctx, dt, ps = st["ctx"], st["dt"], st["ps"]
        preds, lo, kbv = [], SPLIT, None
        for k, b in enumerate(INTER):
            if b > lo:
                tokens, lat, o, cur = self.upper.run(tokens, lat, ctx, dt, ps, lo, b, kbv)
                outs += o
                lo = b
            if readout_loss is None:
                d, c = self._readout(outs, cur, images)
            else:
                d, c = self._readout([t.detach() for t in outs], cur.detach(), images)
                readout_loss(d, c)
                d, c = d.detach(), c.detach()
            preds.append((d, c))
            if self.kind == "conf":
                kbv = conf_bias(c.detach(), mode, self.upper.gs, self.upper.PP)
            else:
                fb = feedback(frames, z_frame, d.detach(), c.detach(), z_scale, D, mode, gt)
                tokens = torch.cat([tokens[:, :ps], tokens[:, ps:] + self.inject[k](fb).to(tokens.dtype)], 1)
        tokens, lat, o, _ = self.upper.run(tokens, lat, ctx, dt, ps, lo, SPLIT + len(self.upper.idx), kbv)
        preds.append(self.head(outs + o, images))
        return preds

    def step(self, st, images, frames, z_frame, d, logc, z_scale, D, mode, gt=None):
        """loop / xref kinds: one pass from (d, logc) (detached) -> (Delta, c) of the trainable copy."""
        tokens = st["tokens"]
        if mode != "ft":
            fb = feedback(frames, z_frame, d.detach(), logc.detach(), z_scale, D, mode, gt)
            ps = st["ps"]
            tokens = torch.cat([tokens[:, :ps], tokens[:, ps:] + self.inject[0](fb).to(tokens.dtype)], 1)
        outs = list(st["outs"]) + self.upper(tokens, st["lat"], st["ctx"], st["dt"], st["ps"])
        if self.kind in ("dres", "dcres"):
            dn, cn = self.head(outs, images)
            delta = dn.float() - st["d0"].float()                                   # fp32: BETA * delta << bf16 ulp
            self.last_delta = float(delta.detach().abs().mean())
            if self.kind == "dres":
                return d.detach().float() + BETA * delta, logc.detach()
            dc = cn.float() - st["c0"].float()
            self.last_dc = float(dc.detach().abs().mean())
            return d.detach().float() + BETA * delta, logc.detach().float() + BETA * dc
        d, c = self.head(outs, images)
        if self.kind in ("xref", "xref2"):
            assert st["ref"].numel() == 1, "xref needs exactly one reference frame"
            t = outs[-1]
            off = self.xref(t, t[st["ref"][0]]) if self.kind == "xref" else self.xref(t, t[st["ref"][0]], t.shape[0] // D)
            c = c + F.interpolate(off[:, None], size=c.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        return d, c


def iterate(corr, trunk, head, images, z_idx, is_ref, z_frame, z_plane, K, frames, z_scale, n_iter, mode="iter", gt=None,
            amp=True):
    """Inference: -> ([V_0 .. V_n], d, c); V_0 = R. loop: n_iter passes (mode 'ft': one); inter / conf: V_0 then
    each readout then the final (n_iter ignored). amp=False: fp32 (tests)."""
    D = z_plane.shape[0]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        st = lower(trunk, images, z_idx, is_ref, z_frame, z_plane, K)
        d, c = r_rest(trunk, head, st, images)
    Vs = [vote(frames, z_frame, d, c, z_scale, D, chunk=IC.VOTE_CHUNK)[0]]
    if corr.kind in ("inter", "conf"):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            preds = corr.interleaved(st, images, frames, z_frame, z_scale, D, mode, gt)
        Vs += [vote(frames, z_frame, d, c, z_scale, D, chunk=IC.VOTE_CHUNK)[0] for d, c in preds]
        return Vs, preds[-1][0], preds[-1][1]
    for _ in range(1 if mode == "ft" else n_iter):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            d, c = corr.step(st, images, frames, z_frame, d, c, z_scale, D, mode, gt)
        Vs.append(vote(frames, z_frame, d, c, z_scale, D, chunk=IC.VOTE_CHUNK)[0])
    return Vs, d, c
