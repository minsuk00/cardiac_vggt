""""Every frame votes" (docs/137 / goal V0): latent-fusion trunk (latent/trunk_g.py, 224) reads all N*D frames;
CardioStitch's DPT point head, SHARED, runs on every frame's post-read tokens (blocks 4/11/17/23) and gives
per pixel a dense displacement Delta (3 ch) and a confidence logit c (the 4th channel); every frame's RAW
intensities are forward-splatted to scanner_coords + Delta with weight e^c, coverage-normalised
(vggt/utils/splat.py). No decoder, no generated fill: a voxel no frame reaches is a hole (low coverage).

The last 1x1 conv of the head is ZERO-initialised (all 4 channels): at init Delta = 0 and c = 0, so the
output is the equal-weight stack of every frame at its own plane. Delta is uncapped.

Knobs (one per arm): conf='learn' | 'fixed' (C1: weight 1, c ignored); rigid=True (V2: Delta = per-frame
rigid shift from the frame's pooled block-23 tokens, zero-init, + the dense head Delta); render='fetch' (V4:
backward fetch, see fetch()); splat_res=R (docs/139: the point density of the splat, as training/config
splat_res -- Delta, c AND the native 256^2 slice are resampled to R^2 points, bilinear align_corners=True,
before scattering; the output grid stays native (D, 256, 256); R = 256 is the original path).
"""
import gc

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import vggt.heads.dpt_head as _dpt_mod
from latent.trunk_g import LatentTrunkG, _mix_c, window_mask, _pad
from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS
from vggt.utils.splat import splat_to_volume

GRID = 256          # native in-plane grid of the splat / GT
C_MAX = 15.0        # soft bound on the confidence logit c
W_GRAD = 1e-3       # vote(): voxels with less summed weight than this pass no gradient (0 = off, every arm before Pvol_cin_v5)
OFFLOAD_GB = 16.0   # no-grad: DPT-input tokens above this go to host RAM (exact copy; 518 at N=60, docs/139 §2)
_activate_head = _dpt_mod.activate_head


def _activate_raw(out, activation="linear", conf_activation="expp1"):
    """dpt_head.activate_head plus conf_activation='raw': the 4th channel itself (the log-weight c). Reading c
    as log(e^c) through 'expp0' overflowed once c > 88 (one-episode overfit: c spread 9 -> 15, NaN at step 250)."""
    if conf_activation == "raw":
        fmap = out.permute(0, 2, 3, 1)
        return fmap[..., :-1], fmap[..., -1]
    return _activate_head(out, activation=activation, conf_activation=conf_activation)


_dpt_mod.activate_head = _activate_raw


class SplatTrunk(LatentTrunkG):
    """LatentTrunkG whose forward returns, per DPT depth, cat(frame-attn out, post-read) patch tokens
    (D*K, P, 2048) -- the same 2048-d concat CardioStitch's aggregator hands its DPT head.
    Arm P (docs/145): add_phase() adds a zero-initialised linear map fourier(phi) -> camera-token width; set
    self.phi (0-d tensor, the target-phase query) before forward and it is ADDED to every frame's camera token
    (where z_embedder's output is added)."""

    phi = None          # (no class-level phase_cond: it would shadow the registered submodule)

    def add_phase(self, nf):
        c = self.agg.camera_token.shape[-1]
        with torch.random.fork_rng(devices=[]):         # default init draws RNG: keep the stream (= R's) untouched
            self.phase_cond = nn.Linear(2 * nf, c)
        nn.init.zeros_(self.phase_cond.weight)
        nn.init.zeros_(self.phase_cond.bias)

    def embed(self, images, z_idx, is_ref):
        tokens, pos = super().embed(images, z_idx, is_ref)
        if getattr(self, "phase_cond", None) is None:
            return tokens, pos
        from latent.phase_label import fourier
        assert self.phi is not None, "arm P: set trunk.phi before forward"
        e = self.phase_cond(fourier(self.phi.reshape(1), self.phase_cond.in_features // 2))  # (1, C)
        return torch.cat([tokens[:, :1] + e[:, None].to(tokens.dtype), tokens[:, 1:]], 1), pos

    def forward(self, images, z_idx, is_ref, z_frame, z_plane, K):
        import math
        D = z_plane.shape[0]
        n = D * K
        dev = images.device
        P, PP, gs = self.P, self.PP, self.gs
        tokens, pos = self.embed(images, z_idx, is_ref)
        ps = self.agg.patch_start_idx
        grid = pos[0, ps:]
        pos_f, pos_l = _pad(grid[None].expand(n, -1, -1), PP).long(), _pad(grid[None].expand(D, -1, -1), PP).long()
        zf, zl = z_frame.float().repeat_interleave(PP), z_plane.float().repeat_interleave(PP)
        masks = (window_mask(D, n, self.w, gs, dev), window_mask(D, D, self.w, gs, dev), window_mask(n, D, self.w, gs, dev))
        c = (2 * self.w + 1) ** 2
        scale = torch.tensor(math.log(c * K) / math.log(c * self.n_ref), device=dev, dtype=torch.float32)
        self._dt = torch.bfloat16 if torch.is_autocast_enabled("cuda") else torch.float32
        lat = (tokens[:, ps:].view(D, K, P, -1).float().mean(1) + self.lat0).to(self._dt)
        tokens = tokens.to(self._dt)
        ctx = (pos, pos_f, pos_l, zf, zl, masks, scale)
        nbytes = len(DPT_INTERMEDIATE_LAYERS) * n * P * 2048 * torch.finfo(self._dt).bits // 8
        offload = not torch.is_grad_enabled() and nbytes > OFFLOAD_GB * 2 ** 30
        outs = []
        for i in range(len(self.mix)):
            if self.training and torch.is_grad_enabled():
                tokens, lat, o = checkpoint(self._block2, tokens, lat, i, ctx, use_reentrant=False)
            else:
                tokens, lat, o = self._block2(tokens, lat, i, ctx)
            if i in DPT_INTERMEDIATE_LAYERS:
                outs.append(o.cpu() if offload else o)
        return outs

    def _block2(self, tokens, lat, i, ctx):
        pos, pos_f, pos_l, zf, zl, (m_w, m_s, m_r), scale = ctx
        fb, g, dt, ps = self.agg.frame_blocks[i], self.mix[i], self._dt, self.agg.patch_start_idx
        tokens = self._frames(lambda t, p: fb(t, pos=p).to(dt), tokens, pos)
        f_out = tokens
        b = self.log_b[i].exp()
        bw = b[:, None].expand(-1, zf.shape[0]).contiguous()
        bl = b[:, None].expand(-1, zl.shape[0]).contiguous()
        tokens, lat = _mix_c(g, self.gate[i], tokens, lat, pos_f, pos_l, zf, zl, bw, bl, m_w, m_s, m_r,
                             scale, torch.ones_like(scale), ps, self.P, self.PP, dt)
        o = torch.cat([f_out[:, ps:], tokens[:, ps:]], -1) if i in DPT_INTERMEDIATE_LAYERS else tokens.new_zeros(0)
        return tokens.to(dt), lat.to(dt), o


class VoteHead(nn.Module):
    """CardioStitch's DPT point head (shared over frames) -> Delta (n, S, S, 3) normalised units and
    confidence logit c (n, S, S), S = splat_res (256 = native); conf='fixed' -> c = 0; rigid -> + per-frame shift."""

    def __init__(self, dpt, conf="learn", rigid=False, dim=2048, render="splat", delta=True, splat_res=GRID):
        super().__init__()
        self.dpt, self.conf, self.rigid, self.render, self.delta = dpt, conf, rigid, render, delta
        self.res = int(splat_res)
        assert render != "fetch" or self.res == GRID, "V4 fetch samples the native grid"
        if render == "fetch":                   # V4: neighbour-plane frames start nearly excluded (e^-5)
            self.adj_bias = nn.Parameter(torch.tensor(-5.0))
        last = dpt.scratch.output_conv2[2]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        dpt.conf_activation = "raw"             # the 4th channel = c, the log-weight (no exp / log round trip)
        if rigid:
            self.shift = nn.Linear(dim, 3)
            nn.init.zeros_(self.shift.weight); nn.init.zeros_(self.shift.bias)

    def forward(self, outs, images, chunk=8):
        n = images.shape[0]
        toks = [None] * (max(DPT_INTERMEDIATE_LAYERS) + 1)
        for j, li in enumerate(DPT_INTERMEDIATE_LAYERS):
            toks[li] = outs[j][None]
        # per chunk: (1, m, R, R, 3), (1, m, R, R); checkpointed in training (DPT activations ~60 MB/frame)
        def run(s, e):                          # .to: no-op on GPU, H2D of the chunk when the trunk offloaded
            sub = [None if t is None else t[:, s:e].to(images.device) for t in toks]
            return self.dpt(sub, images[None, s:e], 0, frames_chunk_size=None)
        dl, cl = [], []
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            if self.training and torch.is_grad_enabled():
                d, c = checkpoint(run, s, e, use_reentrant=False)
            else:
                d, c = run(s, e)
            dl.append(d[0]); cl.append(c[0])
        d = torch.cat(dl).float()                                                    # (n, R, R, 3)
        logc = torch.cat(cl).float()                                                 # (n, R, R) = c
        S = self.res
        d = F.interpolate(d.permute(0, 3, 1, 2), size=(S, S), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        logc = F.interpolate(logc[:, None], size=(S, S), mode="bilinear", align_corners=True)[:, 0]
        # soft bound |c| < C_MAX: weight ratios up to e^30 (ample for selection), never below fp32 range, bf16
        # steps <= 0.06 in the range; V1's e^c term stays finite (prove-it 2026-10-16: unbounded c drifted to 94)
        logc = C_MAX * torch.tanh(logc / C_MAX)
        if self.rigid:
            o = outs[-1]                                                             # (n, 2048) block-23 tokens
            pooled = o.float().mean(1) if o.is_cuda else torch.cat([t.to(images.device).float().mean(1) for t in o.split(chunk)])
            d = d + self.shift(pooled)[:, None, None, :]
        if self.conf == "fixed":
            logc = torch.zeros_like(logc)
        if not self.delta:                      # DIAGNOSTIC: selection only, every pixel at its own plane
            d = torch.zeros_like(d)
        return d, logc


def vote(frames, z_frame, d, logc, z_scale, D, chunk=None):
    """Forward splat of every frame's raw pixels. frames (n, S, S) intensities (plane-major, n = D*K; S = 256
    native, or the splat_res resample of it), z_frame (n,) physical z_norm, d (n, S, S, 3) Delta (x, y, z
    normalised), logc (n, S, S); points on the S x S linspace(-1, 1) grid, output always (D, 256, 256).
    Weight = softmax over the K frames of a plane at each pixel of c, inside the plane's field of view (a pixel
    is out of FOV only where EVERY frame of the plane is 0, e.g. X/Y zero padding): each acquired pixel location
    votes with unit total weight, shared by its frames; dark tissue inside the FOV votes (a per-frame
    intensity > 1e-3 gate dropped 4.3 % of heart-ROI pixels and starved voxels whose top-c frame was gated).
    With Delta = 0 this equals e^c weighting. Voxels are normalised by the summed weight with a 1e-20 eps (the
    splat's own 1e-6 eps darkened voxels reached only by low-weight frames once Delta moved the winner away).
    Returns V (D, 256, 256), wsum (D, 256, 256) total weight, cov (D, 256, 256) plain coverage (holes)."""
    n, S = frames.shape[0], frames.shape[-1]
    K = n // D
    xs = torch.linspace(-1, 1, S, device=frames.device)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    fov = (frames.view(D, K, S, S) > 1e-3).any(1, keepdim=True).expand(D, K, S, S).reshape(n, S, S).float()
    w = torch.softmax(logc.view(D, K, S, S), 1).view(n, S, S) * fov
    chunk = chunk or n
    acc = cov = wsum = 0.0
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sc = torch.stack([xx.expand(e - s, -1, -1), yy.expand(e - s, -1, -1),
                          z_frame[s:e, None, None].float().expand(-1, S, S)], -1)
        pos = (sc + d[s:e]).reshape(1, -1, 3)
        inten = frames[s:e].float().reshape(1, -1)
        V, C = splat_to_volume(pos, inten, (D, GRID, GRID), z_scale, weight=w[s:e].reshape(1, -1))
        acc = acc + V * (C + 1e-6); wsum = wsum + C
        if not torch.is_grad_enabled():
            _, C0 = splat_to_volume(pos, inten, (D, GRID, GRID), z_scale, weight=fov[s:e].reshape(1, -1))
            cov = cov + C0
    V = acc / (wsum + 1e-20)
    V = torch.where(wsum < W_GRAD, V.detach(), V)        # same values; no gradient through a (nearly) empty voxel
    return V[0], wsum[0], (cov[0] if torch.is_tensor(cov) else None)


def fetch(frames, d, logc, D, K, adj_bias):
    """Arm V4, BACKWARD fetch instead of forward splat: output pixel p of plane z = softmax over the frames of
    planes z-1, z, z+1 of [c_f(p) (+ adj_bias for a neighbour plane)] * I_f(p + offset_f(p)), offset = the
    in-plane part of Delta (its z part is unused). frames (D*K, 256, 256), d (D*K, 256, 256, 3),
    logc (D*K, 256, 256). Returns V (D, 256, 256), the own-plane weight share (D, 256, 256)."""
    n = frames.shape[0]
    xs = torch.linspace(-1, 1, GRID, device=frames.device)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    grid = torch.stack([xx, yy], -1)[None] + d[..., :2]                               # (n, 256, 256, 2) x, y
    I = F.grid_sample(frames[:, None].float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    # a sample outside its plane's field of view (all frames 0 there, or past the grid edge) does not vote
    fov = (frames.view(D, K, GRID, GRID) > 1e-3).any(1, keepdim=True).expand(D, K, GRID, GRID).reshape(n, 1, GRID, GRID)
    ok = F.grid_sample(fov.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0] > 0.5
    logc = torch.where(ok, logc, torch.full_like(logc, -1e4))
    I, logc = I.view(D, K, GRID, GRID), logc.view(D, K, GRID, GRID)
    neg = torch.full_like(logc[:1], -1e4)
    up = torch.cat([logc[1:], neg]) + adj_bias                                        # plane z+1's frames, at z
    dn = torch.cat([neg, logc[:-1]]) + adj_bias                                       # plane z-1's frames, at z
    L = torch.cat([dn, logc, up], 1)                                                  # (D, 3K, 256, 256)
    zero = torch.zeros_like(I[:1])
    vals = torch.cat([torch.cat([zero, I[:-1]]), I, torch.cat([I[1:], zero])], 1)
    w = torch.softmax(L, 1)
    return (w * vals).sum(1), w[:, K:2 * K].sum(1)


def run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=False, amp=True):
    """images (D*K, 3, R, R) plane-major (R = the model input), frames (D, K, 256, 256) raw native intensities.
    -> V (D, 256, 256) [, dict(d, logc, wsum, cov)]; d / logc at the head's splat_res S (frames resampled to S
    when S != 256). amp=False runs the trunk + head in fp32 (tests: frame-order invariance holds
    to ~1e-7 relative in fp32; in bf16 the attention's reduction order adds ~1-ulp token noise)."""
    D, K = frames.shape[:2]
    z_frame = z_plane.repeat_interleave(K)
    z_scale = float(1.0 / (z_plane[1] - z_plane[0]))                                # = Z_HALF_MM / dz
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        outs = trunk(images, z_idx, is_ref, z_frame, z_plane, K)
        d, logc = head(outs, images)
    del outs
    if head.render == "fetch":
        V, own = fetch(frames.reshape(D * K, GRID, GRID), d, logc, D, K, head.adj_bias)
        wsum, cov = own, None
    else:
        S = d.shape[1]
        fr = frames.reshape(D * K, GRID, GRID)
        if S != GRID:                           # splat_res: native slice resampled to the point grid
            fr = F.interpolate(fr[:, None].float(), size=(S, S), mode="bilinear", align_corners=True)[:, 0]
        V, wsum, cov = vote(fr, z_frame, d, logc, z_scale, D,
                            chunk=None if torch.is_grad_enabled() else max(1, 120 * GRID * GRID // (S * S)))
    if not trunk.training and K > 16:
        torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()             # as train_trunk.run_model
    if aux:
        return V, dict(d=d, logc=logc, wsum=wsum, cov=cov, z_frame=z_frame, z_scale=z_scale)
    return V
