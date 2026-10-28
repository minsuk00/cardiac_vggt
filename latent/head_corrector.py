"""Reference-anchored iterative corrector (docs/141 §3): a warm-started COPY of R's DPT vote head that reads R's
cached trunk tokens (every frame's tokens have attended to the slot-0 reference, so the corrector sees each
frame in relation to the target phase) plus pixel feedback from the current volume, and outputs residual
corrections to (Delta, c). Replaces the token-blind 0.1M-param CNN of latent/iter_corrector.py, whose only
"error" was a frame vs the other frames' consensus (not the reference; probe: docs/141 §2).

Feedback (N_FB channels, at the 256 frame grid, resized to the head's 224 output grid):
  0 I   1 y_hat (LOO current volume at the frame pixel's landing point)   2 I - y_hat   3 log1p(LOO weight)
  4 c / 5   5-7 Delta in cm   8 fov   9 I_ref (the reference frame, every frame gets the same map)
  10 r_ref = I_ref - y_hat_ref: the reference vs the current volume WITHOUT the reference at the reference's
     landing points -- the ENS-style residual, zero when the volume reproduces the target slice
  11 plane mean over the K frames of |I - y_hat|
mode 'zero' zeroes FEEDBACK_H (everything that depends on the current volume); 'oracle' uses the GT volume
for y_hat and y_hat_ref. Injection: out += inj(phi(fb)) between the head's output_conv1 (+pos embed) and
output_conv2; inj and the copy's last conv are zero-initialised, so every iterate == R at init.
Update (ENS): Delta += beta * dDelta (tanh-capped CAP_MM per axis), c += beta * dc.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import latent.iter_corrector as IC
from latent.splat_v0 import C_MAX, GRID, vote
from vggt.heads.dpt_head import DPT_INTERMEDIATE_LAYERS, custom_interpolate
from vggt.utils.splat import sample_volume

N_FB = 12
FEEDBACK_H = (1, 2, 3, 10, 11)


@torch.no_grad()
def features(frames, z_frame, d, logc, z_scale, D, ref_idx, mode="iter", gt=None):
    """-> (n, N_FB, 256, 256) bf16 feedback maps (see module doc)."""
    n, S = frames.shape[0], frames.shape[-1]
    K = n // D
    I = frames.float()
    _, fov = IC.vote_weights(frames, logc, D)
    yh, wl = IC.loo_sim(frames, z_frame, d, logc, z_scale, D)
    if mode == "oracle":
        yh = sample_volume(gt[None].float(), IC.landing(z_frame, d).reshape(1, -1, 3), z_scale).view(n, S, S)
    err = (I - yh).abs() * fov
    pmean = err.view(D, K, S, S).mean(1, keepdim=True).expand(D, K, S, S).reshape(n, S, S)
    ref = I[ref_idx].expand(n, S, S)
    rres = (I[ref_idx] - yh[ref_idx]).expand(n, S, S)
    dcm = (d * torch.tensor(IC.MM_PER_NORM, device=d.device) / 10.0).permute(0, 3, 1, 2)
    x = torch.cat([I[:, None], yh[:, None], (I - yh)[:, None], torch.log1p(wl)[:, None], logc[:, None] / 5.0, dcm,
                   fov[:, None], ref[:, None], rres[:, None], pmean[:, None]], 1)
    if mode == "zero":
        x[:, list(FEEDBACK_H)] = 0.0
    return x.to(torch.bfloat16)


class HeadCorrector(nn.Module):
    def __init__(self, head, beta=0.1, width=64):
        super().__init__()
        self.dpt = copy.deepcopy(head.dpt)
        self.dpt.requires_grad_(True)
        self.beta = beta
        ch = self.dpt.scratch.output_conv2[0].in_channels
        self.phi = nn.Sequential(nn.Conv2d(N_FB, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.inj = nn.Conv2d(width, ch, 1)
        # only the last conv is zero (every iterate == R): a zero inj too would starve the feedback path of
        # gradient (overfit 1: inj stayed ~0 and ITER == ZERO == ORACLE to 0.01 dB, docs/141 §3.3)
        last = self.dpt.scratch.output_conv2[-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        nn.init.normal_(self.inj.weight, std=1e-2); nn.init.zeros_(self.inj.bias)
        self.register_buffer("cap", torch.tensor([IC.CAP_MM / m for m in IC.MM_PER_NORM]))

    def _run(self, toks, images, fb):
        """toks: 4 x (m, P, 2048) block 4/11/17/23 tokens, images (m, 3, H, W), fb (m, N_FB, 256, 256) -> (m, 4, H, W)."""
        dpt = self.dpt
        m, _, H, W = images.shape
        ph, pw = H // dpt.patch_size, W // dpt.patch_size
        feats = []
        for j, x in enumerate(toks):
            x = dpt.norm(x).permute(0, 2, 1).reshape(m, x.shape[-1], ph, pw)
            x = dpt.projects[j](x)
            if dpt.pos_embed:
                x = dpt._apply_pos_embed(x, W, H)
            feats.append(dpt.resize_layers[j](x))
        out = custom_interpolate(dpt.scratch_forward(feats), (ph * dpt.patch_size, pw * dpt.patch_size),
                                 mode="bilinear", align_corners=True)
        if dpt.pos_embed:
            out = dpt._apply_pos_embed(out, W, H)
        f = F.interpolate(fb.to(out.dtype), size=(H, W), mode="bilinear", align_corners=True)
        out = out + self.inj(self.phi(f))
        return dpt.scratch.output_conv2(out)

    def forward(self, outs, images, fb, chunk=8):
        """outs: the trunk's 4 token tensors (n, P, 2048); -> dd (n, 256, 256, 3) normalised, dc (n, 256, 256)."""
        assert len(outs) == len(DPT_INTERMEDIATE_LAYERS)
        rs = []
        for s in range(0, images.shape[0], chunk):
            e = min(s + chunk, images.shape[0])
            args = ([o[s:e] for o in outs], images[s:e], fb[s:e])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if self.training and torch.is_grad_enabled():
                    r = checkpoint(self._run, *args, use_reentrant=False)
                else:
                    r = self._run(*args)
            rs.append(r.float())
        r = F.interpolate(torch.cat(rs), size=(GRID, GRID), mode="bilinear", align_corners=True)
        dd = torch.tanh(r[:, :3]).permute(0, 2, 3, 1) * self.cap
        dc = C_MAX * torch.tanh(r[:, 3] / C_MAX)
        return dd, dc


def step(corr, outs, images, frames, z_frame, d, logc, z_scale, D, ref_idx, mode="iter", gt=None):
    """One iteration from detached (d, logc) -> V (D, 256, 256), d_new, logc_new (graph only through corr)."""
    d, logc = d.detach(), logc.detach()
    fb = features(frames, z_frame, d, logc, z_scale, D, ref_idx, mode, gt)
    dd, dc = corr(outs, images, fb)
    d_new, c_new = d + corr.beta * dd, logc + corr.beta * dc
    V, _, _ = vote(frames, z_frame, d_new, c_new, z_scale, D, chunk=None if torch.is_grad_enabled() else IC.VOTE_CHUNK)
    return V, d_new, c_new


def iterate(corr, outs, images, frames, z_frame, d0, c0, z_scale, D, ref_idx, n_iter, mode="iter", gt=None):
    """Inference: V_0 (the base vote) then n_iter corrected volumes -> n_iter + 1 volumes, final (d, c)."""
    with torch.no_grad():
        Vs = [vote(frames, z_frame, d0, c0, z_scale, D, chunk=IC.VOTE_CHUNK)[0]]
        d, c = d0, c0
        for _ in range(n_iter):
            V, d, c = step(corr, outs, images, frames, z_frame, d, c, z_scale, D, ref_idx, mode, gt)
            Vs.append(V)
    return Vs, d, c
