"""SVoRT-style iterative corrector on the every-frame vote (docs/140 §8, goal docs/141).

Base = a FROZEN vote arm (R): trunk + DPT head give per frame pixel a displacement Delta_0 and a confidence logit
c_0; vote() splats every frame's raw pixels. Iteration k = 1..n:
  1. feedback (no grad): every frame pixel's landing point x = scanner + Delta_{k-1}; the simulated frame
     y_hat = the LEAVE-ONE-OUT current volume at x, (A - A_f) / (W - W_f) sampled at x, where A / W = the vote's
     weighted intensity / weight sums and A_f / W_f = frame f's own share (exact by linearity: equals splatting
     every frame except f). mode 'oracle': y_hat = the GT target volume at x.
  2. a small shared per-frame CNN at full pixel resolution reads [I, y_hat, I - y_hat, c, Delta, LOO weight,
     plane mean / min of |I - y_hat|, fov] and outputs RESIDUAL corrections; c_k = c_{k-1} + dc,
     Delta_k = Delta_{k-1} + dDelta (dDelta tanh-capped at CAP_MM per axis per pass, dc soft-bounded by C_MAX);
  3. re-splat with the unchanged vote().
The last conv is zero-initialised: every iterate equals the base vote exactly at init. Inputs to each iteration
are detached (ENS): gradients reach the corrector only through that iteration's own dc / dDelta.
mode 'zero' (control): the feedback channels (y_hat, I - y_hat, LOO weight, the two pools) are zeroed.
Gating-free: no phase / breathing input; every frame takes the same path; the plane pools are symmetric.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from latent.splat_v0 import C_MAX, GRID, vote
from vggt.utils.splat import sample_volume, splat_to_volume

MM_PER_NORM = (0.5 * 255 * 1.4, 0.5 * 255 * 1.4, 90.0)   # normalised -> mm (x, y, z), as run_vggt.MM_PER_NORM
CAP_MM = 3.0
N_IN = 11
FEEDBACK = (1, 2, 8, 9, 10)                               # channels zeroed in mode 'zero' (see features())
VOTE_CHUNK = 120                                          # run_vote's no-grad chunk at splat_res 256 (same sum order)


def landing(z_frame, d):
    """(n,) z, (n, S, S, 3) Delta -> (n, S, S, 3) splat positions, exactly as vote() builds them."""
    n, S = d.shape[:2]
    xs = torch.linspace(-1, 1, S, device=d.device)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    sc = torch.stack([xx.expand(n, -1, -1), yy.expand(n, -1, -1), z_frame[:, None, None].float().expand(-1, S, S)], -1)
    return sc + d


def vote_weights(frames, logc, D):
    """vote()'s per-pixel weights: softmax over a plane's K frames of c, inside the plane's FOV. -> (w, fov)."""
    n, S = frames.shape[0], frames.shape[-1]
    K = n // D
    fov = (frames.view(D, K, S, S) > 1e-3).any(1, keepdim=True).expand(D, K, S, S).reshape(n, S, S).float()
    return torch.softmax(logc.view(D, K, S, S), 1).view(n, S, S) * fov, fov


def _splat_sums(pos, inten, w, D, z_scale):
    """Raw (un-normalised) weighted intensity and weight sums of a batch of frames: (B, D, 256, 256) each."""
    B = pos.shape[0]
    V, C = splat_to_volume(pos.reshape(B, -1, 3), inten.reshape(B, -1), (D, GRID, GRID), z_scale, weight=w.reshape(B, -1))
    return V * (C + 1e-6), C


@torch.no_grad()
def loo_sim(frames, z_frame, d, logc, z_scale, D, chunk=32):
    """Leave-one-out simulated frames. frames (n, 256, 256), z_frame (n,), d (n, 256, 256, 3), logc (n, 256, 256).
    -> y_hat (n, 256, 256), w_loo (n, 256, 256) = the other frames' weight at each landing point (0 = no other
    frame reaches it; y_hat is 0 there)."""
    n, S = frames.shape[0], frames.shape[-1]
    w, _ = vote_weights(frames, logc, D)
    pos = landing(z_frame, d)
    A = W = 0.0
    for s in range(0, n, chunk):                                          # the vote's sums over every frame
        a, c = _splat_sums(pos[s:s + chunk].reshape(1, -1, 3), frames[s:s + chunk].float(), w[s:s + chunk], D, z_scale)
        A, W = A + a, W + c
    yh, wl = torch.empty_like(frames, dtype=torch.float32), torch.empty_like(frames, dtype=torch.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        p = pos[s:e].reshape(e - s, -1, 3)
        af, wf = _splat_sums(p, frames[s:e].float(), w[s:e], D, z_scale)   # each frame's own share, batched
        a_own, w_own = sample_volume(af, p, z_scale), sample_volume(wf, p, z_scale)
        pf = p.reshape(1, -1, 3)
        a_all = sample_volume(A, pf, z_scale).view(e - s, -1)
        w_all = sample_volume(W, pf, z_scale).view(e - s, -1)
        wo = (w_all - w_own).clamp(min=0)
        ok = wo > 1e-6
        yh[s:e] = torch.where(ok, (a_all - a_own) / wo.clamp(min=1e-6), torch.zeros_like(wo)).view(e - s, S, S)
        wl[s:e] = torch.where(ok, wo, torch.zeros_like(wo)).view(e - s, S, S)
    return yh, wl


@torch.no_grad()
def features(frames, z_frame, d, logc, z_scale, D, mode="iter", gt=None):
    """Per-frame corrector input (n, N_IN, 256, 256), fp32. Channels: 0 I, 1 y_hat, 2 I - y_hat, 3 c / 5,
    4-6 Delta in cm, 7 fov, 8 log1p(LOO weight), 9 / 10 plane mean / min over the K frames of |I - y_hat|."""
    n, S = frames.shape[0], frames.shape[-1]
    K = n // D
    I = frames.float()
    _, fov = vote_weights(frames, logc, D)
    if mode == "oracle":
        yh = sample_volume(gt[None].float(), landing(z_frame, d).reshape(1, -1, 3), z_scale).view(n, S, S)
        _, wl = loo_sim(frames, z_frame, d, logc, z_scale, D)
    else:
        yh, wl = loo_sim(frames, z_frame, d, logc, z_scale, D)
    err = (I - yh).abs() * fov
    em = err.view(D, K, S, S)
    pmean = em.mean(1, keepdim=True).expand(D, K, S, S).reshape(n, S, S)
    pmin = em.amin(1, keepdim=True).expand(D, K, S, S).reshape(n, S, S)
    mm = torch.tensor(MM_PER_NORM, device=d.device)
    dcm = (d * mm / 10.0).permute(0, 3, 1, 2)
    x = torch.cat([I[:, None], yh[:, None], (I - yh)[:, None], logc[:, None] / 5.0, dcm, fov[:, None],
                   torch.log1p(wl)[:, None], pmean[:, None], pmin[:, None]], 1)
    if mode == "zero":
        x[:, list(FEEDBACK)] = 0.0
    return x


class _Block(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(F.gelu(x))))


class Corrector(nn.Module):
    """Shared per-frame CNN (dilations 1-2-4-8-1, ~37 px receptive field radius ~ 52 mm). -> (dDelta, dc)."""

    def __init__(self, ch=32, dil=(1, 2, 4, 8, 1), amp=True):
        super().__init__()
        self.amp = amp                                    # bf16 convs; amp=False = fp32 (tests: order invariance)
        self.stem = nn.Conv2d(N_IN, ch, 3, padding=1)
        self.blocks = nn.Sequential(*[_Block(ch, k) for k in dil])
        self.out = nn.Conv2d(ch, 4, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer("cap", torch.tensor([CAP_MM / m for m in MM_PER_NORM]))

    def _run(self, x):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda and self.amp):
            r = self.out(self.blocks(self.stem(x))).float()
        return r

    def forward(self, x, chunk=64):
        """x (n, N_IN, S, S) -> dd (n, S, S, 3) normalised units, dc (n, S, S)."""
        outs = []
        for s in range(0, x.shape[0], chunk):
            xs = x[s:s + chunk]
            if self.training and torch.is_grad_enabled():
                outs.append(checkpoint(self._run, xs, use_reentrant=False))
            else:
                outs.append(self._run(xs))
        r = torch.cat(outs)
        dd = torch.tanh(r[:, :3]).permute(0, 2, 3, 1) * self.cap
        dc = C_MAX * torch.tanh(r[:, 3] / C_MAX)
        return dd, dc


def step(corr, frames, z_frame, d, logc, z_scale, D, mode="iter", gt=None):
    """One iteration from detached (d, logc). -> V (D, 256, 256), d_new, logc_new (graph only through corr)."""
    d, logc = d.detach(), logc.detach()
    x = features(frames, z_frame, d, logc, z_scale, D, mode, gt)
    dd, dc = corr(x)
    d_new, c_new = d + dd, logc + dc
    V, _, _ = vote(frames, z_frame, d_new, c_new, z_scale, D, chunk=None if torch.is_grad_enabled() else VOTE_CHUNK)
    return V, d_new, c_new


def iterate(corr, frames, z_frame, d0, c0, z_scale, D, n_iter, mode="iter", gt=None):
    """Inference: V_0 (the base vote, as run_vote) then n_iter corrected volumes. -> n_iter + 1 volumes, final (d, c)."""
    with torch.no_grad():
        Vs = [vote(frames, z_frame, d0, c0, z_scale, D, chunk=VOTE_CHUNK)[0]]
        d, c = d0, c0
        for _ in range(n_iter):
            V, d, c = step(corr, frames, z_frame, d, c, z_scale, D, mode, gt)
            Vs.append(V)
    return Vs, d, c
