"""docs/142 §15g: 1D CPU toy for why the own error (frame - vote of the frames) fails as an ENS residual.
A ring (blood 1, wall 0.5, outside 0.1) whose radius varies with cardiac phase (0.2..0.5); K=60 frames at random
phases; target = radius 0.5. Each frame gets one radial scale s_f (its 'Delta'); V = linear forward splat with
softmax(-beta*|dphase|) weights. Prints the own error / GT error / |V-GT| at: selection (no warp), motion-compensating
truth, all frames warped to a common wrong radius (0.35, 0.20); then runs Stage-B-style alternating descent on the own
error (V rebuilt under no_grad each pass). Finding: the own error is ~0 at the truth AND at any common shape (gauge);
descent from a soft-c start lowers the own error while |V-GT| rises. Written by the §15g debate auditor (2026-11-19).

    python -m latent.scripts.toy_own_error_gauge
"""
import math

import torch

torch.manual_seed(0)
N = 400; x = torch.linspace(-1, 1, N); K = 60


def prof(u):  # template in normalised radius u: blood 1, wall 0.5 (0.8<u<1), outside 0.1 (fov nonzero)
    s = 0.02
    return 0.1 + 0.4 * torch.sigmoid((1 - u.abs()) / s) + 0.5 * torch.sigmoid((0.8 - u.abs()) / s)


phase = torch.rand(K)                       # random cardiac phase in [0,1)
r = 0.35 + 0.15 * torch.cos(2 * math.pi * phase)    # radius 0.2..0.5
r_t = 0.5                                   # target = ED (r=0.5)
I = torch.stack([prof(x / rk) for rk in r]); GT = prof(x / r_t)
dphi = torch.minimum(phase, 1 - phase)      # phase distance to target


def splat(L, w):   # linear forward splat of I at landings L with weights w -> V on grid
    g = (L + 1) / 2 * (N - 1); i0 = g.floor().clamp(0, N - 2); a = g - i0; i0 = i0.long()
    acc = torch.zeros(N); ws = torch.zeros(N)
    for idx, ww in ((i0, 1 - a), (i0 + 1, a)):
        acc = acc.index_add(0, idx.flatten(), (w * ww * I).flatten()); ws = ws.index_add(0, idx.flatten(), (w * ww).flatten())
    return acc / (ws + 1e-20), ws


def samp(V, L):
    g = ((L + 1) / 2 * (N - 1)).clamp(0, N - 1 - 1e-4); i0 = g.floor().long(); a = g - i0
    return V[i0] * (1 - a) + V[i0 + 1] * a


def weights(beta):   # softmax over frames of c=-beta*dphi (per pixel same)
    c = -beta * dphi
    return torch.softmax(c, 0)[:, None].expand(K, N)


heart = (x.abs() < 0.6).float()


def obj(s, w, Y=None, weighted=True):
    L = s[:, None] * x[None]; V, _ = splat(L, w); Yv = V if Y is None else Y
    E = (I - samp(Yv, L)).abs() * heart; m = w * heart if weighted else heart.expand(K, N)
    return float((E * m).sum() / m.sum()), float(((V - GT).abs() * heart).sum() / heart.sum())


s_sel = torch.ones(K); s_tgt = r_t / r; rbar = 0.35; s_mean = rbar / r; s_r02 = 0.2 / r
for name, beta in (("onehot(beta=200)", 200.), ("soft(beta=3)", 3.), ("uniform", 0.)):
    w = weights(beta)
    print(f"--- c {name}: top-weight share={float(w[:, 0].max()):.2f}")
    for lab, s in (("selection Δ=0", s_sel), ("motion-comp→target", s_tgt), ("warp all→r=0.35", s_mean),
                   ("warp all→r=0.20", s_r02)):
        ew, vg = obj(s, w); eu, _ = obj(s, w, weighted=False); eg, _ = obj(s, w, Y=GT)
        print(f"{lab:22s} E_self w={ew:.4f} unw={eu:.4f} | E_GT w={eg:.4f} | |V-GT|={vg:.4f}")
# Stage-B style alternating descent with soft / sharper / one-hot c
for beta in (3., 10., 200.):
    for start, s0 in (("Δ=0", s_sel), ("motion-comp", s_tgt)):
        w = weights(beta); logs = torch.log(s0.clone()).requires_grad_(True); opt = torch.optim.Adam([logs], lr=0.01)
        traj = []
        for p in range(300):
            with torch.no_grad():
                V, _ = splat(torch.exp(logs)[:, None] * x[None], w)
            L = torch.exp(logs)[:, None] * x[None]; E = ((I - samp(V, L)).abs() * w * heart).sum() / (w * heart).sum()
            if p == 0:
                g = torch.autograd.grad(E, logs, retain_graph=True)[0]
            opt.zero_grad(); E.backward(); opt.step()
            if p in (0, 30, 299):
                with torch.no_grad():
                    V, _ = splat(torch.exp(logs)[:, None] * x[None], w)
                    traj.append((p, float(((V - GT).abs() * heart).sum() / heart.sum()), float(E)))
        with torch.no_grad():
            rimp = r * torch.exp(logs); wf = w[:, 0]
        corr = float(torch.corrcoef(torch.stack([g, r - (wf * r).sum()]))[0, 1])
        print(f"beta={beta} start={start}: corr(grad, r_f - r̄w)={corr:+.2f}; "
              f"traj(pass,|V-GT|,E)={[(a, round(b, 4), round(c, 4)) for a, b, c in traj]}; "
              f"final implied radius={float((wf * rimp).sum()):.3f} "
              f"spread={float(((wf * (rimp - (wf * rimp).sum()) ** 2).sum()).sqrt()):.3f}; "
              f"target 0.5, w-mean r={float((wf * r).sum()):.3f}")
