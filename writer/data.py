"""Long-series training episodes for the multi-frame writer (docs/134).

One EPISODE = one training subject rendered as an in-memory 60-frame bundle, like the eval
af60/hrv60 bundles but with the training rules:
  * cardiac position: REGULAR rhythm at integer gated phases (no AF/HRV simulation in training);
    plane z shows phase (start_z + f) % 12 at frame f, start_z random;
  * breathing: frame-wise, one direction + depth per subject, per-plane start phase, advancing
    DT/T_BREATH per frame (frame_selector.data.sample_breathing = build_af_bundle.simulate's rule);
    60 frames = 5 beats ≈ one breath per plane;
  * target = a random frame f_ref of the reference plane (slot 0's plane); GT = the unbreathed gated
    volume at that frame's phase;
  * anchor of plane z = a random frame of z at the target phase (what a phase-only selector picks:
    right phase, breathing unchosen); the reference plane's anchor is f_ref itself;
  * candidates of plane z = its anchor (index 0) + k-1 other random frames. `duplicate=True` is the
    CONTROL: every candidate is a copy of the anchor (same pixels), so extra capacity but no new
    content.
"""
import numpy as np
import torch

from frame_selector.data import T, sample_breathing
from training.data.respiratory import extract_slices_with_respiratory_vec

INPLANE_MM = 1.4


@torch.no_grad()
def render_bundle(phases, pos, disp, dz, chunk=240):
    """phases (T, D, H, W) in [0,1] on device; pos (D, F) int gated phases; disp (D, F, 3) mm
    -> (F, D, H, W) native breathed slices in [0,1] (the eval bundles' `breath/` contract)."""
    _, D, H, W = phases.shape
    Fn = pos.shape[1]
    dev = phases.device
    z = np.repeat(np.arange(D), Fn)
    t = np.asarray(pos).reshape(-1)
    d = np.asarray(disp).reshape(-1, 3)
    out = []
    for i in range(0, len(z), chunk):
        s = extract_slices_with_respiratory_vec(
            phases[None], torch.as_tensor(t[i:i + chunk], device=dev)[None],
            torch.as_tensor(z[i:i + chunk], device=dev)[None],
            torch.as_tensor(d[i:i + chunk], dtype=torch.float32, device=dev)[None],
            (float(dz), INPLANE_MM, INPLANE_MM), out_size=H)[0, ..., 0] / 255.0
        out.append(s)
    return torch.cat(out).view(D, Fn, H, W).permute(1, 0, 2, 3).contiguous()


def make_episode(sample, resp_cfg, rng, device, n_frames=60, k=16, duplicate=False, n_near=8):
    phases = torch.as_tensor(np.asarray(sample["phases"]), dtype=torch.float32, device=device)
    D = phases.shape[1]
    dz = float(np.asarray(sample["dz_mm"]).reshape(-1)[0])
    ref = int(round(float(np.asarray(sample["slice_indices"][0]).reshape(-1)[0])))
    start = rng.integers(T, size=D)
    pos = (start[:, None] + np.arange(n_frames)[None, :]) % T                  # (D, F) int
    disp = sample_breathing(D, n_frames, resp_cfg, rng)                        # (D, F, 3) mm
    bundle = render_bundle(phases, pos, disp, dz)                              # (F, D, H, W)
    f_ref = int(rng.integers(n_frames))
    target = int(pos[ref, f_ref])
    anchor = np.array([int(rng.choice(np.flatnonzero(pos[z] == target))) for z in range(D)])
    anchor[ref] = f_ref
    cand = np.empty((D, k), dtype=np.int64)
    for z in range(D):
        cand[z, 0] = anchor[z]
        if duplicate:
            cand[z, 1:] = anchor[z]
        else:
            # n_near nearest-phase frames (random tie order) + the rest random: at test time the
            # writer keeps its own top-scored frames, which are near-phase, so training must show
            # such frames; uniformly random candidates rarely include a right-phase rest frame.
            others = np.setdiff1d(np.arange(n_frames), [anchor[z]])
            d = np.abs(pos[z, others] - target) % T
            d = np.minimum(d, T - d) + rng.uniform(0, 0.1, size=len(others))
            near = others[np.argsort(d)[:n_near]]
            rest = rng.choice(np.setdiff1d(others, near), size=k - 1 - n_near, replace=False)
            cand[z, 1:] = np.concatenate([near, rest])
    heart = sample.get("heart_roi_canonical")
    # TRAINING LABELS ONLY (never model inputs; info contract docs/04): per candidate, its phase
    # distance to the target and its true breathing shift (x, y, z) in mm.
    dphi = np.abs(pos[np.arange(D)[:, None], cand] - target) % T
    dphi = np.minimum(dphi, T - dphi)                                            # (D, K)
    shift_mm = disp[np.arange(D)[:, None], cand][..., ::-1].copy()               # (D, K, 3) x, y, z
    return {"bundle": bundle, "pos": pos, "disp": disp, "dz": dz, "ref": ref, "f_ref": f_ref,
            "dphi": dphi, "shift_mm": shift_mm,
            "target": target, "anchor": anchor, "cand": cand, "gt": phases[target],
            "heart": None if heart is None else torch.as_tensor(np.asarray(heart), device=device).bool()}
