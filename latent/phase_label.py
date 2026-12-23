"""Target-phase label phi in [0, 1) for arm P (docs/145 §8d): the reference marker is replaced by a scalar query.

Per subject, from its LV volume curve v (12 phases, latent/phase_lv_curves.json): ED = argmax v -> phi 0 (= 1),
ES = argmin v -> phi 0.5. pos = the target's fractional cine position in [0, 12) (latent.train.oracle_episode).
  time2  linear in time ED -> ES -> ED
  time3  time2 + D50 (first post-ES time the LV has refilled 50 % of SV, cyclic linear interp) -> 0.75
  vol    LV-volume fraction f = (v - min) / (max - min): systole 0.5 (1 - f), diastole 0.5 + 0.5 f
The model gets fourier(phi) = [cos 2 pi k phi, sin 2 pi k phi], k = 1..NF.
"""
import json
import os

import numpy as np
import torch

T = 12
NF = 8
MODES = ("time2", "time3", "vol")
DEFAULT_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_lv_curves.json")   # Task114
TABLE = DEFAULT_TABLE


def rel_path(seq_name):
    """MRIDataset seq_name 'mri_<mode>_<rel_path>_sax' (its subject dir is <rel_path>/sax, '/' -> '_') -> the
    table key (manifest rel_path, '/' -> '_')."""
    s = seq_name.split("_", 2)[2]
    assert s.endswith("_sax"), seq_name
    return s[:-len("_sax")]


def load_table(path=None):
    """{seq-name suffix: LV curve}; keys as rel_path with '/' -> '_' (how MRIDataset builds seq_name).
    path None = the current TABLE (read at call time, so use_table applies)."""
    path = path or TABLE
    return {k.replace("/", "_"): np.asarray(v, dtype=np.float64) for k, v in json.load(open(path)).items()}


_TAB = None


def use_table(path):
    """Point lv_curve / lv_curve_rel at another table (train_splat --phase-table; eval reads it from args.json).
    path = repo-relative; None / "" = the default (Task114) table. The cache is dropped whenever the table changes."""
    global TABLE, _TAB
    new = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path) if path else DEFAULT_TABLE
    assert os.path.exists(new), new
    if new != TABLE:
        TABLE, _TAB = new, None


def lv_curve(seq_name):
    """MRIDataset seq_name -> this subject's 12-phase LV curve (table loaded once per process)."""
    global _TAB
    if _TAB is None:
        _TAB = load_table()
    return _TAB[rel_path(seq_name)]


def lv_curve_rel(rel_path_):
    """Manifest rel_path (e.g. 'ACDC_sax/ACDC_patient102', as in eval bundles) -> LV curve."""
    global _TAB
    if _TAB is None:
        _TAB = load_table()
    return _TAB[rel_path_.replace("/", "_")]


def _interp(f, p):
    """Cyclic linear interpolation of the 12-phase curve f at fractional positions p (render_phase's blend)."""
    p = np.asarray(p, dtype=np.float64) % T
    lo = np.floor(p).astype(int)
    w = p - lo
    return f[lo % T] * (1 - w) + f[(lo + 1) % T] * w


def phi(v, pos, mode):
    """v (12,) LV volumes, pos scalar or array in [0, 12) -> phi in [0, 1)."""
    assert mode in MODES, mode
    v = np.asarray(v, dtype=np.float64)
    ed, es = int(v.argmax()), int(v.argmin())
    f = (v - v.min()) / (v.max() - v.min())
    Ls = (es - ed) % T
    u = (np.asarray(pos, dtype=np.float64) - ed) % T                              # time since ED, [0, 12)
    sys_ = u < Ls
    if mode == "vol":
        fp = _interp(f, ed + u)
        out = np.where(sys_, 0.5 * (1 - fp), 0.5 + 0.5 * fp)
    elif mode == "time2":
        out = np.where(sys_, 0.5 * u / Ls, 0.5 + 0.5 * (u - Ls) / (T - Ls))
    else:
        g = np.linspace(Ls, T, 1201)
        hit = _interp(f, ed + g) >= 0.5
        uD = float(g[np.argmax(hit)]) if hit.any() else Ls + 0.5 * (T - Ls)
        uD = min(max(uD, Ls + 1e-3), T - 1e-3)
        out = np.where(sys_, 0.5 * u / Ls,
                       np.where(u < uD, 0.5 + 0.25 * (u - Ls) / (uD - Ls), 0.75 + 0.25 * (u - uD) / (T - uD)))
    return np.mod(out, 1.0)


def int_phase(v, u, mode):
    """Arm Pvol_int: the acquired phase (0..11) whose label is circularly nearest u in [0, 1). With u ~ U[0, 1)
    each phase is picked in proportion to the phi interval it covers, so the trained labels spread evenly
    over phi instead of piling at the slow ED / ES states, and the GT is that phase, not a blend."""
    d = np.abs(phi(v, np.arange(T), mode) - u)
    return int(np.argmin(np.minimum(d, 1 - d)))


def fourier(p, nf=NF):
    """phi (...,) tensor -> (..., 2 nf)."""
    k = torch.arange(1, nf + 1, device=p.device, dtype=torch.float32)
    a = 2 * torch.pi * p.float()[..., None] * k
    return torch.cat([a.cos(), a.sin()], -1)
