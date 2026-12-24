#!/usr/bin/env python
"""Train "every frame votes" (latent/splat_v0.py, goal V0 + arms) at 224.

Init = the CardioStitch 224 checkpoint, as the latent-fusion runs: its global-attention weights become the
trunk's write / self / read (latent/trunk_g.py), its DPT point head becomes the shared vote head with the
last 1x1 conv zeroed (Delta = 0, c = 0). Everything but patch_embed trains: write/read/self + gates + latent
offset + head at --lr, frame blocks + z_embedder + camera/register tokens at --lr-frame (train_trunk's
param groups and lrs). Loss = volume L1 + heart_w * heart-ROI L1 (+ V1's confidence term).

Episodes = latent.train's 60-frame HRV + breathing streams from the curated-v2 TRAIN split. --sample seq:
every plane shows K consecutive frames (K ~ U{k-range}); the reference plane's window contains the target
frame, only that frame carries the anchor token (latent/train_trunk_seq). --sample rand (arm R): non-reference
planes show K frames drawn at random from the stream; the reference plane as seq.
Val (every --val-every) = the source-stratified 30 val subjects (latent/strat_val.py) at --eval-n consecutive.

Arms:  V0  --sample seq --k-range 2,12              V1  V0 + --conf-loss 1,0.01
       V2  V0 + --rigid                               L   V0 + --k-range 12,<max>
       R   V0 + --sample rand                         C1  V0 + --conf fixed
       V4  V0 + --render fetch (backward fetch from planes z, z+-1)
docs/139 (round 3): Rref = R + --ref-sample rand (the reference plane ALSO shows k random frames, the target
frame forced in at a random slot, only it marked); R336 / R518 = R + --img 336 / 518 --splat-res <img>
(init = the 518 paper CardioStitch, run at --img; the trunk / DPT take any multiple of 14, DINOv2's position
embedding is interpolated); --splat-res = the splat's point density (splat_v0.VoteHead).
Resumes from <out>/last.pt (requeue-safe, SIGUSR1 -> save + exit).

    python -m latent.train_splat --out temp/owned1/vote/<arm> [--steps 30000] [arm flags]
"""
import argparse
import copy
import json
import os
import random
import signal
import time

import numpy as np
import torch
import torch.nn as nn

import latent.train_trunk_seq as TS
from latent import train as L
import latent.train_trunk as TT
import latent.train_trunk_g as G
import latent.phase_label as PL
from latent.splat_v0 import GRID, SplatTrunk, VoteHead, run_vote
from latent.strat_val import stratified_indices
from latent.train_trunk_g import CKPT_224
from inference.load_run import read_run_config
from vggt.utils.splat import sample_volume

MM = torch.tensor(L.rv.MM_PER_NORM)                                              # normalised -> mm (x, y, z)
# args that define the arm / schedule: a resume with any of them changed is refused
ARM_KEYS = ("steps", "lr", "lr_frame", "lr_head", "k_range", "sample", "conf", "rigid", "render", "no_delta",
            "conf_loss", "n_frames", "heart_w", "window", "seed", "gtae", "fixed_episode",
            "img", "init", "splat_res", "ref_sample", "max_frames", "gather_w", "ref_clean", "phase", "target",
            "phase_table", "train_split", "val_split", "warm", "conf_sup", "lr_c")


def with_split(cfg, path):
    """cfg with its split_file replaced (make_ds reads data.train's kwargs for every split); '' = cfg unchanged."""
    if not path:
        return cfg
    assert os.path.exists(path), path
    cfg = copy.deepcopy(cfg)
    node = cfg["data"]["train"]                                # the 518 run's old layout: dataset.dataset_configs[0]
    node = node["dataset"]["dataset_configs"][0] if "dataset" in node else node
    assert "split_file" in node, list(node)
    node["split_file"] = path
    return cfg


class CBoost(nn.Module):
    """docs/143 (3): a zero-init 1x1 conv added to the c channel of the head's last conv (forward hook), so c can
    learn at its own lr (--lr-c) while Delta keeps --lr-head (Adam is per-element scale-invariant, so a gradient
    multiplier would not do this). Identical function at init. fold() merges it into the last conv (export)."""

    def __init__(self, head):
        super().__init__()
        last = head.dpt.scratch.output_conv2[2]          # not a submodule: its params stay in the head group
        self.w = nn.Parameter(torch.zeros(1, last.in_channels, 1, 1))
        self.b = nn.Parameter(torch.zeros(1))
        last.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        extra = torch.nn.functional.conv2d(inp[0], self.w.to(inp[0].dtype), self.b.to(inp[0].dtype))
        return torch.cat([out[:, :-1], out[:, -1:] + extra], 1)

    def fold(self, sd, prefix="head.dpt.scratch.output_conv2.2."):
        """trainable_state dict -> the same dict as a plain VoteHead's: c row += w, bias += b; boost keys dropped."""
        sd = {k: v for k, v in sd.items() if not k.startswith("head.cboost.")}
        w, b = sd[prefix + "weight"].clone(), sd[prefix + "bias"].clone()
        w[-1:] += self.w.detach().to(w.dtype); b[-1:] += self.b.detach().to(b.dtype)
        sd[prefix + "weight"], sd[prefix + "bias"] = w, b
        return sd


def export_state(trunk, head):
    """Weights for best.pt / step ckpts: always a plain VoteHead's keys (eval_vote.load_model rebuilds from args)."""
    sd = TT.trainable_state(trunk, head)
    return head.cboost.fold(sd) if hasattr(head, "cboost") else sd


def frame_cbar(logc, frames):
    """(D*K, S, S) c, (D, K, 256, 256) frames -> (D, K) mean c over each frame's in-FOV pixels."""
    D, K = frames.shape[:2]
    if logc.shape[-1] != frames.shape[-1]:
        logc = torch.nn.functional.interpolate(logc[:, None], size=frames.shape[2:], mode="bilinear", align_corners=True)[:, 0]
    m = fov_mask(frames)
    return (logc.view(D, K, *frames.shape[2:]) * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1)


def plane_scores(ep, dev):
    """Oracle score s (docs/134: -(dphi/0.5)^2 - (|dz|/2mm)^2) of every shown frame -> (D, K) tensor."""
    s = np.asarray(ep["s"])
    return torch.as_tensor(s[np.arange(s.shape[0])[:, None], ep["cand"]], dtype=torch.float32, device=dev)


def csup_loss(logc, frames, ep):
    """docs/143 (3): per non-reference plane KL(q || softmax(cbar)), q = softmax(s) over the plane's frames."""
    cbar = frame_cbar(logc, frames)
    s = plane_scores(ep, cbar.device)
    q = torch.softmax(s, 1)
    kl = (q * (torch.log_softmax(s, 1) - torch.log_softmax(cbar, 1))).sum(1)
    keep = torch.ones_like(kl, dtype=torch.bool)
    keep[ep["ref"]] = False
    return kl[keep].mean()


def rho_c(logc, frames, ep):
    """Mean over non-reference planes of Spearman(cbar, s) (nan if every plane is constant)."""
    from scipy.stats import spearmanr
    cbar, s = frame_cbar(logc, frames).cpu().numpy(), plane_scores(ep, "cpu").numpy()
    r = [spearmanr(cbar[z], s[z])[0] for z in range(len(s)) if z != ep["ref"] and np.ptp(s[z]) > 0 and np.ptp(cbar[z]) > 0]
    return float(np.mean(r)) if r else float("nan")


def init_ckpt(img, init=""):
    """The CardioStitch checkpoint the arm starts from: --init, else the 224 one at 224, else the 518 paper run."""
    return init or (CKPT_224 if img == 224 else L.VGGT_CKPT)


def build(dev, conf="learn", rigid=False, window=3, render="splat", delta=True, img=224, init="", splat_res=0,
          phase="off"):
    """img = model input side (any multiple of 14). Sets latent.train_trunk_g.IMG, which inputs_from_batch
    resamples the native slices to (one process = one resolution). splat_res 0 = native 256.
    phase != 'off' (arm P, docs/145): the trunk gets the zero-init phi conditioning (SplatTrunk.add_phase)."""
    assert img % 14 == 0, img
    ck = init_ckpt(img, init)
    vggt, cfg_m = L.load_model_from_run(os.path.join(L.ROOT, ck), device=dev)
    if ck == CKPT_224:
        assert int(cfg_m["img_size"]) == img == 224, cfg_m["img_size"]
    G.IMG = img
    cfg, _ = read_run_config(os.path.join(L.ROOT, L.VGGT_CKPT))            # data: the 518 paper run's (as train_trunk_g)
    trunk = SplatTrunk(vggt.aggregator, gs=img // 14, window=window)
    if phase != "off":
        trunk.add_phase(PL.NF)
    trunk = trunk.to(dev)
    head = VoteHead(vggt.point_head, conf=conf, rigid=rigid, render=render, delta=delta,
                    splat_res=splat_res or GRID).to(dev)
    trunk.agg.patch_embed.requires_grad_(False)
    return trunk, head, cfg


def k_cap(k_lo, k_hi, max_frames, D):
    """Upper end of a step's K range: k_hi, or with --max-frames min(k_hi, max_frames // D) (R518 memory cap)."""
    if not max_frames:
        return k_hi
    hi = min(k_hi, max_frames // D)
    assert hi >= k_lo, (max_frames, D, k_lo)
    return hi


def rand_ref_window(f_ref, n_frames, k, rng):
    """Rref: k distinct frames of the reference plane's stream drawn at random, the target frame f_ref forced
    in at a random slot. -> (frames (k,), slot of f_ref)."""
    others = rng.choice(np.delete(np.arange(n_frames), f_ref), k - 1, replace=False)
    slot = int(rng.integers(k))
    return np.insert(others, slot, f_ref), slot


def episode(sample, resp_cfg, rng, dev, n_frames, k, mode, ref_mode="seq", ref_clean=False):
    """seq: latent.train_trunk_seq.seq_episode (consecutive windows). rand: same, then every non-reference
    plane's window replaced by k frames drawn at random from the stream. ref_mode='rand' (Rref, only with
    mode='rand'): the reference plane too (rand_ref_window), tslot = the target frame's slot.
    ref_clean (Rclean, docs/143): the anchored target frame is rendered without breathing (latent.train)."""
    ep = TS.seq_episode(sample, resp_cfg, rng, dev, n_frames, k, ref_clean=ref_clean)
    if mode == "rand":
        D, ref = ep["cand"].shape[0], ep["ref"]
        r = L.rand_cand(D, n_frames, k, rng)
        r[ref] = ep["cand"][ref]
        if ref_mode == "rand":
            r[ref], ep["tslot"] = rand_ref_window(int(ep["cand"][ref, ep["tslot"]]), n_frames, k, rng)
        ep["cand"] = r
    else:
        assert ref_mode == "seq", "a random reference plane is the Rref arm (--sample rand)"
    return ep


def gtae(ep):
    """SANITY input: every plane shows its GT target slice (K=1), the reference plane anchored."""
    ep["bundle"] = ep["gt"][None]
    ep["cand"] = np.zeros((ep["gt"].shape[0], 1), dtype=np.int64)
    ep["tslot"] = 0


def inputs(b, ep, dev, phase="off"):
    images, z_idx, is_ref, z_plane, frames = TS.build_inputs(b, ep, "rand", dev)  # anchor on the target frame only
    if phase != "off":                                                             # arm P: no anchor anywhere
        is_ref = torch.zeros_like(is_ref)
    return images, z_idx, is_ref, z_plane, frames


def int_target(b, ep, rng, dev, phase):
    """--target int (arm Pvol_int): the target becomes the acquired phase PL.int_phase picks for u ~ U[0, 1),
    and the GT is that phase as acquired (no blend). Inputs and every earlier draw are unchanged."""
    j = PL.int_phase(PL.lv_curve(b["seq_name"]), rng.uniform(), phase)
    ep["target"] = float(j)
    ep["gt"] = torch.as_tensor(np.asarray(b["phases"])[j], dtype=torch.float32, device=dev)


def episode_phi(b, ep, phase):
    """Arm P: the target's phase label (latent/phase_label.py) from this subject's LV curve and ep['target']."""
    return float(PL.phi(PL.lv_curve(b["seq_name"]), ep["target"], phase))


def conf_loss(frames, aux, gt, gamma, alpha):
    """VGGT-style per-pixel confidence term (goal V1): e_i = |I_i - V_gt(x_i + Delta_i)| with the position
    detached (no gradient into Delta); gamma * e^c * e - alpha * c over in-FOV pixels."""
    n = frames.shape[0] * frames.shape[1]
    assert aux["d"].shape[1] == GRID, "V1's confidence term is defined at the native splat (splat_res 256)"
    xs = torch.linspace(-1, 1, GRID, device=gt.device)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    sc = torch.stack([xx.expand(n, -1, -1), yy.expand(n, -1, -1), aux["z_frame"][:, None, None].float().expand(-1, GRID, GRID)], -1)
    pos = (sc + aux["d"].detach()).reshape(1, -1, 3)
    I = frames.reshape(1, -1)
    e = (I - sample_volume(gt[None], pos, aux["z_scale"])).abs()
    m = fov_mask(frames).reshape(1, -1)
    c = aux["logc"].reshape(1, -1)              # soft-bounded |c| < splat_v0.C_MAX: e^c finite, the minimum interior
    return ((gamma * c.exp() * e - alpha * c) * m).sum() / m.sum().clamp(min=1)


def gather_loss(frames, aux, gt):
    """training/loss.py's gather-placement auxiliary (docs/37) on every frame: |V_gt(x_i + Delta_i) - I_i| over real
    (non-padded, I > 1e-3) pixels, gradient into Delta. Unweighted by the vote confidence, as in the paper recipe."""
    n = frames.shape[0] * frames.shape[1]
    assert aux["d"].shape[1] == GRID, "gather is defined at the native splat (splat_res 256)"
    xs = torch.linspace(-1, 1, GRID, device=gt.device)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    sc = torch.stack([xx.expand(n, -1, -1), yy.expand(n, -1, -1), aux["z_frame"][:, None, None].float().expand(-1, GRID, GRID)], -1)
    pos = (sc + aux["d"].float()).reshape(1, -1, 3)
    with torch.autocast("cuda", enabled=False):
        I = frames.float().reshape(1, -1)
        m = (I > 1e-3).float()
        return ((sample_volume(gt.float()[None], pos, aux["z_scale"]) - I).abs() * m).sum() / m.sum().clamp(min=1)


def fov_mask(frames):
    """(D, K, H, W) -> float mask of the plane's field of view (any frame > 1e-3 there), as vote()."""
    return (frames > 1e-3).any(1, keepdim=True).expand_as(frames).float()


def logc_spread(logc, frames):
    """Mean over in-FOV pixels of the std of c across a plane's frames (what changes the vote weights)."""
    D, K = frames.shape[:2]
    if K < 2:
        return 0.0
    if logc.shape[-1] != frames.shape[-1]:          # splat_res != 256: read c on the native grid
        logc = torch.nn.functional.interpolate(logc[:, None], size=frames.shape[2:], mode="bilinear", align_corners=True)[:, 0]
    s = logc.view(D, K, *frames.shape[2:]).std(1)
    return float(s[fov_mask(frames)[:, 0] > 0].mean())


def forward(trunk, head, b, ep, dev, aux=False, phase="off", phi=None):
    """phi: arm P's query (default: the episode's own target, episode_phi); ignored when phase == 'off'."""
    images, z_idx, is_ref, z_plane, frames = inputs(b, ep, dev, phase)
    if phase != "off":
        trunk.phi = torch.tensor(episode_phi(b, ep, phase) if phi is None else phi, device=dev)
    out = run_vote(trunk, head, images, z_idx, is_ref, z_plane, frames, aux=aux)
    return out, frames


@torch.no_grad()
def evaluate(trunk, head, items, resp_cfg, dev, a, n=None):
    trunk.eval(); head.eval()
    rows = []
    for vi, b in items:
        ep = episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, a.n_frames, n or a.eval_n, "seq",
                     ref_clean=a.ref_clean)
        if ep["heart"] is None or not ep["heart"].any():
            continue
        if a.gtae:
            gtae(ep)
        (V, x), frames = forward(trunk, head, b, ep, dev, aux=True, phase=a.phase)
        m = ep["heart"]
        one = frames[:, 0].clone()                    # no-fusion baseline: each window's first frame, reference
        one[ep["ref"]] = frames[ep["ref"], ep["tslot"]]   # plane = the target frame (as eval_vote's 'frame')
        rows.append({"psnr": L.heart_psnr(V, ep["gt"], m), "psnr_frame0": L.heart_psnr(one, ep["gt"], m),
                     "hole_heart": float((x["cov"][m] < 0.5).float().mean()) if x["cov"] is not None else float("nan"),
                     "d_mm": float((x["d"] * MM.to(dev)).norm(dim=-1).mean()),
                     "logc_std": logc_spread(x["logc"], frames),
                     "rho_c": rho_c(x["logc"], frames, ep) if "s" in ep and not a.gtae else float("nan")})
    trunk.train(); head.train()
    r = {k: float(np.nanmean([x[k] for x in rows])) for k in rows[0]}
    r["n"] = len(rows)
    return r


def param_groups(trunk, head, lr, lr_frame, lr_head, lr_c=1e-4):
    """train_trunk's groups (write/read/self + gates + latent offset at lr; frame blocks + z/camera/register at
    lr_frame), plus the vote head at lr_head: at train_trunk's 2e-4 the pretrained DPT's displacement ran away
    (one-episode overfit: mean |Delta| 172 mm, 20.6 dB at step 100); at 5e-5 (CardioStitch's lr) the N=12
    overfit regressed after step 100 (26.4 -> 25.3 dB, Delta 10 -> 24 mm, holes 0.5 -> 4.5 %); at 1e-5 it
    rose monotonically with no holes (N=12 26.6 dB; N=60 29.0 dB at step 100)."""
    agg = trunk.agg
    frame = list(agg.frame_blocks.parameters()) + list(agg.z_embedder.parameters()) + [agg.camera_token, agg.register_token]
    mix = list(trunk.mix.parameters()) + [trunk.gate, trunk.lat0]
    if getattr(trunk, "phase_cond", None) is not None:                            # arm P: new layer, at lr
        mix += list(trunk.phase_cond.parameters())
    # V4's scalar neighbour bias learns at lr: at lr_head it could move only ~0.2 in 30k steps (prove-it)
    adj = [head.adj_bias] if hasattr(head, "adj_bias") else []
    cb = list(head.cboost.parameters()) if hasattr(head, "cboost") else []                 # docs/143 (3)
    hp = [p for p in head.parameters() if all(p is not q for q in adj + cb)]
    groups = [{"params": mix + adj, "lr": lr}, {"params": frame, "lr": lr_frame}, {"params": hp, "lr": lr_head}]
    return groups + ([{"params": cb, "lr": lr_c}] if cb else [])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-frame", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-5)
    ap.add_argument("--k-range", default="2,12")
    ap.add_argument("--max-frames", type=int, default=0, help="cap D*K per step: K ~ U{k_lo..min(k_hi, max_frames//D)} (R518; 0 = off)")
    ap.add_argument("--sample", choices=["seq", "rand"], default="seq")
    ap.add_argument("--ref-sample", choices=["seq", "rand"], default="seq", help="rand = arm Rref (needs --sample rand)")
    ap.add_argument("--img", type=int, default=224, help="model input side (multiple of 14)")
    ap.add_argument("--init", default="", help="init CardioStitch ckpt (default: 224 ckpt at 224, else the 518 paper run)")
    ap.add_argument("--splat-res", type=int, default=0, help="splat point density R^2 (0 = native 256)")
    ap.add_argument("--conf", choices=["learn", "fixed"], default="learn")
    ap.add_argument("--rigid", action="store_true")
    ap.add_argument("--render", choices=["splat", "fetch"], default="splat", help="fetch = arm V4")
    ap.add_argument("--no-delta", action="store_true", help="DIAGNOSTIC: Delta forced to 0 (selection only)")
    ap.add_argument("--conf-loss", default="", help="'gamma,alpha' (arm V1)")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--heart-w", type=float, default=0.5)
    ap.add_argument("--gather-w", type=float, default=0.0, help="gather-placement auxiliary weight (paper recipe 0.5)")
    ap.add_argument("--ref-clean", action="store_true",
                    help="arm Rclean (docs/143): the anchored reference frame without breathing, train AND val")
    ap.add_argument("--phase", choices=("off",) + PL.MODES, default="off",
                    help="arm P (docs/145): no reference marker; the target phase phi is a query added to every "
                         "frame's camera token. time2 / time3 / vol = the phi definition (latent/phase_label.py)")
    ap.add_argument("--target", choices=("frame", "int"), default="frame",
                    help="training target: frame = the reference plane's target frame (blended GT); int = arm "
                         "Pvol_int: an acquired phase picked ~uniform in phi (PL.int_phase), GT not blended. Val unchanged")
    ap.add_argument("--phase-table", default=None,
                    help="repo-relative LV-curve table for phi (default with --phase: latent/phase_lv_curves_cinema.json, "
                         "CineMA-acdc; '' = the older Task114 table). Saved in args.json; eval_vote.load_model reapplies it")
    ap.add_argument("--train-split", default="training/splits/pooled_curated_v5.txt",
                    help="split file for the TRAIN set ('' = the 518 run's pooled_curated_v2.txt)")
    ap.add_argument("--val-split", default="training/splits/pooled_curated_v5.txt",
                    help="split file for the VAL set, which picks best.pt ('' = pooled_curated_v2.txt, every arm "
                         "before Pvol_cin_v5: val PSNR is not comparable between the two)")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=12)
    ap.add_argument("--eval-n2", type=int, default=60, help="second val N (logged, not used for best.pt); 0 = off")
    ap.add_argument("--n-per-source", type=int, default=6)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing probes)")
    ap.add_argument("--fixed-episode", action="store_true", help="SANITY: train + validate on val episode 0 only")
    ap.add_argument("--gtae", action="store_true", help="SANITY: input = the GT target slice of every plane, K=1")
    ap.add_argument("--eval-only", default="", help="'init' or a ckpt: only evaluate the val set at --eval-n, into --out")
    ap.add_argument("--warm", default="", help="start from this ckpt's trainable weights (fresh optimizer / schedule)")
    ap.add_argument("--conf-sup", type=float, default=0.0, help="docs/143 (3): weight of the phase-supervised c loss (0 = off)")
    ap.add_argument("--lr-c", type=float, default=1e-4, help="lr of the c-only boost conv (with --conf-sup)")
    ap.add_argument("--keep-every", type=int, default=0, help="also save weights as step<k>.pt every k steps (0 = off)")
    a = ap.parse_args(argv)
    assert a.target == "frame" or a.phase != "off", "--target int needs --phase (R's anchored frame is the target)"
    if a.phase_table is None and a.eval_only not in ("", "init"):      # the table the ckpt was trained on
        a.phase_table = json.load(open(os.path.join(os.path.dirname(a.eval_only), "args.json"))).get("phase_table", "")
    if a.phase_table is None:
        a.phase_table = "latent/phase_lv_curves_cinema.json" if a.phase != "off" else ""
    assert not a.phase_table or a.phase != "off", "--phase-table needs --phase"
    PL.use_table(a.phase_table)
    k_lo, k_hi = (int(x) for x in a.k_range.split(","))
    cl = tuple(float(x) for x in a.conf_loss.split(",")) if a.conf_loss else None
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last.pt")
    dev = torch.device("cuda:0")
    torch.manual_seed(a.seed); random.seed(a.seed)
    trunk, head, cfg = build(dev, a.conf, a.rigid, a.window, a.render, not a.no_delta, a.img, a.init, a.splat_res,
                             a.phase)
    resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
    vds = L.make_ds(with_split(cfg, a.val_split), "val")
    vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
    val_items = [(i, vsub[i]) for i in stratified_indices(vds, a.n_per_source)]
    if a.eval_only:
        if a.eval_only != "init":
            TT.load_trainable(trunk, head, torch.load(a.eval_only, map_location=dev, weights_only=False)["model"])
        p = os.path.join(a.out, f"eval_n{a.eval_n}{'_gtae' if a.gtae else ''}{'_refclean' if a.ref_clean else ''}.json")
        if os.path.exists(p):
            raise SystemExit(f"{p} exists")
        t0 = time.time()
        m = evaluate(trunk, head, val_items, resp_cfg, dev, a)
        m.update(ckpt=a.eval_only, eval_n=a.eval_n, gtae=a.gtae, sec_per_volume=(time.time() - t0) / m["n"],
                 mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        print(json.dumps(m), flush=True)
        json.dump(m, open(p, "w"), indent=2)
        return
    if a.warm:                                  # before CBoost: a warm ckpt has plain VoteHead keys; a resume overrides
        TT.load_trainable(trunk, head, torch.load(a.warm, map_location=dev, weights_only=False)["model"])
    if a.conf_sup:
        head.cboost = CBoost(head)
        head.cboost.to(dev)
    opt = torch.optim.AdamW(param_groups(trunk, head, a.lr, a.lr_frame, a.lr_head, a.lr_c), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in opt.param_groups], total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(a.seed)
    start, best = 0, -1e9
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        old = {**{k: ap.get_default(k) for k in ARM_KEYS}, "phase_table": "", "train_split": "", "val_split": "",
               **ck["args"]}                                                        # ckpts from before these args
        diff = {k: (old[k], v) for k, v in vars(a).items() if k in ARM_KEYS and old[k] != v}
        if diff:
            raise SystemExit(f"resume config differs from {last}: {diff}")
        TT.load_trainable(trunk, head, ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, rng = ck["step"], ck["best"], ck["rng"]
        print(f"resumed from {last} at step {start}", flush=True)
    elif os.path.exists(os.path.join(a.out, "log.jsonl")):
        # requeued before the first checkpoint: keep the old log aside (never delete) and start over
        aside = os.path.join(a.out, f"log.jsonl.before_restart_{int(time.time())}")
        os.replace(os.path.join(a.out, "log.jsonl"), aside)
        print(f"no last.pt: restarting from scratch, previous log kept as {aside}", flush=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=2)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    n_par = sum(p.numel() for g in opt.param_groups for p in g["params"])
    print(f"trainable params {n_par / 1e6:.1f}M  val subjects {len(val_items)}", flush=True)

    def save(step, name="last.pt"):
        tmp = os.path.join(a.out, name + ".tmp")
        torch.save({"model": TT.trainable_state(trunk, head), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "best": best, "rng": rng, "args": vars(a)}, tmp)
        os.replace(tmp, os.path.join(a.out, name))

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))
    if a.fixed_episode:
        val_items = val_items[:1]
        it = iter(lambda: val_items[0][1], None)
    else:
        tds = L.make_ds(with_split(cfg, a.train_split), "train")
        loader = torch.utils.data.DataLoader(L.Subjects(tds, a.steps), batch_size=None,
                                             num_workers=a.workers, collate_fn=lambda x: x,
                                             worker_init_fn=lambda w: random.seed(1000 + w + 7919 * start + a.seed),
                                             persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None)
        it = iter(loader)
    trunk.train(); head.train()
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        b = next(it)
        ep_rng = np.random.default_rng(777 + val_items[0][0]) if a.fixed_episode else rng
        k = 1 if a.gtae else int(rng.integers(k_lo, k_cap(k_lo, k_hi, a.max_frames, np.asarray(b["phases"]).shape[1]) + 1))
        if a.fixed_episode:
            k = a.eval_n
        ep = episode(b, resp_cfg, ep_rng, dev, a.n_frames, k, a.sample, a.ref_sample, a.ref_clean)
        if a.target == "int":
            int_target(b, ep, rng, dev, a.phase)
        if a.gtae:
            gtae(ep)
        (V, aux), frames = forward(trunk, head, b, ep, dev, aux=True, phase=a.phase)
        loss, parts = L.loss_fn(V, ep, a.heart_w)
        if cl:
            lc = conf_loss(frames, aux, ep["gt"], *cl)
            loss = loss + lc
            parts["conf"] = float(lc)
        if a.gather_w > 0:
            lg = gather_loss(frames, aux, ep["gt"])
            loss = loss + a.gather_w * lg
            parts["gather"] = float(lg)
        if a.conf_sup:
            ls = csup_loss(aux["logc"], frames, ep)
            loss = loss + a.conf_sup * ls
            parts["csup"] = float(ls)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); sched.step()
        if step % a.log_every == 0:
            rec = dict(step=step, loss=float(loss), **parts, k=k, D=int(V.shape[0]), sec=time.time() - t0,
                       mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gate=trunk.gate.abs().mean().item(),
                       logc_std=logc_spread(aux["logc"].detach(), frames), d_abs=float(aux["d"].abs().mean()))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step == a.max_steps:
            break
        if step % a.val_every == 0 or step == a.steps:
            m = evaluate(trunk, head, val_items, resp_cfg, dev, a)
            if a.eval_n2:                                       # information only; best.pt is chosen at --eval-n
                m.update({f"{k}_n{a.eval_n2}": v for k, v in evaluate(trunk, head, val_items, resp_cfg, dev, a, a.eval_n2).items()})
            m.update(step=step, val=True, sec=time.time() - t0)
            print(json.dumps(m), flush=True)
            log.write(json.dumps(m) + "\n"); log.flush()
            if m["psnr"] > best:
                best = m["psnr"]
                torch.save({"model": export_state(trunk, head), "step": step}, os.path.join(a.out, "best.pt.tmp"))
                os.replace(os.path.join(a.out, "best.pt.tmp"), os.path.join(a.out, "best.pt"))
            save(step)
        elif step % a.ckpt_every == 0 or stop["flag"]:
            save(step)
        if a.keep_every and step % a.keep_every == 0:
            torch.save({"model": export_state(trunk, head), "step": step}, os.path.join(a.out, f"step{step}.pt"))
        if stop["flag"]:
            print(f"SIGUSR1: saved at step {step}, exiting for requeue", flush=True)
            raise SystemExit(0)


if __name__ == "__main__":
    main()
