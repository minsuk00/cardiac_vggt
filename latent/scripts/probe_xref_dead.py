"""docs/142 §9: why T1's XRef got zero gradient after ~step 310 (Adam exp_avg at the fp32 denormal floor). Frozen, 2 val
episodes: on a T1 checkpoint, hook XRef's MLP to log the GELU pre-activations, the pre-tanh logit o, tanh saturation
(|o| > 14.9 = C_MAX - 0.1 in bf16 terms) and the across-frame std of the offset; then backprop sum(off * g) for a random
g with and without autocast and report the XRef grad norm.

    python -m latent.scripts.probe_xref_dead temp/owned1/iter2/t1_xref:step1000.pt
"""
import json
import os
import sys

import numpy as np
import torch

import latent.train_splat as TSP
import latent.trunk_corrector as TC
from latent import train as L
from latent.splat_v0 import C_MAX, GRID
from latent.strat_val import stratified_indices
from latent.train_iter import BASE_R, load_base
from vggt.utils.checkpoint_stage import stage_checkpoint_to_local

run, ck = sys.argv[1].split(":")
dev = torch.device("cuda:0")
trunk, head, cfg = load_base(BASE_R, dev)
tc = TC.TrunkCorrector(trunk, head, trunk.gs * 14, kind="xref").to(dev)
tc.load_state_dict(torch.load(stage_checkpoint_to_local(os.path.join(run, ck)), map_location=dev, weights_only=False)["model"])
tc.eval()
cap = {}
tc.xref.mlp[0].register_forward_hook(lambda m, i, o: cap.__setitem__("pre_gelu", o.detach().float()))
tc.xref.mlp[2].register_forward_hook(lambda m, i, o: cap.__setitem__("o", o.detach().float()))
resp_cfg = dict(cfg["data"]["augmentation"]["respiratory"])
vds = L.make_ds(cfg, "val")
vsub = L.Subjects(vds, len(vds.subjects), seeded=True)
for vi in stratified_indices(vds, 6)[:2]:
    b = vsub[vi]
    ep = TSP.episode(b, resp_cfg, np.random.default_rng(777 + vi), dev, 60, 60, "seq")
    images, z_idx, is_ref, z_plane, frames = TSP.inputs(b, ep, dev)
    D, K = frames.shape[:2]
    zf = z_plane.repeat_interleave(K)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = TC.lower(trunk, images, z_idx, is_ref, zf, z_plane, K)
        outs = list(st["outs"]) + tc.upper(st["tokens"], st["lat"], st["ctx"], st["dt"], st["ps"])
    t = outs[-1].detach()
    ref = t[st["ref"][0]]
    r = {"subject": int(vi), "n": int(t.shape[0]), "tok_dtype": str(t.dtype)}
    for amp in (True, False):
        tc.xref.zero_grad()
        tc.xref.train()
        x = t[:64].clone()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            off = tc.xref(x, ref)
        g = torch.randn_like(off)
        (off * g).sum().backward()
        gn = {n: float(p.grad.norm()) if p.grad is not None else None for n, p in tc.xref.named_parameters()}
        o, pg = cap["o"], cap["pre_gelu"]
        r[f"amp{int(amp)}"] = {
            "o_absmean": float(o.abs().mean()), "o_absmax": float(o.abs().max()), "o_std_over_frames": float(o.std(0).mean()),
            "frac_tanh_sat": float((o.abs() > C_MAX - 0.1).float().mean()),
            "off_std_over_frames": float(off.detach().float().std(0).mean()),
            "frac_gelu_dead": float((pg < -4).float().mean()), "pre_gelu_mean": float(pg.mean()), "pre_gelu_std": float(pg.std()),
            "grad_norm_total": float(np.sqrt(sum(v ** 2 for v in gn.values() if v is not None))), "grad_norm": gn}
    print(json.dumps(r, indent=1), flush=True)
