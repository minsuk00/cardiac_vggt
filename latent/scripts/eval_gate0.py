"""Seq 224 trunk val eval (latent.train_trunk_seq --eval-ckpt) with every READ gate forced to 0 after loading:
the frame tokens never receive anything from the trunk latent, so the head sees CardioStitch frame blocks only."""
import sys

import latent.train_trunk_seq  # noqa: F401  (224 + seq patches)
import latent.train_trunk as TT

_load = TT.load_trainable


def load_gate0(trunk, head, sd):
    _load(trunk, head, sd)
    print("gates before:", trunk.gate.detach().float().cpu().numpy().round(3).tolist(), flush=True)
    trunk.gate.data.zero_()
    assert float(trunk.gate.abs().max()) == 0.0
    print("gates forced to 0", flush=True)


TT.load_trainable = load_gate0
sys.exit(TT.main())
