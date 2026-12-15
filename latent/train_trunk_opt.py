#!/usr/bin/env python
"""latent/train_trunk.py with the compiled trunk (latent/trunk_opt.LatentTrunkOpt): same data, loss,
optimizer, checkpoints and CLI; only the trunk class differs (checkpoints interchange).

    python -m latent.train_trunk_opt --arm rand --out temp/owned1/e2/<name> [--steps 10000]
"""
import latent.train_trunk as TT
from latent.trunk_opt import LatentTrunkOpt

TT.LatentTrunk = LatentTrunkOpt

if __name__ == "__main__":
    TT.main()
