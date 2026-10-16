#!/usr/bin/env python
"""latent/eval_af60_rand.py for the 518 trunk with the compiled trunk class (latent/trunk_opt.LatentTrunkOpt;
checkpoints interchange with latent/trunk.py).

    python -m latent.eval_af60_rand_opt --trunk temp/owned1/e2/trunk_opt_rand_s10000/best.pt --out <dir>
"""
import sys

import latent.train_trunk_opt  # noqa: F401  (patches latent.train_trunk.LatentTrunk)
from latent.eval_af60_rand import main

if __name__ == "__main__":
    sys.exit(main())
