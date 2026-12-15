#!/usr/bin/env python
"""latent/ef_eval.py for the 518 trunk with the compiled trunk class (latent/trunk_opt.LatentTrunkOpt; checkpoints
interchange with latent/trunk.py): importing latent.train_trunk_opt swaps train_trunk.LatentTrunk.

    python -m latent.ef_eval_opt dump --model trunk --ckpt temp/owned1/e2/trunk_opt_rand_s10000/best.pt --ns 8,60 --out <dir>/in
"""
import latent.train_trunk_opt  # noqa: F401  (patches latent.train_trunk.LatentTrunk)
from latent.ef_eval import main

if __name__ == "__main__":
    main()
