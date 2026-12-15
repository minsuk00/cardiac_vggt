#!/usr/bin/env python
"""latent/ef_eval.py for the 224 trunk: importing latent.train_trunk_g first patches train_trunk's
build / inputs_from_batch / head_kv, so `dump --model trunk` builds and runs LatentTrunkG at 224.

    python -m latent.ef_eval_g dump --model trunk --ckpt temp/owned1/e2/trunk224_rand_s10000/last.pt --ns 8 --out <dir>/in
"""
import latent.train_trunk_g  # noqa: F401  (patches latent.train_trunk)
from latent.ef_eval import main

if __name__ == "__main__":
    main()
