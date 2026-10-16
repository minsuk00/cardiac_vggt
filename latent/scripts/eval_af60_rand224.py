"""latent.eval_af60_rand with the 224 trunk patches (latent.train_trunk_g only replaces TT.build /
inputs_from_batch / head_kv; the E1 and CardioStitch arms use the 518 vggt and are untouched)."""
import sys

import latent.train_trunk_g  # noqa: F401
from latent import eval_af60_rand

sys.exit(eval_af60_rand.main())
