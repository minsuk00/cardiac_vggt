"""latent.ef_eval score, but with 'gt' added to each subject's arm list (eval_af60_rand's finalize
manifest omits it, so score() KeyErrors at the summary). Reads only; writes to --out."""
import json
import sys

from latent import ef_eval

_load = json.load


def load(f):
    d = _load(f)
    if isinstance(d, dict) and "subjects" in d:
        for m in d["subjects"]:
            if "gt" not in m["arms"]:
                m["arms"] = ["gt"] + list(m["arms"])
    return d


json.load = load
sys.exit(ef_eval.main())
