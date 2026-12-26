"""Score an E=0 evidence model on exactly the post-prefix targets used by retrieval."""
import argparse
import json
import os

import numpy as np

from .diagnose import load_run
from .evaluate import kl_per_token
from .evidence import eval_sets, get_pool
from .docretrieval import score_with


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--P", type=int, default=64)
    p.add_argument("--pool-seed", type=int, default=2000)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    out = a.out or os.path.join(ROOT, "runs", a.run, f"postprefix_P{a.P}.json")
    if os.path.exists(out):
        print("already done", out)
        return
    model, cfg = load_run(a.run)
    pool = get_pool(16384, 32, a.pool_seed)
    uq, usrc, _ = eval_sets(pool, a.pool_seed)["unseen"]
    empty = [np.zeros(0, np.int64)] * uq.n_docs
    logq, nll = score_with(model, cfg["arm"], uq, empty, usrc.c, a.P, cfg["tok_budget"])
    value = {
        "run": a.run,
        "P": a.P,
        "n_queries": int(uq.n_docs),
        "whole_query_kl": float(kl_per_token(uq, logq)[0]),
        "nll_after_prefix": float(nll),
    }
    tmp = out + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1)
    os.replace(tmp, out)
    print(json.dumps(value))


if __name__ == "__main__":
    main()
