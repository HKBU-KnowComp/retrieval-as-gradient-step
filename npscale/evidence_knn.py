"""Token-level kNN-LM baseline on the evidence experiment's large grammar pool.

The store starts with all evidence documents of the unseen evaluation grammars, then fills the
remaining token budget from the 16,384-grammar training pool. Queries are never in the store.
"""
import argparse
import json
import os

import numpy as np
import torch

from .diagnose import load_run
from .evaluate import kl_per_token
from .evidence import eval_sets, get_pool
from .knnlm import KNNLM


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write(path, value):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="E=0 evidence run used as the frozen base LM")
    p.add_argument("--max-store-tokens", type=int, default=30_000_000)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--temps", type=float, nargs="+", default=[0.3, 1.0, 3.0, 10.0])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75])
    p.add_argument("--n-eval", type=int, default=512)
    p.add_argument("--pool-seed", type=int, default=2000)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    out = a.out or os.path.join(ROOT, "runs", a.run, "knn_evidence.json")
    if os.path.exists(out):
        print("already done", out)
        return

    model, _ = load_run(a.run)
    pool = get_pool(16384, 32, a.pool_seed)
    uq, usrc, _ = eval_sets(pool, a.pool_seed)["unseen"]
    # Keep all unseen-grammar evidence before filling the bounded store with training-pool text.
    store = usrc.c.concat(pool)
    knn = KNNLM(model, store, k=a.k, max_tokens=a.max_store_tokens)
    ids = np.arange(min(a.n_eval, uq.n_docs))
    scored = knn.score_docs(uq, ids, lams=a.lambdas, temps=a.temps)
    res = {
        "run": a.run,
        "n_eval": int(len(ids)),
        "store_tokens": int(len(knn.keys)),
        "store_bytes": int(knn.key_bytes()),
        "k": a.k,
        "scores": {},
    }
    best = None
    for temp, (rows, stats) in scored.items():
        tr = {}
        for lam, logq in rows.items():
            kl, entropy = kl_per_token(uq, logq, ids)
            nll = float(-np.sum(logq) / sum(len(uq.doc(int(i))) - 1 for i in ids))
            tr[str(lam)] = {"kl": float(kl), "nll": nll}
            candidate = (float(kl), float(temp), float(lam))
            if best is None or candidate < best:
                best = candidate
        res["scores"][str(temp)] = {"lambdas": tr, **stats}
        _write(out + ".part", res)
    res["true_entropy"] = float(entropy)
    res["best"] = {"kl": best[0], "temp": best[1], "lambda": best[2]}
    _write(out, res)
    if os.path.exists(out + ".part"):
        os.remove(out + ".part")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
