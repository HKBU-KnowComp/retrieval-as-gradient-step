"""Two evaluation-only tests of the retrieval bottleneck (no training).

ceiling  Bayes-optimal retrieval: exact posterior over candidate grammars given the query's first n tokens
         (prefix probabilities from the inside algorithm). Candidates = the 128 unseen test grammars plus
         G_d pool grammars, matching the 0 / 65k / 524k-document distractor datastores (32 docs per
         grammar). Reported next to n-gram document retrieval with the same n. By Fano, no retriever can
         beat the Bayes top-1 accuracy at identifying the grammar from n tokens.
mix      Is a wrong evidence document useless or misleading? The reader gets E=16 documents of which c
         are from the query's grammar and 16-c are wrong (random other-grammar documents, or n-gram
         look-alikes from other grammars), against c correct documents alone. Metric: NLL on query
         tokens after position P (the n-gram look-alikes were chosen by similarity to the first P tokens).

    python -m npscale.theory ceiling
    python -m npscale.theory mix --models ev_setx_E4_1.3M ev_setx_E1-16_1.3M ev_setx_ret_E4_1.3M
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from .datastore import NgramFeaturizer
from .diagnose import load_run
from .docretrieval import padded, score_with, topk
from .evidence import get_pool, eval_sets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prefix_query_ids(corpus, ids, n):
    """Queries with n real grammar tokens after BOS (so the prefix cannot include EOS)."""
    ids = np.asarray(ids, dtype=np.int64)
    return ids[corpus.lengths()[ids] >= n + 2]


def ceiling(a):
    pool = get_pool(16384, 32, 2000)
    uq, usrc, _ = eval_sets(pool, 2000)["unseen"]
    ev = usrc.c
    rng = np.random.default_rng(0)
    G_unseen = len(uq.grammars)
    pool_g = rng.permutation(len(pool.grammars))
    n_max_d = max(a.distract_grammars)
    all_qi = np.sort(np.random.default_rng(1).choice(uq.n_docs, min(a.n_queries, uq.n_docs), replace=False))
    res = {"n_queries": len(all_qi), "n_queries_by_length": {}, "lengths": a.lengths,
           "distract_grammars": a.distract_grammars, "bayes": {}, "ngram": {}}
    ng = NgramFeaturizer(pad_id=pool.sp["pad"])
    cand = list(uq.grammars) + [pool.grammars[g] for g in pool_g[:n_max_d]]
    for n in a.lengths:
        qi = prefix_query_ids(uq, all_qi, n)
        if not len(qi):
            print(f"n={n}: no queries contain {n} tokens after BOS; skipping", flush=True)
            continue
        res["n_queries_by_length"][n] = len(qi)
        prefixes = [list(uq.doc(int(i))[1:1 + n]) for i in qi]               # drop BOS
        t0 = time.time()
        # log p_g(prefix) for every candidate grammar: (n_queries, G_unseen + n_max_d)
        cols = []
        for j, g in enumerate(cand):
            cols.append(g.prefix_logprob(prefixes, batch_size=512 if n <= 128 else 128))
            if (j + 1) % 1024 == 0:
                print(f"n={n}: {j + 1}/{len(cand)} grammars, {time.time() - t0:.0f}s", flush=True)
        L = np.stack(cols, axis=1)
        print(f"n={n}: {len(cand)} grammars in {time.time() - t0:.0f}s", flush=True)
        true = uq.gid[qi]
        out = {}
        for d in a.distract_grammars:
            Ld = L[:, :G_unseen + d]
            post = Ld - np.logaddexp.reduce(Ld, axis=1, keepdims=True)
            top1 = (Ld.argmax(1) == true).mean()
            out[d] = {"top1": float(top1),
                      "mean_log_post_true": float(post[np.arange(len(true)), true].mean()),
                      "mean_post_true": float(np.exp(post[np.arange(len(true)), true]).mean()),
                      "log_n_candidates": float(np.log(G_unseen + d))}
        res["bayes"][n] = out
        # n-gram document retrieval with the same prefix length: store = unseen evidence + 32 docs per
        # distractor grammar (all pool docs of the chosen grammars)
        q = ng(padded(uq, qi, n + 1)).half()
        ek = ng(padded(ev, np.arange(ev.n_docs))).half()
        outn = {}
        for d in a.distract_grammars:
            docs = np.nonzero(np.isin(pool.gid, pool_g[:d]))[0]
            pk = torch.cat([ng(padded(pool, docs[s:s + 4096])).half() for s in range(0, len(docs), 4096)]) \
                if d else ek[:0]
            label = np.concatenate([ev.gid, -np.ones(len(docs), np.int64)])
            idx = topk(q, torch.cat([ek, pk]), 16)
            hit = label[idx] == true[:, None]
            outn[d] = {E: float(hit[:, :E].mean()) for E in (1, 4, 16)}
        res["ngram"][n] = outn
        print(n, json.dumps({"bayes": out, "ngram": outn}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


def mix(a):
    pool = get_pool(16384, 32, 2000)
    uq, usrc, _ = eval_sets(pool, 2000)["unseen"]
    ev = usrc.c
    store = ev.concat(pool)                       # ids < ev.n_docs: unseen evidence; >= : pool docs
    off = ev.n_docs
    n = uq.n_docs
    ng = NgramFeaturizer(pad_id=pool.sp["pad"])
    q = ng(padded(uq, np.arange(n), a.P)).half()
    pk = torch.cat([ng(padded(pool, np.arange(s, min(s + 4096, pool.n_docs)))).half()
                    for s in range(0, pool.n_docs, 4096)])
    lookalike = topk(q, pk, a.E) + off           # pool grammars are never the query's grammar
    rng = np.random.default_rng(3)
    rand_wrong = rng.integers(0, pool.n_docs, (n, a.E)) + off
    correct = np.stack([usrc.pick(int(g), a.E, np.random.default_rng([7, i])) for i, g in enumerate(uq.gid)])
    res = {"P": a.P, "E": a.E, "models": {}}
    for m in a.models:
        model, cfg = load_run(m)
        arm, tb = cfg["arm"], cfg["tok_budget"]
        out = {}
        _, out["none"] = score_with(model, arm, uq, [np.zeros(0, np.int64)] * n, store, a.P, tb)
        for c in a.counts:
            if c:
                _, out[f"correct{c}"] = score_with(model, arm, uq, list(correct[:, :c]), store, a.P, tb)
            if c < a.E:
                for name, wrong in [("random", rand_wrong), ("lookalike", lookalike)]:
                    ev_l = [np.concatenate([correct[i, :c], wrong[i, :a.E - c]]) for i in range(n)]
                    _, out[f"correct{c}+{name}{a.E - c}"] = score_with(model, arm, uq, ev_l, store, a.P, tb)
        res["models"][m] = out
        print(m, json.dumps({k: round(v, 4) for k, v in out.items()}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["ceiling", "mix"])
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 128])
    p.add_argument("--n_queries", type=int, default=128)
    p.add_argument("--distract_grammars", type=int, nargs="+", default=[0, 2048, 16384])
    p.add_argument("--models", nargs="+", default=["ev_setx_E4_1.3M", "ev_setx_E1-16_1.3M", "ev_setx_ret_E4_1.3M"])
    p.add_argument("--counts", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16])
    p.add_argument("--E", type=int, default=16)
    p.add_argument("--P", type=int, default=64)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    a.out = a.out or os.path.join(ROOT, "runs", f"theory_{a.what}.json")
    torch.manual_seed(0)
    (ceiling if a.what == "ceiling" else mix)(a)


if __name__ == "__main__":
    main()
