"""Inference-cost sweep for cluster Bayesian averaging against the parametric GPT ladder.

Varies the documents per hypothesis (E), the number of cluster hypotheses (K), and
whether retrieval is refreshed at every prefix in ``--P`` or done once at the first
prefix. Every configuration is scored on the same leak-free tokens (after the first
prefix) as the E=0 GPT baselines, with paired bootstrap intervals against each.
FLOPs are uncached, in the ``analysis/evidence_scaling.py`` convention.

    python -m npscale.clusterbma_cost --out runs/clusterbma_cost.json
"""
import argparse
import json
import os

import numpy as np
import torch

from .clusterbma import (ClusterNgramLM, ROOT, _flop_helpers, bma_flops_per_segment,
                         cluster_hypotheses, online_mixture_logprobs, paired_bootstrap,
                         segment_sums, spherical_kmeans, terminal_sequence, token_logprobs)
from .datastore import NgramFeaturizer
from .diagnose import load_run
from .evidence import eval_sets, get_pool
from .keydistill import ngram_features
from .rerank import atomic_dump_partial


def _parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--reader", default="ev_setx_ctx_E4_1.3M")
    p.add_argument("--baselines", nargs="+", default=["ev_prefix_E0_1.3M", "ev_prefix_E0_6M", "ev_prefix_E0_18M"])
    p.add_argument("--n_clusters", type=int, default=65536)
    p.add_argument("--E", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--top_k", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--P", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--orders", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--kmeans_iters", type=int, default=15)
    p.add_argument("--query_ids_from", default=os.path.join(ROOT, "runs", "rerank_full.json"))
    p.add_argument("--K", type=int, default=16384)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--pool_seed", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "clusterbma_cost.json"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    a.top_k, a.E = sorted(set(a.top_k)), sorted(set(a.E))
    if a.P != sorted(set(a.P)) or min(a.P) < 2:
        p.error("P must be unique, increasing, and >= 2")
    return a


def main(argv=None):
    a = _parse(argv)
    if os.path.exists(a.out) and not a.overwrite:
        print("already done", a.out)
        return
    dev = "cuda"
    torch.manual_seed(a.seed)
    reader_inference = _flop_helpers()
    pool = get_pool(a.K, a.M, a.pool_seed)
    V = int(pool.vocab)
    uq, usrc, _ = eval_sets(pool, a.pool_seed)["unseen"]
    ev = usrc.c
    query_ids = np.asarray(json.load(open(a.query_ids_from))["query_ids"], np.int64)
    store = ev.concat(pool)
    ng = NgramFeaturizer(pad_id=pool.sp["pad"])
    store_f = torch.cat([ngram_features(ev, np.arange(ev.n_docs), ng, device=dev),
                         ngram_features(pool, np.arange(pool.n_docs), ng, device=dev)])
    seqs = ([terminal_sequence(ev.doc(i), V) for i in range(ev.n_docs)]
            + [terminal_sequence(pool.doc(i), V) for i in range(pool.n_docs)])
    doc_tokens = float(store.lengths().mean())
    Kmax = max(a.top_k)

    segments = []
    for pi, P in enumerate(a.P):
        active = query_ids[uq.lengths()[query_ids] > P]
        end = a.P[pi + 1] if pi + 1 < len(a.P) else None
        segments.append((P, end, active, ngram_features(uq, active, ng, P=P, device=dev)))
    P0, _, active0, qf0 = segments[0]
    weight = {P: len(act) / len(query_ids) for P, _, act, _ in segments}

    assign = spherical_kmeans(store_f, a.n_clusters, a.kmeans_iters, a.seed)
    members = [np.nonzero(assign == c)[0] for c in range(a.n_clusters)]
    mean_size = float(np.bincount(assign, minlength=a.n_clusters).mean())
    lm = ClusterNgramLM(seqs, assign, a.n_clusters, V, a.orders, device=dev)
    Emax = max(a.E)
    hyps = {P: cluster_hypotheses(lm, members, store_f, uq, act, qf, P, Emax, Kmax, V, a.seed)
            for P, _, act, qf in segments}
    del lm
    torch.cuda.empty_cache()

    res = {"config": {k: v for k, v in vars(a).items() if k != "overwrite"},
           "query_ids": query_ids.tolist(), "baselines": {}, "configs": {}}

    def pooled(rows):
        return np.concatenate([s for s, _ in rows]), np.concatenate([n for _, n in rows])

    # Baselines are scored on exactly the refreshed-segment tokens (all tokens after P0).
    base = {}
    for name in a.baselines:
        model, cfg = load_run(name, dev)
        lp = token_logprobs(model, cfg["arm"], uq, active0, [np.zeros(0, np.int64)] * len(active0), store,
                            cfg["tok_budget"], dev)
        rows = []
        for P, end, act, _ in segments:
            keep = np.isin(active0, act)
            rows.append(segment_sums(lp[keep], P, end))
        base[name] = pooled(rows)
        s, n = base[name]
        flops = reader_inference(cfg, 0, doc_tokens - 1, doc_tokens)["flops_uncached"]
        res["baselines"][name] = {"nll": float(s.sum() / n.sum()), "n_tokens": int(n.sum()),
                                  "flops_per_query": flops}
        print(name, json.dumps(res["baselines"][name]), flush=True)
        del model
        torch.cuda.empty_cache()

    model, cfg = load_run(a.reader, dev)
    for E in a.E:
        # Refreshed: new hypotheses at every prefix. Fixed: hypotheses from P0 score every later token.
        lps_ref = {}
        for P, end, act, _ in segments:
            empty = [np.zeros(0, np.int64)] * len(act)
            lps_ref[P] = [token_logprobs(model, cfg["arm"], uq, act, empty, store, cfg["tok_budget"], dev)]
            lps_ref[P] += [token_logprobs(model, cfg["arm"], uq, act, [r[:E] for r in hyps[P][j]], store,
                                          cfg["tok_budget"], dev) for j in range(Kmax)]
        lps_fixed = lps_ref[P0]
        for k in a.top_k:
            for mode in ("refreshed", "fixed"):
                rows = []
                for P, end, act, _ in segments:
                    if mode == "refreshed":
                        mix = online_mixture_logprobs(lps_ref[P][:k + 1])
                        rows.append(segment_sums(mix, P, end))
                    else:
                        keep = np.isin(active0, act)
                        mix = online_mixture_logprobs([lp[keep] for lp in lps_fixed[:k + 1]])
                        rows.append(segment_sums(mix, P, end))
                s, n = pooled(rows)
                if mode == "refreshed":
                    flops = sum(weight[P] * bma_flops_per_segment(cfg, k, E, doc_tokens - 1, doc_tokens,
                                                                  a.n_clusters, P, len(a.orders), mean_size)
                                for P, *_ in segments)
                else:
                    flops = weight[P0] * bma_flops_per_segment(cfg, k, E, doc_tokens - 1, doc_tokens,
                                                               a.n_clusters, P0, len(a.orders), mean_size)
                row = {"E": E, "top_k": k, "mode": mode, "nll": float(s.sum() / n.sum()),
                       "n_tokens": int(n.sum()), "flops_per_query": flops,
                       "segments": {str(P): float(r[0].sum() / r[1].sum()) for (P, *_), r in zip(segments, rows)}}
                for name, (bs, bn) in base.items():
                    assert np.array_equal(bn, n), "baseline and method must score identical tokens"
                    row[f"minus_{name}"] = paired_bootstrap(s, bs, n, a.n_boot, a.seed)
                label = f"{mode}_E{E}_top{k}"
                res["configs"][label] = row
                print(label, json.dumps({kk: v for kk, v in row.items() if kk != "segments"}), flush=True)
        atomic_dump_partial(res, a.out)
    os.replace(a.out + ".part", a.out)


if __name__ == "__main__":
    main()
