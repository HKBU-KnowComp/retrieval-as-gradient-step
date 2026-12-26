"""Cluster-likelihood retrieval with online Bayesian averaging over evidence hypotheses.

The datastore is clustered once with spherical k-means on hashed n-gram features,
and each cluster gets a smoothed terminal n-gram LM. For a query prefix, the
top-K clusters by prefix likelihood each supply one evidence set (the cluster's
E documents nearest the prefix in n-gram space). The reader is run under every
set and under no evidence; its next-token distributions are mixed with weights
proportional to each hypothesis' likelihood of all *earlier* query tokens, so the
mixture uses only observed text.

Evaluation matches ``rerank.py``: identical query ids, refreshed retrieval at
P = 64, 128, 256, and NLL only on tokens after the prefix used for retrieval.
The reranker baseline is recomputed per query so that differences get paired
bootstrap confidence intervals.

    python -m npscale.clusterbma --out runs/clusterbma.json
    python -m npscale.clusterbma --smoke --out /tmp/clusterbma_smoke.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .datastore import NgramFeaturizer
from .diagnose import load_run
from .evidence import build_inputs, eval_sets, get_pool, micro_batches
from .keydistill import direct_search, ngram_features
from .rerank import atomic_dump_partial, candidate_reader_scores, rerank_top

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------- cluster LM
def terminal_sequence(doc, n_terminals):
    """Terminal tokens (ids 1..n_terminals) mapped to 0..n_terminals-1; specials dropped."""
    doc = np.asarray(doc)
    return doc[(doc >= 1) & (doc <= n_terminals)].astype(np.int64) - 1


def context_codes(seq, order, V):
    """Base-V code of every length-``order`` window (context followed by next token)."""
    seq = np.asarray(seq, dtype=np.int64)
    n = len(seq) - order + 1
    if n <= 0:
        return np.zeros(0, np.int64)
    code = np.zeros(n, np.int64)
    for j in range(order):
        code = code * V + seq[j:j + n]
    return code


class ClusterNgramLM:
    """Per-cluster add-``alpha`` n-gram LMs, mixed with equal weight over orders."""

    def __init__(self, seqs, assign, n_clusters, V, orders=(2, 4, 6, 8), alpha=0.5, device="cpu"):
        assign = np.asarray(assign, dtype=np.int64)
        if len(assign) != len(seqs):
            raise ValueError("one cluster assignment per sequence is required")
        self.V, self.orders, self.alpha = int(V), tuple(orders), float(alpha)
        self.n_clusters = int(n_clusters)
        self.tables = {}
        for o in self.orders:
            codes = [context_codes(s, o, self.V) for s in seqs]
            owner = np.repeat(assign, [len(c) for c in codes])
            flat = np.concatenate(codes) if codes else np.zeros(0, np.int64)
            counts = np.bincount(owner * self.V ** o + flat, minlength=self.n_clusters * self.V ** o)
            t = torch.as_tensor(counts.reshape(self.n_clusters, -1).astype(np.float32), device=device)
            self.tables[o] = (t, t.view(self.n_clusters, -1, self.V).sum(2))

    def loglik(self, seq):
        """log p(seq[max_order-1:] | cluster) for every cluster."""
        seq = np.asarray(seq, dtype=np.int64)
        probs = []
        for o, (t, ctx) in self.tables.items():
            codes = torch.as_tensor(context_codes(seq, o, self.V), device=t.device)
            probs.append((t[:, codes] + self.alpha) / (ctx[:, codes // self.V] + self.alpha * self.V))
        L = min(p.shape[1] for p in probs)
        if L == 0:
            return torch.zeros(self.n_clusters, device=probs[0].device)
        return torch.stack([p[:, p.shape[1] - L:] for p in probs]).mean(0).log().sum(1)


@torch.no_grad()
def spherical_kmeans(x, k, iters=15, seed=0, chunk=8192):
    """Assignments of unit-norm rows to k centroids by maximum inner product."""
    if not 0 < k <= len(x):
        raise ValueError("k must be in [1, len(x)]")
    g = torch.Generator(device=x.device).manual_seed(seed)
    xh = x.half()
    c = x[torch.randperm(len(x), generator=g, device=x.device)[:k]].float().clone()
    assign = None
    for _ in range(iters):
        ch = c.half()
        assign = torch.cat([(xh[s:s + chunk] @ ch.T).argmax(1) for s in range(0, len(x), chunk)])
        sums = torch.zeros_like(c).index_add_(0, assign, x.float())
        empty = sums.norm(dim=1) == 0
        c = torch.where(empty[:, None], c, F.normalize(sums, dim=1))
    return assign.cpu().numpy()


# ---------------------------------------------------------------------- averaging
def online_mixture_logprobs(lps, log_prior=None):
    """Bayesian mixture over hypotheses, causal in the sequence axis.

    ``lps`` is (H, n, T) per-position log-probabilities with NaN where a position
    is not a target. The weight of hypothesis h at position t is its prior times
    its likelihood of every target before t; position t itself never enters its
    own weight. Returns (n, T) mixture log-probabilities (NaN where masked).
    """
    H = np.asarray(lps, dtype=np.float64)
    if H.ndim != 3:
        raise ValueError("lps must be (H, n, T)")
    obs = np.nan_to_num(H, nan=0.0)
    logw = np.cumsum(obs, axis=2) - obs
    if log_prior is not None:
        logw = logw + np.asarray(log_prior, dtype=np.float64)[:, None, None]
    mix = np.logaddexp.reduce(logw + obs, axis=0) - np.logaddexp.reduce(logw, axis=0)
    return np.where(np.isnan(H[0]), np.nan, mix)


def fixed_share_logprobs(lps, alpha, log_prior=None):
    """Fixed-share mixture (Herbster and Warmuth): after every target the posterior is
    mixed with the prior, w <- (1 - alpha) posterior + alpha prior, so the mixture can
    switch hypotheses within a sequence. alpha = 0 equals ``online_mixture_logprobs``.
    Non-target (NaN) positions leave the weights unchanged.
    """
    H = np.asarray(lps, dtype=np.float64)
    if H.ndim != 3:
        raise ValueError("lps must be (H, n, T)")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    nh, n, T = H.shape
    prior = np.zeros(nh) if log_prior is None else np.asarray(log_prior, dtype=np.float64)
    prior = (prior - np.logaddexp.reduce(prior))[:, None]
    logw = np.repeat(prior, n, axis=1)
    out = np.full((n, T), np.nan)
    keep, share = (np.log1p(-alpha), np.log(alpha)) if alpha > 0 else (0.0, None)
    for t in range(T):
        valid = ~np.isnan(H[0, :, t])
        if not valid.any():
            continue
        obs = np.nan_to_num(H[:, :, t], nan=0.0)
        joint = logw + obs
        z = np.logaddexp.reduce(joint, axis=0)
        out[valid, t] = z[valid]
        post = joint - z
        if share is not None:
            post = np.logaddexp(keep + post, share + prior)
        logw = np.where(valid[None], post, logw)
    return out


def segment_sums(lp, start, end=None):
    """Per-query NLL sums and token counts on query targets [start, end), from (n, T) log-probs.

    Column t predicts query token t+1, matching ``rerank.score_segment``.
    """
    lp = np.asarray(lp, dtype=np.float64)
    pos = np.arange(lp.shape[1])[None, :]
    keep = ~np.isnan(lp) & (pos >= start - 1)
    if end is not None:
        keep &= pos < end - 1
    return -np.where(keep, lp, 0.0).sum(1), keep.sum(1)


def paired_bootstrap(a_sum, b_sum, ntok, n_boot=2000, seed=0):
    """Per-token NLL difference a - b with a 95% query-bootstrap interval."""
    a_sum, b_sum, ntok = (np.asarray(v, dtype=np.float64) for v in (a_sum, b_sum, ntok))
    diff = (a_sum.sum() - b_sum.sum()) / ntok.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ntok), size=(n_boot, len(ntok)))
    boot = (a_sum[idx].sum(1) - b_sum[idx].sum(1)) / ntok[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(diff), "ci95": [float(lo), float(hi)]}


# ---------------------------------------------------------------------- compute
def _flop_helpers():
    sys.path.insert(0, ROOT)
    from analysis.evidence_scaling import reader_inference
    return reader_inference


def bma_flops_per_segment(cfg, n_hypotheses, E, query_tokens, doc_tokens, n_clusters, P,
                          n_orders, cluster_size, ngram_dim=512):
    """Uncached reader passes for E0 plus each cluster hypothesis, cluster scoring, and doc selection."""
    reader_inference = _flop_helpers()
    with_ev = reader_inference(cfg, E, query_tokens, doc_tokens)["flops_uncached"]
    without = reader_inference(cfg, 0, query_tokens, doc_tokens)["flops_uncached"]
    scoring = 2.0 * n_clusters * P * n_orders
    select = 2.0 * ngram_dim * cluster_size * n_hypotheses
    return without + n_hypotheses * with_ev + scoring + select


def rerank_flops_per_segment(cfg, rr_cfg, E, R, query_tokens, doc_tokens, n_store, ngram_dim=512):
    """Matches analysis/evidence_scaling.py: n-gram search, R reranker passes, final reader."""
    reader_inference = _flop_helpers()
    final = reader_inference(cfg, E, query_tokens, doc_tokens)["flops_uncached"]
    rr = reader_inference(rr_cfg, 1, query_tokens, doc_tokens)["flops_uncached"]
    return 2.0 * ngram_dim * n_store + R * rr + final


# ---------------------------------------------------------------------- reader
@torch.no_grad()
def token_logprobs(model, arm, queries, active, evidence, store, tok_budget, device):
    """(n, T) log-probs at query target positions, NaN elsewhere; positions align across evidence."""
    k = len(evidence[0]) if len(evidence) else 0
    T = int(queries.lengths()[active].max()) if len(active) else 0
    out = np.full((len(active), T), np.nan, np.float32)
    model.eval()
    for s, e in micro_batches(len(active), k, tok_budget * 2):
        x, tm, neigh = build_inputs(arm, queries, active[s:e], evidence[s:e], store, device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x[:, :-1], neighbors=neigh)
        lp = -F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        lp = torch.where(tm, lp, torch.full_like(lp, float("nan"))).cpu().numpy()
        out[s:e, :lp.shape[1]] = lp
    return out


def cluster_hypotheses(lm, members, store_features, queries, active, query_features, P, E, K,
                       V, fill_seed=0):
    """Per rank k < K: one E-document evidence row per query from its k-th most likely cluster."""
    rows = [[] for _ in range(K)]
    for r, qi in enumerate(active):
        ll = lm.loglik(terminal_sequence(queries.doc(int(qi))[:P], V))
        best = ll.topk(min(K, len(ll))).indices.cpu().numpy()
        for rank in range(K):
            m = members[int(best[min(rank, len(best) - 1)])]
            sims = (store_features[torch.as_tensor(m, device=store_features.device)].float()
                    @ query_features[r].float()).cpu().numpy()
            top = m[np.argsort(-sims, kind="stable")[:E]]
            if len(top) < E:
                rng = np.random.default_rng([fill_seed, int(qi), rank])
                top = np.concatenate([top, rng.choice(len(store_features), E - len(top))])
            rows[rank].append(top.astype(np.int64))
    return rows


# ---------------------------------------------------------------------- main
def _parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--readers", nargs="+", default=["ev_setx_ctx_E4_1.3M", "ev_setx_mix_E1-8_ctx_1.3M"])
    p.add_argument("--reranker", default="ev_setx_E1_1.3M")
    p.add_argument("--R", type=int, default=256)
    p.add_argument("--n_clusters", type=int, nargs="+", default=[4096, 16512, 65536])
    p.add_argument("--top_k", type=int, nargs="+", default=[1, 3, 8, 16])
    p.add_argument("--E", type=int, default=4)
    p.add_argument("--P", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--orders", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--kmeans_iters", type=int, default=15)
    p.add_argument("--query_ids_from", default=os.path.join(ROOT, "runs", "rerank_full.json"))
    p.add_argument("--n_queries", type=int, default=512)
    p.add_argument("--K", type=int, default=16384)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--pool_seed", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "clusterbma.json"))
    p.add_argument("--smoke", action="store_true",
                   help="tiny pool and query set, one cluster count, no reranker")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if a.smoke:
        a.K, a.M, a.n_queries, a.n_clusters, a.top_k = 128, 8, 16, [64], [1, 2]
        a.query_ids_from, a.R, a.kmeans_iters, a.n_boot = "", 0, 3, 50
        a.readers = a.readers[:1]
    if a.P != sorted(set(a.P)) or min(a.P) < 2:
        p.error("P must be unique, increasing, and >= 2")
    a.top_k = sorted(set(a.top_k))
    return a


def main(argv=None):
    a = _parse(argv)
    if os.path.exists(a.out) and not a.overwrite:
        print("already done", a.out)
        return
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    pool = get_pool(a.K, a.M, a.pool_seed)
    V = int(pool.vocab)
    uq, usrc, _ = eval_sets(pool, a.pool_seed)["unseen"]
    ev = usrc.c
    if a.query_ids_from and os.path.exists(a.query_ids_from):
        query_ids = np.asarray(json.load(open(a.query_ids_from))["query_ids"], np.int64)
    else:
        query_ids = np.sort(rng.choice(uq.n_docs, min(a.n_queries, uq.n_docs), replace=False))
    store = ev.concat(pool)
    is_correct = lambda ids, q: np.concatenate([ev.gid, -np.ones(pool.n_docs, np.int64)])[ids] == uq.gid[q]
    ng = NgramFeaturizer(pad_id=pool.sp["pad"])
    store_f = torch.cat([ngram_features(ev, np.arange(ev.n_docs), ng, device=dev),
                         ngram_features(pool, np.arange(pool.n_docs), ng, device=dev)])
    seqs = ([terminal_sequence(ev.doc(i), V) for i in range(ev.n_docs)]
            + [terminal_sequence(pool.doc(i), V) for i in range(pool.n_docs)])
    doc_tokens = float(store.lengths().mean())
    Kmax = max(a.top_k)

    res = {"config": {k: v for k, v in vars(a).items() if k != "overwrite"},
           "query_ids": query_ids.tolist(), "n_store": int(store.n_docs), "clusterings": {},
           "readers": {}}
    segments = []
    for pi, P in enumerate(a.P):
        active = query_ids[uq.lengths()[query_ids] > P]
        end = a.P[pi + 1] if pi + 1 < len(a.P) else None
        segments.append((P, end, active, ngram_features(uq, active, ng, P=P, device=dev)))
    readers = {name: load_run(name, dev) for name in a.readers}

    def segment_sum_rows(per_seg):
        """Concatenate per-segment per-query sums into one paired vector."""
        return (np.concatenate([s for s, _ in per_seg]), np.concatenate([n for _, n in per_seg]))

    # Reranker baseline, per query.
    baseline = {}
    if a.R > 0:
        reranker, rr_cfg = load_run(a.reranker, dev)
        rerank_rows = []
        for P, end, active, qf in segments:
            first = direct_search(qf, store_f, min(a.R, store.n_docs)).cpu().numpy()
            scores = candidate_reader_scores(reranker, rr_cfg["arm"], uq, active, first, store, P,
                                             rr_cfg["tok_budget"])
            rerank_rows.append(rerank_top(first, scores, a.R, a.E))
        del reranker
        torch.cuda.empty_cache()
        for name, (model, cfg) in readers.items():
            per_seg, prec = [], []
            for (P, end, active, _), ids in zip(segments, rerank_rows):
                ev_rows = [r.astype(np.int64) for r in ids]
                lp = token_logprobs(model, cfg["arm"], uq, active, ev_rows, store, cfg["tok_budget"], dev)
                per_seg.append(segment_sums(lp, P, end))
                prec.append(float(np.mean([is_correct(r, q).mean() for r, q in zip(ev_rows, active)])))
            baseline[name] = segment_sum_rows(per_seg)
            s, n = baseline[name]
            res["readers"].setdefault(name, {})[f"rerank_R{a.R}"] = {
                "nll": float(s.sum() / n.sum()), "n_tokens": int(n.sum()),
                "precision_at_E": dict(zip(map(str, a.P), prec)),
                "segments": {str(P): float(ps[0].sum() / ps[1].sum()) for (P, *_), ps in zip(segments, per_seg)},
                "flops_per_query": sum(
                    len(act) / len(query_ids) * rerank_flops_per_segment(
                        cfg, rr_cfg, a.E, a.R, doc_tokens - 1, doc_tokens, store.n_docs)
                    for _, _, act, _ in segments),
            }
        atomic_dump_partial(res, a.out)

    for nc in a.n_clusters:
        assign = spherical_kmeans(store_f, nc, a.kmeans_iters, a.seed)
        members = [np.nonzero(assign == c)[0] for c in range(nc)]
        sizes = np.bincount(assign, minlength=nc)
        lm = ClusterNgramLM(seqs, assign, nc, V, a.orders, device=dev)
        hyps = [cluster_hypotheses(lm, members, store_f, uq, active, qf, P, a.E, Kmax, V, a.seed)
                for P, _, active, qf in segments]
        res["clusterings"][str(nc)] = {
            "mean_size": float(sizes.mean()), "max_size": int(sizes.max()), "empty": int((sizes == 0).sum()),
            "top1_precision_at_E": {
                str(P): float(np.mean([is_correct(r, q).mean() for r, q in zip(h[0], active)]))
                for (P, _, active, _), h in zip(segments, hyps)},
            "recall_at_k": {
                str(P): {str(k): float(np.mean([any(is_correct(h[j][i], q).any() for j in range(k))
                                                for i, q in enumerate(active)]))
                         for k in a.top_k}
                for (P, _, active, _), h in zip(segments, hyps)},
        }
        del lm
        torch.cuda.empty_cache()
        for name, (model, cfg) in readers.items():
            per_seg = {k: [] for k in a.top_k}
            per_seg["E0"], per_seg["top1_only"] = [], []
            for (P, end, active, _), h in zip(segments, hyps):
                empty = [np.zeros(0, np.int64)] * len(active)
                lps = [token_logprobs(model, cfg["arm"], uq, active, empty, store, cfg["tok_budget"], dev)]
                lps += [token_logprobs(model, cfg["arm"], uq, active, h[j], store, cfg["tok_budget"], dev)
                        for j in range(Kmax)]
                per_seg["E0"].append(segment_sums(lps[0], P, end))
                per_seg["top1_only"].append(segment_sums(lps[1], P, end))
                for k in a.top_k:
                    per_seg[k].append(segment_sums(online_mixture_logprobs(lps[:k + 1]), P, end))
            rres = res["readers"].setdefault(name, {})
            for key, rows in per_seg.items():
                s, n = segment_sum_rows(rows)
                label = f"c{nc}_" + (key if isinstance(key, str) else f"bma_top{key}")
                row = {"nll": float(s.sum() / n.sum()), "n_tokens": int(n.sum()),
                       "segments": {str(P): float(r[0].sum() / r[1].sum())
                                    for (P, *_), r in zip(segments, rows)}}
                if isinstance(key, int):
                    row["flops_per_query"] = sum(
                        len(act) / len(query_ids) * bma_flops_per_segment(
                            cfg, key, a.E, doc_tokens - 1, doc_tokens, nc, P, len(a.orders),
                            float(sizes.mean()))
                        for P, _, act, _ in segments)
                if name in baseline:
                    bs, bn = baseline[name]
                    assert np.array_equal(bn, n), "baseline and method must score identical tokens"
                    row[f"minus_rerank_R{a.R}"] = paired_bootstrap(s, bs, n, a.n_boot, a.seed)
                rres[label] = row
                print(name, label, json.dumps({k: v for k, v in row.items() if k != "segments"}), flush=True)
            atomic_dump_partial(res, a.out)
    os.replace(a.out + ".part", a.out)


if __name__ == "__main__":
    main()
