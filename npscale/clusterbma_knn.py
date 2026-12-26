"""Cluster-likelihood evidence averaging plus token-level kNN-LM hypotheses, on synthetic CFGs.

Hypotheses for every query segment (refreshed retrieval at P = 64, 128, 256, as in
``clusterbma``): the reader without evidence, the reader with each of the top-K cluster
evidence sets, and (1 - lam) p_reader + lam p_kNN for several lam. kNN keys are final
hidden states of a frozen E=0 GPT; the kNN store holds the unseen-grammar evidence, the
evaluation queries and pool text up to a token budget. Two conditions differ only in the
kNN search:

    heldout    each query's own document is excluded from the kNN search
    memorized  it is not, so the query text is retrievable token by token

The document store and cluster retrieval are the same in both conditions.

    python -m npscale.clusterbma_knn --out runs/clusterbma_knn.json --save_lps runs/clusterbma_knn_lps.npz
"""
import argparse
import json
import os

import numpy as np
import torch

from .clusterbma import (ClusterNgramLM, cluster_hypotheses, paired_bootstrap, segment_sums,
                         spherical_kmeans, terminal_sequence, token_logprobs)
from .datastore import NgramFeaturizer
from .diagnose import load_run
from .evidence import build_inputs, eval_sets, get_pool
from .keydistill import ngram_features
from .knnlm import KNNLM
from .mixvariants import variants

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class IVFSearch:
    """FAISS inverted-file index (flat lists, squared L2) over a KNNLM's keys, on the CPU."""

    def __init__(self, knn, n_lists, nprobe, n_train=1_000_000, seed=0):
        import faiss
        keys = knn.keys.float().cpu().numpy()
        d = keys.shape[1]
        self.index = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, n_lists, faiss.METRIC_L2)
        rng = np.random.default_rng(seed)
        self.index.train(keys[rng.choice(len(keys), min(n_train, len(keys)), replace=False)])
        self.index.add(keys)
        self.index.nprobe = nprobe
        self.list_sizes = np.array([self.index.invlists.list_size(i) for i in range(n_lists)])

    def flops_per_query(self):
        """Coarse search over the centroids plus a scan of the probed lists (mean list size)."""
        d, n_lists = self.index.d, self.index.nlist
        return 2.0 * d * (n_lists + self.index.nprobe * self.list_sizes.mean())

    def __call__(self, q, k):
        D, I = self.index.search(q.float().cpu().numpy(), k)
        dev = q.device
        D = torch.as_tensor(D, device=dev)
        I = torch.as_tensor(I, device=dev).long()
        return D.masked_fill(I < 0, float("inf")), I.clamp(min=0)


@torch.no_grad()
def knn_target_probs(knn, key_model, queries, ids, width, exclude_rows, temps, bs=32, device="cuda",
                     search=None):
    """{temp: (len(ids), width)} kNN probability of each next query token, NaN off target positions.
    ``exclude_rows`` gives the kNN-store document to exclude per query, or None. ``search`` replaces
    the exact search with an approximate one (called on projected keys)."""
    out = {t: np.full((len(ids), width), np.nan, np.float32) for t in temps}
    for s in range(0, len(ids), bs):
        b = ids[s:s + bs]
        x, tm, _ = build_inputs("prefix", queries, b, [np.zeros(0, np.int64)] * len(b), queries, device)
        with torch.autocast("cuda", dtype=torch.float16):
            _, h = key_model(x[:, :-1], return_hidden=True)
        extra = 0 if exclude_rows is None else int(tm.sum(1).max()) + 1
        if search is None:
            dist, idx = knn.search(h[tm], extra=extra)
        else:
            dist, idx = search(knn._key(h[tm]), knn.k + extra)
        if exclude_rows is not None:
            rows = torch.as_tensor(exclude_rows[s:s + len(b)], device=device)
            own = knn.docs[idx] == rows[:, None].expand_as(tm)[tm][:, None]
            dist, o = dist.masked_fill(own, float("inf")).topk(knn.k, dim=1, largest=False)
            idx = idx.gather(1, o)
        y = x[:, 1:][tm][:, None]
        for t in temps:
            full = torch.full(tm.shape, float("nan"), device=device)
            full[tm] = knn.aggregate(dist, idx, temp=t).gather(1, y).squeeze(1)
            out[t][s:s + len(b), :full.shape[1]] = full.cpu().numpy()
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--reader", default="ev_setx_ctx_E4_1.3M")
    p.add_argument("--key_run", default="ev_prefix_E0_1.3M")
    p.add_argument("--n_clusters", type=int, default=65536)
    p.add_argument("--top_k", type=int, default=16)
    p.add_argument("--E", type=int, default=4)
    p.add_argument("--P", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--orders", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--kmeans_iters", type=int, default=15)
    p.add_argument("--lams", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.9])
    p.add_argument("--knn_k", type=int, default=32)
    p.add_argument("--knn_temps", type=float, nargs="+", default=[1.0],
                   help="every (temp, lam) pair becomes one kNN hypothesis")
    p.add_argument("--max_store_tokens", type=int, default=30_000_000)
    p.add_argument("--ivf_lists", type=int, default=0, help="also score an IVF index with this many lists")
    p.add_argument("--nprobe", type=int, nargs="+", default=[8, 32])
    p.add_argument("--skip_exact", action="store_true", help="only the IVF conditions")
    p.add_argument("--query_ids_from", default=os.path.join(ROOT, "runs", "rerank_full.json"))
    p.add_argument("--K", type=int, default=16384)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--pool_seed", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--save_lps", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true", help="tiny pool, 16 queries, 64 clusters")
    a = p.parse_args(argv)
    if a.smoke:
        a.K, a.M, a.n_clusters, a.top_k, a.kmeans_iters = 128, 8, 64, 2, 3
        a.query_ids_from, a.max_store_tokens, a.n_boot = "", 200_000, 50
    if os.path.exists(a.out):
        print("already done", a.out)
        return
    dev = "cuda"
    torch.manual_seed(a.seed)
    pool = get_pool(a.K, a.M, a.pool_seed)
    V = int(pool.vocab)
    uq, usrc, _ = eval_sets(pool, a.pool_seed)["unseen"]
    ev = usrc.c
    if a.query_ids_from:
        query_ids = np.asarray(json.load(open(a.query_ids_from))["query_ids"], np.int64)
    else:
        query_ids = np.sort(np.random.default_rng(a.seed).choice(uq.n_docs, 16, replace=False))
    row_of = {int(q): r for r, q in enumerate(query_ids)}
    store = ev.concat(pool)
    ng = NgramFeaturizer(pad_id=pool.sp["pad"])
    store_f = torch.cat([ngram_features(ev, np.arange(ev.n_docs), ng, device=dev),
                         ngram_features(pool, np.arange(pool.n_docs), ng, device=dev)])
    seqs = ([terminal_sequence(ev.doc(i), V) for i in range(ev.n_docs)]
            + [terminal_sequence(pool.doc(i), V) for i in range(pool.n_docs)])
    segments = []
    for pi, P in enumerate(a.P):
        active = query_ids[uq.lengths()[query_ids] > P]
        end = a.P[pi + 1] if pi + 1 < len(a.P) else None
        segments.append((P, end, active, ngram_features(uq, active, ng, P=P, device=dev)))

    assign = spherical_kmeans(store_f, a.n_clusters, a.kmeans_iters, a.seed)
    members = [np.nonzero(assign == c)[0] for c in range(a.n_clusters)]
    lm = ClusterNgramLM(seqs, assign, a.n_clusters, V, a.orders, device=dev)
    hyps = [cluster_hypotheses(lm, members, store_f, uq, active, qf, P, a.E, a.top_k, V, a.seed)
            for P, _, active, qf in segments]
    del lm, store_f
    torch.cuda.empty_cache()

    model, cfg = load_run(a.reader, dev)
    reader = []
    for (P, end, active, _), h in zip(segments, hyps):
        empty = [np.zeros(0, np.int64)] * len(active)
        lps = [token_logprobs(model, cfg["arm"], uq, active, empty, store, cfg["tok_budget"], dev)]
        lps += [token_logprobs(model, cfg["arm"], uq, active, h[j], store, cfg["tok_budget"], dev)
                for j in range(a.top_k)]
        reader.append(lps)
        print("reader segment", P, flush=True)
    del model
    torch.cuda.empty_cache()

    key_model, key_cfg = load_run(a.key_run, dev)
    if key_cfg.get("arm") != "prefix" or int(key_cfg.get("E", -1)) != 0:
        raise ValueError("--key_run must be an E=0 prefix checkpoint")
    key_model.eval().requires_grad_(False)
    qsub = uq.subset(query_ids)
    fill = int(np.searchsorted(np.cumsum(store.lengths() - 1), a.max_store_tokens, side="right")) + 1
    kcorpus = qsub.concat(store.subset(np.arange(min(fill, store.n_docs))))
    knn = KNNLM(key_model, kcorpus, k=a.knn_k, max_tokens=a.max_store_tokens, device=dev)
    width = max(r[0].shape[1] for r in reader)
    rows = np.arange(len(query_ids))
    pk, search_flops = {}, {}
    if not a.skip_exact:
        pk["heldout"] = knn_target_probs(knn, key_model, qsub, rows, width, rows, a.knn_temps, device=dev)
        pk["memorized"] = knn_target_probs(knn, key_model, qsub, rows, width, None, a.knn_temps, device=dev)
        search_flops["exact"] = 2.0 * knn.keys.shape[1] * len(knn.keys)
    if a.ivf_lists:
        ivf = IVFSearch(knn, a.ivf_lists, a.nprobe[0], seed=a.seed)
        for npb in a.nprobe:
            ivf.index.nprobe = npb
            search_flops[f"ivf{npb}"] = ivf.flops_per_query()
            for cond, ex in (("heldout", rows), ("memorized", None)):
                pk[f"{cond}_ivf{npb}"] = knn_target_probs(knn, key_model, qsub, rows, width, ex, a.knn_temps,
                                                          device=dev, search=ivf)
            print("ivf done", npb, flush=True)
        del ivf
    knn_tokens, key_dim = int(len(knn.keys)), int(knn.keys.shape[1])
    del knn
    torch.cuda.empty_cache()
    print("knn done", knn_tokens, flush=True)

    res = {"config": vars(a), "knn_store_tokens": knn_tokens, "knn_key_dim": key_dim,
           "knn_search_flops_per_token": search_flops, "conditions": {}}
    saved = {}
    for cond, probs in pk.items():
        sums = {}
        for si, ((P, end, active, _), lps) in enumerate(zip(segments, reader)):
            base, docs = lps[0], lps[1:]
            T = base.shape[1]
            sel = [row_of[int(q)] for q in active]
            pairs = [(t, lam) for t in a.knn_temps for lam in a.lams]
            knn_h = [np.log((1 - lam) * np.exp(base) + lam * probs[t][sel, :T] + 1e-30).astype(np.float32)
                     for t, lam in pairs]
            knn_h = [np.where(np.isnan(base), np.nan, k) for k in knn_h]
            pos = np.arange(T)[None]
            keep = ~np.isnan(base) & (pos >= P - 1)
            if end is not None:
                keep &= pos < end - 1
            if a.save_lps:
                saved[f"{cond}__P{P}__base"] = base
                saved[f"{cond}__P{P}__docs"] = np.stack(docs)
                saved[f"{cond}__P{P}__knn"] = np.stack(knn_h)
            for name, lp in variants(base, docs, knn_h, keep).items():
                sums.setdefault(name, []).append(segment_sums(lp, P, end))
            for (t, lam), k in zip(pairs, knn_h):
                label = f"knn_fixed_{lam}" if len(a.knn_temps) == 1 else f"knn_fixed_t{t}_{lam}"
                sums.setdefault(label, []).append(segment_sums(k, P, end))
        tot = {k: (np.concatenate([s for s, _ in v]), np.concatenate([n for _, n in v])) for k, v in sums.items()}
        n = tot["none"][1]
        row = {"nll": {k: float(s.sum() / n.sum()) for k, (s, _) in tot.items()}, "n_tokens": int(n.sum()),
               "minus_docs": {k: paired_bootstrap(s, tot["docs"][0], n, a.n_boot, a.seed)
                              for k, (s, _) in tot.items() if k != "docs"},
               "minus_knn": {k: paired_bootstrap(s, tot["knn"][0], n, a.n_boot, a.seed)
                             for k, (s, _) in tot.items() if k != "knn"}}
        res["conditions"][cond] = row
        print(cond, json.dumps(row["nll"]), flush=True)
    if a.save_lps:
        np.savez(a.save_lps, **saved)
    tmp = a.out + ".part"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
