"""Evaluation-only document retrieval improvements for the oracle-evidence readers.

Methods:
  ngram     retrieve directly with a hashed n-gram query
  rerank    rerank the top-R n-gram documents by log p(query prefix | one document)
  expand    average the query feature with its first-pass top-m document features and retrieve again

Retrieval is refreshed at each P.  The segment beginning at P is the only part scored with that
retrieval result, so no target token used in the metric was visible to the retriever.

    python -m npscale.rerank
    python -m npscale.rerank --n_queries 4 --n_distract 0 --P 64 --methods ngram --models ""
"""
import argparse
import contextlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .datastore import NgramFeaturizer
from .diagnose import load_run
from .docretrieval import padded, topk
from .evidence import build_inputs, eval_sets, get_pool, micro_batches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def atomic_dump_partial(obj, out):
    """Atomically replace OUT.part; OUT itself remains the completed-run marker."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    part = out + ".part"
    tmp = part + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, part)


def expanded_query_features(query, keys, first, m):
    """Unit-normalized mean of each query and its first-pass top-m document features."""
    if m < 1:
        raise ValueError("query expansion requires m >= 1")
    ids = torch.as_tensor(first[:, :m], device=keys.device)
    return F.normalize(query.float() + keys[ids].float().sum(1), dim=1).half()


def rerank_top(candidate_ids, scores, R, k):
    """Top k candidate ids after reader-score reranking of the first R candidates."""
    if R > candidate_ids.shape[1] or R > scores.shape[1]:
        raise ValueError("R exceeds the scored candidate count")
    order = np.argsort(-scores[:, :R], axis=1, kind="stable")[:, :k]
    return np.take_along_axis(candidate_ids[:, :R], order, axis=1)


def precision_at(ids, labels, true, ks):
    hit = labels[ids] == true[:, None]
    return {str(k): float(hit[:, :k].mean()) for k in ks if k <= ids.shape[1]}


@torch.no_grad()
def ngram_features(corpus, ids, ngram, P=None, bs=4096):
    out = []
    for s in range(0, len(ids), bs):
        out.append(ngram(padded(corpus, ids[s:s + bs], P)).half())
    return torch.cat(out)


@torch.no_grad()
def candidate_reader_scores(model, arm, queries, query_ids, candidates, store, P, tok_budget):
    """log p(query[:P] | evidence={candidate}) for every (query, candidate) pair."""
    n, R = candidates.shape
    qflat = np.repeat(np.asarray(query_ids), R)
    cflat = candidates.reshape(-1)
    score = np.empty(len(qflat), np.float64)
    model.eval()
    for s, e in micro_batches(len(qflat), 1, tok_budget * 2):
        q = qflat[s:e]
        ev = [np.asarray([j], dtype=np.int64) for j in cflat[s:e]]
        x, tm, neigh = build_inputs(arm, queries, q, ev, store, "cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x[:, :-1], neighbors=neigh)
        lp = -F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        qpos = tm.cumsum(1) - 1
        prefix = tm & (qpos < P - 1)
        score[s:e] = (lp * prefix).sum(1).cpu().numpy()
    return score.reshape(n, R)


@torch.no_grad()
def score_segment(model, arm, queries, query_ids, evidence, store, start, end, tok_budget, device=None):
    """Reader NLL on query targets x[start:end], using evidence retrieved from x[:start]."""
    total, count = 0.0, 0
    E = len(evidence[0]) if len(evidence) else 0
    device = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    for s, e in micro_batches(len(query_ids), E, tok_budget * 2):
        q = np.asarray(query_ids[s:e])
        x, tm, neigh = build_inputs(arm, queries, q, evidence[s:e], store, device)
        amp = (torch.autocast("cuda", dtype=torch.float16)
               if device.type == "cuda" else contextlib.nullcontext())
        with amp:
            logits = model(x[:, :-1], neighbors=neigh)
        nll = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        qpos = tm.cumsum(1) - 1
        keep = tm & (qpos >= start - 1)
        if end is not None:
            keep &= qpos < end - 1
        total += (nll * keep).sum().item()
        count += int(keep.sum())
    return total / count if count else float("nan"), count


def bayes_top1(path, P, n_distract):
    if not path or not os.path.exists(path):
        return None
    data = json.load(open(path))
    d = n_distract // 32
    row = data.get("bayes", {}).get(str(P), {}).get(str(d))
    return None if row is None else row.get("top1")


def _config(a):
    return {k: v for k, v in vars(a).items() if k not in ("overwrite",)}


def _method_complete(row, reader_names):
    return ("precision" in row
            and all(name in row.get("models", {}) for name in reader_names))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--reranker", default="ev_setx_E1_1.3M")
    p.add_argument("--models", nargs="*", default=["ev_setx_E4_1.3M", "ev_setx_ret_E4_1.3M"],
                   help="readers used for leak-free segment NLL; pass no values to skip NLL")
    p.add_argument("--methods", nargs="+", choices=["ngram", "rerank", "expand"],
                   default=["ngram", "rerank", "expand"])
    p.add_argument("--R", type=int, nargs="+", default=[64, 256])
    p.add_argument("--P", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--E", type=int, default=4, help="evidence count used for reader NLL")
    p.add_argument("--precision_E", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--expand_m", type=int, default=4)
    p.add_argument("--n_distract", type=int, nargs="+", default=[0, 65536, 524288])
    p.add_argument("--n_queries", type=int, default=512)
    p.add_argument("--feature_bs", type=int, default=4096)
    p.add_argument("--K", type=int, default=16384)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--pool_seed", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ceiling", default=os.path.join(ROOT, "runs", "theory_ceiling.json"))
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "rerank.json"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)

    if min(a.P) < 2 or min(a.R) < 1 or a.E < 1:
        p.error("P must be >= 2 and R/E must be positive")
    if a.P != sorted(set(a.P)):
        p.error("P must be unique and increasing")
    if max(a.n_distract) > a.K * a.M:
        p.error("n_distract cannot exceed K*M")
    need_rank = max(a.precision_E + [a.E])
    if "rerank" in a.methods and min(a.R) < need_rank:
        p.error("each R must be at least max(E, precision_E)")
    if os.path.exists(a.out) and not a.overwrite:
        print("already done", a.out)
        return

    cfg = _config(a)
    part = a.out + ".part"
    if os.path.exists(part) and not a.overwrite:
        res = json.load(open(part))
        if res.get("config") != cfg:
            raise ValueError(f"{part} has a different config; use --overwrite or another --out")
    else:
        res = {"config": cfg, "stores": {}}

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    pool = get_pool(a.K, a.M, a.pool_seed)
    uq, usrc, _ = eval_sets(pool, a.pool_seed)["unseen"]
    ev = usrc.c
    nq = min(a.n_queries, uq.n_docs)
    query_ids = np.sort(rng.choice(uq.n_docs, nq, replace=False))
    res["query_ids"] = query_ids.tolist()
    res["n_queries"] = len(query_ids)
    ngram = NgramFeaturizer(pad_id=pool.sp["pad"])

    reranker = rerank_cfg = None
    if "rerank" in a.methods:
        reranker, rerank_cfg = load_run(a.reranker)
    readers = {name: load_run(name) for name in a.models if name}

    for nd in a.n_distract:
        if nd == pool.n_docs:
            dist_ids = np.arange(pool.n_docs)
        elif nd:
            dist_ids = np.sort(rng.choice(pool.n_docs, nd, replace=False))
        else:
            dist_ids = np.zeros(0, np.int64)
        store = ev.concat(pool.subset(dist_ids)) if nd else ev
        labels = np.concatenate([ev.gid, -np.ones(nd, np.int64)])
        store_ids = np.arange(store.n_docs)
        keys = ngram_features(store, store_ids, ngram, bs=a.feature_bs)
        dres = res["stores"].setdefault(str(nd), {"prefixes": {}, "refreshed": {}})

        for pi, P in enumerate(a.P):
            active = query_ids[uq.lengths()[query_ids] > P]
            end = a.P[pi + 1] if pi + 1 < len(a.P) else None
            pres = dres["prefixes"].setdefault(str(P), {
                "n_queries": len(active), "segment_end": end,
                "bayes_top1": bayes_top1(a.ceiling, P, nd), "methods": {},
            })
            if not len(active):
                atomic_dump_partial(res, a.out)
                continue
            expected = []
            if "ngram" in a.methods:
                expected.append("ngram")
            if "expand" in a.methods:
                expected.append(f"expand_m{a.expand_m}")
            if "rerank" in a.methods:
                expected.extend(f"rerank_R{R}" for R in a.R)
            missing = [m for m in expected
                       if not _method_complete(pres["methods"].get(m, {}), readers)]
            if not missing:
                print(f"d={nd} P={P}: resumed, already complete", flush=True)
                continue
            qfeat = ngram_features(uq, active, ngram, P=P, bs=a.feature_bs)
            k_first = max(need_rank, a.expand_m, max(a.R) if "rerank" in a.methods else 0)
            first = topk(qfeat, keys, min(k_first, store.n_docs))
            rankings = {}
            if "ngram" in missing:
                rankings["ngram"] = first[:, :need_rank]
            expand_name = f"expand_m{a.expand_m}"
            if expand_name in missing:
                expanded = expanded_query_features(qfeat, keys, first, min(a.expand_m, first.shape[1]))
                rankings[expand_name] = topk(expanded, keys, min(need_rank, store.n_docs))
            if any(m.startswith("rerank_R") for m in missing):
                max_R = min(max(a.R), first.shape[1])
                scores = candidate_reader_scores(
                    reranker, rerank_cfg["arm"], uq, active, first[:, :max_R], store, P,
                    rerank_cfg["tok_budget"])
                for R in a.R:
                    if f"rerank_R{R}" in missing and R <= max_R:
                        rankings[f"rerank_R{R}"] = rerank_top(first, scores, R, min(need_rank, R))

            for method, ids in rankings.items():
                mres = pres["methods"].setdefault(method, {})
                mres["precision"] = precision_at(ids, labels, uq.gid[active], a.precision_E)
                mres["models"] = {}
                evidence = [row[:a.E].astype(np.int64) for row in ids]
                for name, (model, model_cfg) in readers.items():
                    nll, ntok = score_segment(
                        model, model_cfg["arm"], uq, active, evidence, store, P, end,
                        model_cfg["tok_budget"])
                    mres["models"][name] = {"segment_nll": nll, "n_tokens": ntok}
                atomic_dump_partial(res, a.out)
            print(f"d={nd} P={P}", json.dumps(pres["methods"]), flush=True)
        del keys
        torch.cuda.empty_cache()

        methods = sorted({m for row in dres["prefixes"].values() for m in row["methods"]})
        for method in methods:
            rr = dres["refreshed"].setdefault(method, {})
            for name in readers:
                rows = [row["methods"][method]["models"][name]
                        for row in dres["prefixes"].values()
                        if method in row["methods"] and name in row["methods"][method]["models"]]
                ntok = sum(r["n_tokens"] for r in rows)
                rr[name] = {
                    "nll": sum(r["segment_nll"] * r["n_tokens"] for r in rows) / ntok if ntok else float("nan"),
                    "n_tokens": ntok,
                }
        atomic_dump_partial(res, a.out)

    os.replace(a.out + ".part", a.out)
    print(json.dumps(res["stores"], indent=1), flush=True)


if __name__ == "__main__":
    main()
