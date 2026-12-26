"""Real-text equal-inference-FLOP table: GPT ladder against GPT + document and kNN-LM averaging.

Reads the per-token log-probs saved by ``rt_evidence knn_bma --save_lps`` for each reader size
(same windows for every run) and scores, per reader:

    none              the plain GPT
    docs_top{k}       online Bayesian averaging over {no evidence, top-k retrieved documents}
    knn               averaging over {no evidence, kNN-LM interpolations}
    docs_top{k}+knn   both, grouped prior, fixed share 0.01 (the best real-text rule of mix_variants)

FLOPs are uncached inference per query in the ``analysis/evidence_scaling.py`` convention: one
reader pass over the query, one pass over [document; query] per document hypothesis, dense query
encoding plus a brute-force search over the document windows, and per scored-or-not query token the
kNN key projection plus either exact search or an IVF-Flat search (centroids + probed lists).

    python -m npscale.rt_cost --runs rt_param_r20M:runs/rt_param_r20M/knn_bma_dense_lps.npz \
        rt_param_r40M:runs/rt_param_r40M/knn_bma_dense_lps.npz --out runs/rt_cost.json
"""
import argparse
import json
import os
import sys

import numpy as np

from .clusterbma import fixed_share_logprobs, online_mixture_logprobs
from .mixvariants import group_prior
from .realtext import ROOT, RT
from .rt_evidence import paired_ci

KS = (1, 2, 4, 8, 16)
MINILM = {"model": {"n_layer": 6, "n_head": 12, "d_head": 32, "vocab_size": 0}}
WORDPIECES_PER_TOKEN = 1.3


def _base_forward_flops():
    sys.path.insert(0, ROOT)
    from analysis.evidence_scaling import base_forward_flops
    return base_forward_flops


def query_flops(cfg, k_docs, use_knn, Q, L, prefix, n_doc_windows, knn_keys, key_dim, ivf_lists, nprobe):
    """{'exact': ..., 'ivf': ...} uncached GFLOPs for one query."""
    fwd = _base_forward_flops()
    T = Q - 1
    total = fwd(cfg, T)
    if k_docs:
        total += k_docs * fwd(cfg, L + T)
        total += fwd(MINILM, prefix * WORDPIECES_PER_TOKEN, logits=False) + 2.0 * 384 * n_doc_windows
    out = {}
    for mode in ("exact", "ivf"):
        s = 0.0
        if use_knn:
            d_model = cfg["model"]["n_head"] * cfg["model"]["d_head"]
            scan = knn_keys if mode == "exact" else ivf_lists + nprobe * knn_keys / ivf_lists
            s = T * (2.0 * d_model * key_dim + 2.0 * key_dim * scan)
        out[mode] = (total + s) / 1e9
    return out


def arms(base, docs, knn):
    out = {"none": base}
    for k in KS:
        if k <= len(docs):
            out[f"docs_top{k}"] = online_mixture_logprobs([base] + list(docs[:k]))
    out["knn"] = online_mixture_logprobs([base] + list(knn))
    for k in KS:
        if k <= len(docs):
            out[f"docs_top{k}+knn"] = fixed_share_logprobs([base] + list(docs[:k]) + list(knn), 0.01,
                                                           group_prior(k, len(knn)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True,
                   help="run:lps.npz[:knn_keys[:ivf_lists]]; with the extras the row label is run@knn_keys")
    p.add_argument("--slices", nargs="+", default=["fineweb_val__fineweb", "wikipedia_val__fineweb"])
    p.add_argument("--references", nargs="+", default=["rt_param_r40M", "rt_param_r85M"],
                   help="plain-GPT runs every arm is compared against")
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--knn_keys", type=float, default=2e7)
    p.add_argument("--key_dim", type=int, default=128)
    p.add_argument("--ivf_lists", type=int, default=4096)
    p.add_argument("--nprobe", type=int, default=8)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    n_doc_windows = int(np.load(os.path.join(RT, "dense_minilm_fineweb_train.npy"), mmap_mode="r").shape[0])
    per, rows = {}, []
    for spec in a.runs:
        run, path, *extra = spec.split(":")
        knn_keys = float(extra[0]) if extra else a.knn_keys
        ivf_lists = int(extra[1]) if len(extra) > 1 else a.ivf_lists
        label = run if not extra else f"{run}@{extra[0]}"
        cfg = json.load(open(os.path.join(ROOT, "runs", run, "config.json")))
        z = np.load(path)
        for sl in a.slices:
            for name, lp in arms(z[sl + "__base"], z[sl + "__docs"], z[sl + "__knn"]).items():
                per[(label, name, sl)] = -np.nanmean(lp, 1)
        for name in arms(z[a.slices[0] + "__base"], z[a.slices[0] + "__docs"], z[a.slices[0] + "__knn"]):
            k = int(name.split("+")[0][len("docs_top"):]) if name.startswith("docs_top") else 0
            fl = query_flops(cfg, k, name.endswith("knn"), a.Q, a.L, a.prefix, n_doc_windows, knn_keys,
                             a.key_dim, ivf_lists, a.nprobe)
            rows.append({"run": label, "arm": name, "non_embedding_params": cfg.get("n_nonemb"),
                         "knn_keys": knn_keys, "ivf_lists": ivf_lists,
                         "gflops_exact_knn": fl["exact"], "gflops_ivf_knn": fl["ivf"],
                         "nll": {sl: float(per[(label, name, sl)].mean()) for sl in a.slices}})
    for r in rows:
        r["minus_reference"] = {
            ref: {sl: paired_ci(per[(r["run"], r["arm"], sl)], per[(ref, "none", sl)], a.n_boot)
                  for sl in a.slices}
            for ref in a.references if (ref, "none", a.slices[0]) in per}
        print(json.dumps({k: r[k] for k in ("run", "arm", "gflops_ivf_knn", "nll")}), flush=True)
    json.dump({"config": vars(a), "n_doc_windows": n_doc_windows, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
