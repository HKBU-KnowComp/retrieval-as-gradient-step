"""Inference cost of kNN retrieval measured three ways: FLOPs, wall-clock latency and memory.

For every (run, store, kNN search method) of an ``rt_sweep`` result and its ``rt_baselines`` result,
one row per retrieval arm with
    gflops      uncached GPT forward per query (``rt_cost`` convention) + kNN key projection and
                search per query token (+ one [document; query] pass per document hypothesis)
    ms          with ``--dedicated``: batch-1 GPT forward per query and the batched [document; query]
                passes timed on a dedicated GPU (rt_latency build), plus IVF-PQ search of the query's
                256 tokens in one call on a whole node, faiss-gpu sharded over its GPUs (rt_latency
                bench; 2B-token stores, the only size timed there); otherwise, and for other stores,
                the shared-node numbers below
    ms_shared   GPT forward time per query + search time per query token x tokens, both measured
                inside the shared-node sweeps (document passes counted as GPT forward x (L + T) / T)
    bytes       fp16 parameters + store memory (fp16 keys for exact search, PQ codes + ids for IVF-PQ,
                int32 next-token values)
    nll         test-half NLL on the slice
Plain-GPT rows ("none") of every run give the parametric frontier.

    python analysis/cost_frontier.py --cells rt_param_r20M:s400M rt_param_r40M:s20M --out analysis/cost_frontier.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from analysis.evidence_scaling import base_forward_flops  # noqa: E402
from npscale.realtext import RT  # noqa: E402
from npscale.rt_cost import MINILM, WORDPIECES_PER_TOKEN  # noqa: E402

ARMS = ("knn_fixed", "knn_adaptive", "bma_knn", "ralm_top1", "ralm_top1+knn_fixed", "bma_docs+knn", "bma_all")


def doc_store_bytes():
    """uint16 FineWeb training tokens (the documents' text) plus the dense document keys."""
    keys = np.load(os.path.join(RT, "dense_minilm_fineweb_train.npy"), mmap_mode="r")
    tokens = np.load(os.path.join(RT, "fineweb_train.npz"), mmap_mode="r")["tokens"]
    return int(keys.size * keys.itemsize + 2 * tokens.shape[0])


def doc_retrieval_flops(prefix):
    """MiniLM encoding of the query prefix plus a brute-force search over the dense document keys."""
    n_doc_windows = np.load(os.path.join(RT, "dense_minilm_fineweb_train.npy"), mmap_mode="r").shape[0]
    return base_forward_flops(MINILM, prefix * WORDPIECES_PER_TOKEN, logits=False) + 2.0 * 384 * n_doc_windows


def cell_rows(run, tag, slice_, K, L, Q, key_dim, prefix=64, dedicated=None):
    d = os.path.join(ROOT, "runs", run)
    cfg = json.load(open(os.path.join(d, "config.json")))
    sw = json.load(open(os.path.join(d, f"sweep_{tag}.json")))
    bl = json.load(open(os.path.join(d, f"baselines_{tag}.json")))
    T = Q - 1
    # streamed stores name the slice after the store, e.g. fineweb_val__fineweb2B or __fineweb_extra2B
    names = {k for r in bl["methods"].values() for k in r["slices"]}
    slice_ = slice_ if slice_ in names else next(k for k in names if k.startswith(slice_)
                                                  and k[len(slice_):] in ("2B", "4B", "_extra2B"))
    d_model = cfg["model"]["n_head"] * cfg["model"]["d_head"]
    fwd = base_forward_flops(cfg, T)
    store = slice_.split("__")[1]
    ev = slice_.split("__")[0]
    lm_ms = 1e3 * sw["timing"][f"lm/{ev}"]["s"] / (sw["timing"][f"lm/{ev}"]["queries"] / T)
    n_keys = sw["knn_store_tokens"][store]
    param_bytes = 2 * cfg["n_params"]
    doc_bytes = doc_store_bytes()
    rows = []
    for m, res in bl["methods"].items():
        if slice_ not in res["slices"]:
            continue
        nll = res["slices"][slice_]["nll"]
        t = sw["timing"][f"search/{store}/{m}/{ev}"]
        search_ms = 1e3 * t["s"] / t["queries"] * T
        search_fl = T * (2.0 * d_model * key_dim + sw["methods"][m]["search_flops_per_query"])
        if m == "exact":
            store_bytes = n_keys * (2 * key_dim + 4)
        else:
            store_bytes = sw["ivfpq"][store]["code_bytes"] + 4 * n_keys
        base = {"run": run, "store": tag, "method": m, "non_embedding_params": cfg["n_nonemb"]}
        ded_lm = dedicated["lm_ms"].get(run.split("_")[1]) if dedicated else None
        ded_search = None
        if dedicated and tag == "s2B" and m.startswith("ivfpq"):
            ded_search = dedicated["gpu"].get(m[len("ivfpq"):], {}).get("per_query_ms")
        if m == sorted(bl["methods"])[0]:
            rows.append(dict(base, arm="none", method="-", gflops=fwd / 1e9, ms_shared=lm_ms, bytes=param_bytes,
                             ms=ded_lm["query"] if ded_lm else lm_ms, ms_source="dedicated" if ded_lm else "shared",
                             nll=nll["none"]))
        for arm in ARMS:
            docs = K if arm.startswith("bma_docs") or arm == "bma_all" else (1 if arm.startswith("ralm") else 0)
            knn = "knn" in arm or arm in ("bma_docs+adaptive", "bma_all")
            fl = fwd + (search_fl if knn else 0)
            if docs:
                fl += docs * base_forward_flops(cfg, L + T) + doc_retrieval_flops(prefix)
            ms = lm_ms * (1 + docs * (L + T) / T) + (search_ms if knn else 0)
            if ded_lm and (ded_search is not None or not knn):
                doc_ms = ded_lm["docs"] * docs / K if docs > 1 else ded_lm["query"] * docs * (L + T) / T
                ms_ded, src = ded_lm["query"] + doc_ms + (ded_search if knn else 0), "dedicated"
            else:
                ms_ded, src = ms, "shared"
            rows.append(dict(base, arm=arm, gflops=fl / 1e9, ms=ms_ded, ms_shared=ms, ms_source=src, nll=nll[arm],
                             bytes=param_bytes + (store_bytes if knn else 0) + (doc_bytes if docs else 0)))
    return rows


def frontier(rows, key):
    """Rows not dominated in (cost, nll) by any other row."""
    out = []
    for r in sorted(rows, key=lambda r: (r[key], r["nll"])):
        if not out or r["nll"] < out[-1]["nll"]:
            out.append(r)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cells", nargs="+", required=True, help="run:store_tag, e.g. rt_param_r20M:s400M")
    p.add_argument("--slice", default="fineweb_val__fineweb")
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--key_dim", type=int, default=128)
    p.add_argument("--dedicated", nargs=2, default=None, metavar=("BUILD_JSON", "BENCH_JSON"),
                   help="rt_latency build and bench results (dedicated-hardware latency)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dedicated = None
    if a.dedicated and all(os.path.exists(f) for f in a.dedicated):
        build, bench = (json.load(open(f)) for f in a.dedicated)
        dedicated = {"lm_ms": {r.split("_")[1]: v for r, v in build["lm_ms"].items()}, "gpu": bench["gpu"], "cpu": bench["cpu_precomputed"]}
    rows = []
    for c in a.cells:
        run, tag = c.split(":")
        rows += cell_rows(run, tag, a.slice, a.K, a.L, a.Q, a.key_dim, dedicated=dedicated)
    seen, uniq = set(), []
    for r in rows:
        k = (r["run"], r["store"] if r["arm"] != "none" else "", r["method"], r["arm"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    out = {"config": vars(a), "dedicated": dedicated, "rows": uniq,
           "frontier": {k: frontier(uniq, k) for k in ("gflops", "ms_shared", "bytes")}}
    if dedicated:
        out["frontier"]["ms"] = frontier([r for r in uniq if r["ms_source"] == "dedicated"], "ms")
    json.dump(out, open(a.out, "w"), indent=1)
    for k, f in out["frontier"].items():
        print(k)
        for r in f:
            print(f"  {r['run']:>16} {r['store']:>6} {r['method']:>12} {r['arm']:>20} "
                  f"{r[k]:12.4g} nll {r['nll']:.4f}")


if __name__ == "__main__":
    main()
