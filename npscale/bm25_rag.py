"""Retriever robustness on Qwen3-1.7B: MiniLM vs. token-id BM25 passages from the 20M News-2026 store,
as concat-8 RAG and as fixed-share MoRS over base + 16 documents (or base + 32 documents from both
retrievers), on the News-2026 / FineWeb / Code test halves.

Both retrievers index the same DocIndex windows and return the same 256-token values; every sequence
is scored at batch size 1 with the 193 scored positions 64..256.

    NPSCALE_TOKENIZER=qwen3 python -u -m npscale.bm25_rag            # GPU (Slurm)
    NPSCALE_TOKENIZER=qwen3 python -m npscale.bm25_rag report        # CPU
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

from .clusterbma import fixed_share_logprobs
from .mixvariants import group_prior
from .mors_equal_flop import dense_scores, wnll
from .qwen8b_rag import get_splits, score_row, strip_leading
from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q, paired_ci
from .tok import SP

OUT = os.path.join("runs", "qwen3_1.7B_base", "retriever_ablation_lps.npz")
EVALS = ("news2026_val", "fineweb_val", "code_val")
N_EVAL, Q, PREFIX, K_DOCS = 512, 257, 64, 16


def bm25_topk(doc_tokens, queries, k, k1=1.2, b=0.75, vocab=152000):
    """Okapi BM25 over token ids. doc_tokens: (n_docs, L) padded with SP['pad']."""
    n, L = doc_tokens.shape
    rows = np.repeat(np.arange(n), L)
    cols = doc_tokens.reshape(-1)
    keep = cols != SP["pad"]
    tf = sp.csr_matrix((np.ones(keep.sum(), np.float32), (rows[keep], cols[keep])), shape=(n, vocab))
    tf.sum_duplicates()
    dl = np.asarray(tf.sum(1)).ravel()
    df = np.bincount(tf.indices, minlength=vocab)
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    tf = tf.tocoo()
    w = tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())) * idf[tf.col]
    W = sp.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=(n, vocab))
    ids = np.empty((len(queries), k), np.int64)
    for i, q in enumerate(queries):
        q = np.unique(q[q != SP["pad"]])
        s = np.asarray(W[:, q].sum(1)).ravel()
        top = np.argpartition(-s, k)[:k]
        ids[i] = top[np.argsort(-s[top])]
    return ids


def main():
    dev = "cuda"
    tune, test, clean = get_splits()
    rows = np.asarray(test)
    from .rt_retrieval import DenseEncoder, DocRetriever
    encoder = DenseEncoder(dev)
    retriever = DocRetriever("news2026_20M.npz", encoder, 256, 0, dev)
    cache = {"news2026_20M.npz": (encoder, retriever)}
    xs = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0] for e in EVALS}
    t0 = time.time()
    keys = retriever.windows(np.arange(retriever.n_windows), retriever.index.key_len)
    print(f"{len(keys)} windows ({time.time() - t0:.0f}s)", flush=True)
    doc_tok = {}
    for e in EVALS:
        ids_d, _, wins = dense_scores("news2026_20M.npz", xs[e], K_DOCS, dev, cache)
        ids_b = bm25_topk(keys, xs[e][rows, :PREFIX], K_DOCS)
        doc_tok[e] = {
            "minilm": wins(ids_d[rows].reshape(-1), 256).reshape(len(rows), K_DOCS, 256),
            "bm25": wins(ids_b.reshape(-1), 256).reshape(len(rows), K_DOCS, 256),
        }
        overlap = np.mean([len(set(a) & set(b)) for a, b in zip(ids_d[rows], ids_b)]) / K_DOCS
        print(f"{e}: retrieved ({time.time() - t0:.0f}s), MiniLM/BM25 top-16 overlap {overlap:.2f}", flush=True)
    retriever.release()
    del encoder, retriever, cache
    torch.cuda.empty_cache()

    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    saved = dict(np.load(OUT)) if os.path.exists(OUT) else {}

    def run(key, fn):
        if key in saved:
            return
        arr = np.full((N_EVAL, Q - 1), np.nan, np.float32)
        with torch.autocast("cuda", dtype=torch.float16):
            for j, r in enumerate(rows):
                arr[r] = score_row(model, fn(j), xs[e][r], dev)
        saved[key] = arr
        np.savez(OUT, **saved)
        print(f"{key} done ({time.time() - t0:.0f}s)", flush=True)

    for e in EVALS:
        run(f"{e}__base", lambda j: None)
        for ret in ("minilm", "bm25"):
            dt = doc_tok[e][ret]
            run(f"{e}__{ret}__concat8", lambda j: np.concatenate([strip_leading(d) for d in dt[j, :8]]))
            for d in range(K_DOCS):
                run(f"{e}__{ret}__doc{d}", lambda j: dt[j, d])
    print(f"wrote {OUT} in {time.time() - t0:.0f}s", flush=True)


def report():
    tune, test, clean = get_splits()
    z = np.load(OUT)
    res = {}
    for e in EVALS:
        b = z[f"{e}__base"]
        docs = {r: [z[f"{e}__{r}__doc{d}"] for d in range(K_DOCS)] for r in ("minilm", "bm25")}
        arms = {"base": b}
        for r in ("minilm", "bm25"):
            arms[f"{r}_concat8"] = z[f"{e}__{r}__concat8"]
            arms[f"{r}_mors_concat8"] = fixed_share_logprobs([b, z[f"{e}__{r}__concat8"]], 0.01, np.log([0.5, 0.5]))
            arms[f"{r}_mors_docs16"] = fixed_share_logprobs([b] + docs[r], 0.01, group_prior(K_DOCS, 0, 0.5, 0.5, 0.0))
        both = docs["minilm"] + docs["bm25"]
        arms["both_mors_docs32"] = fixed_share_logprobs([b] + both, 0.01, group_prior(len(both), 0, 0.5, 0.5, 0.0))
        res[e] = {}
        for name, lp in arms.items():
            r = {"nll": float(wnll(lp, test).mean())}
            if e == "news2026_val":
                r["clean_nll"] = float(wnll(lp, clean).mean())
            if name != "base":
                r.update(paired_ci(wnll(lp, test), wnll(b, test)))
            res[e][name] = r
        print(e, {k: round(v["nll"], 4) for k, v in res[e].items()})
        if e == "news2026_val":
            print("  clean", {k: round(v["clean_nll"], 4) for k, v in res[e].items()})
    json.dump(res, open(OUT.replace("_lps.npz", ".json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    report() if len(sys.argv) > 1 and sys.argv[1] == "report" else main()
