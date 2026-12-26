"""Near-duplicate documents between the evaluation windows and each kNN store.

Every evaluation window is the start of a distinct validation document (``realtext.eval_windows``).
Each document is reduced to a MinHash signature over its distinct token 5-gram shingles; banded LSH
proposes candidate pairs (validation document, store document), and the share of agreeing signature
entries estimates their Jaccard similarity. A window is a near-duplicate of a store at threshold J if
its document has a store document with estimated Jaccard >= J. The 13-gram check in
``rt_evidence overlap`` only catches verbatim spans; this one also catches lightly edited copies.

    python -m npscale.dedup --stores fineweb wikipedia --out runs/dedup.json --save runs/dedup.npz
"""
import argparse
import json
import os
import time

import numpy as np

from .realtext import RT, load_corpus, source_docs
from .rt_evidence import EVAL_FILES, eval_windows_q, ngram_hashes
from .rt_sweep import STORE_FILES

SHINGLE = 5
N_PERM = 128
BANDS, ROWS = 32, 4


def _perms(n_perm, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2 ** 63, n_perm, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2 ** 63, n_perm, dtype=np.uint64)
    return a, b


def signatures(corpus, doc_ids, n_perm=N_PERM, seed=0, chunk=1 << 19):
    """(len(doc_ids), n_perm) uint64 MinHash signatures over distinct token 5-grams of each document
    (documents shorter than a shingle use the hash of the whole document)."""
    a, b = _perms(n_perm, seed)
    out = np.empty((len(doc_ids), n_perm), np.uint64)
    sh, seg = [], []
    pending = 0

    def flush():
        h = np.concatenate(sh)
        starts = np.concatenate([[0], np.cumsum([len(s) for s in sh])[:-1]])
        mins = np.empty((len(sh), n_perm), np.uint64)
        with np.errstate(over="ignore"):
            for c in range(0, n_perm, 32):
                v = h[:, None] * a[None, c:c + 32] + b[None, c:c + 32]
                mins[:, c:c + 32] = np.minimum.reduceat(v, starts, axis=0)
        out[np.asarray(seg)] = mins

    for j, d in enumerate(doc_ids):
        t = corpus.tokens[corpus.offsets[d] + 1:corpus.offsets[d + 1] - 1]
        h = np.unique(ngram_hashes(t, SHINGLE)) if len(t) >= SHINGLE else ngram_hashes(
            np.concatenate([t, np.zeros(SHINGLE - len(t), t.dtype)]), SHINGLE)
        sh.append(h)
        seg.append(j)
        pending += len(h)
        if pending >= chunk:
            flush()
            sh, seg, pending = [], [], 0
    if sh:
        flush()
    return out


def _band_keys(sig):
    with np.errstate(over="ignore"):
        k = np.zeros((len(sig), BANDS), np.uint64)
        for r in range(ROWS):
            k = k * np.uint64(0x9E3779B97F4A7C15) + sig[:, r::ROWS][:, :BANDS]
    return k


def best_jaccard(val_sig, store_sig):
    """Highest estimated Jaccard of each validation signature against any LSH candidate in the store
    (0 when no band collides)."""
    vk, sk = _band_keys(val_sig), _band_keys(store_sig)
    best = np.zeros(len(val_sig))
    for band in range(BANDS):
        order = np.argsort(sk[:, band], kind="stable")
        s = sk[order, band]
        lo = np.searchsorted(s, vk[:, band], "left")
        hi = np.searchsorted(s, vk[:, band], "right")
        for i in np.nonzero(hi > lo)[0]:
            cand = order[lo[i]:hi[i]]
            best[i] = max(best[i], float((store_sig[cand] == val_sig[i]).mean(1).max()))
    return best


def store_docs(corpora, n_tokens):
    """(corpus, doc ids) of the documents overlapping the first n_tokens of the concatenated corpora."""
    out, left = [], n_tokens
    for c in corpora:
        if left <= 0:
            break
        last = int(np.searchsorted(c.offsets, min(left, len(c.tokens)), side="left"))
        out.append((c, np.arange(min(last, c.n_docs))))
        left -= len(c.tokens)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stores", nargs="+", choices=list(STORE_FILES), default=["fineweb", "wikipedia"])
    p.add_argument("--store_tokens", type=float, nargs="+", default=None,
                   help="per store, tokens from its start (default: all)")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.8])
    p.add_argument("--evals", nargs="+", choices=list(EVAL_FILES), default=["fineweb_val", "wikipedia_val"])
    p.add_argument("--save", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    evals = a.evals
    val_sig = {}
    for e in evals:
        c = load_corpus(os.path.join(RT, EVAL_FILES[e]))
        _, starts = eval_windows_q(c, a.n, a.Q)
        val_sig[e] = signatures(c, source_docs(c, starts))
    res, saved = {"config": vars(a), "results": {}}, {}
    for si, s in enumerate(a.stores):
        corpora = [load_corpus(os.path.join(RT, f)) for f in STORE_FILES[s]]
        tokens = a.store_tokens[si] if a.store_tokens else sum(len(c.tokens) for c in corpora)
        t0 = time.time()
        sig = np.concatenate([signatures(c, ids) for c, ids in store_docs(corpora, tokens)])
        for e in evals:
            best = best_jaccard(val_sig[e], sig)
            saved[f"{e}__{s}__jaccard"] = best.astype(np.float32)
            res["results"][f"{e}/{s}_store"] = {
                "store_docs": int(len(sig)), "store_tokens": float(tokens),
                **{f"share_jaccard_ge_{t}": float((best >= t).mean()) for t in a.thresholds}}
            print(e, s, json.dumps(res["results"][f"{e}/{s}_store"]), f"{time.time() - t0:.0f}s", flush=True)
        del sig, corpora
    np.savez(a.save, **saved)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
