"""Corpus specs, caching and batching for CFG experiments.

Specs:
    single:cfg3f            one grammar from the PhysicsLM4 configs
    mix:K:alpha:seed        K random cfg3f-like grammars, document frequency ~ Zipf(alpha)
    meta:K:M:seed           K random grammars with M documents each (uniform)
"""
import os

import numpy as np
import torch

from .cfg import Grammar, zipf_weights, special_tokens
from .datastore import Corpus

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

RANDOM_GRAMMAR = dict(depth=6, n_sym=3, deg_min=3, deg_max=4, len_min=2, len_max=3)
MAX_LEN = 470


def random_grammars(K, seed, offset=0):
    out = []
    for i in range(K):
        rng = np.random.default_rng([seed, offset + i])
        while True:
            g = Grammar.random(rng, name=f"r{seed}-{offset + i}", **RANDOM_GRAMMAR)
            lens = [len(g.sample(rng)) for _ in range(32)]
            if max(lens) <= MAX_LEN and min(lens) >= 64:
                break
        out.append(g)
    return out


def spec_grammars(spec):
    parts = spec.split(":")
    if parts[0] == "single":
        return [Grammar.from_physics_json(parts[1])], np.ones(1)
    if parts[0] == "mix":
        K, alpha, seed = int(parts[1]), float(parts[2]), int(parts[3])
        return random_grammars(K, seed), zipf_weights(K, alpha)
    if parts[0] == "meta":
        K, M, seed = int(parts[1]), int(parts[2]), int(parts[3])
        return random_grammars(K, seed), np.full(K, 1.0 / K)
    raise ValueError(spec)


def _sample_docs(grammars, doc_grammar, rng):
    # strings longer than MAX_LEN are resampled so every document fits a 512-token context
    c = Corpus.build(grammars, doc_grammar, rng, tree=True)
    lens = c.lengths() - 2
    bad = np.nonzero(lens > MAX_LEN)[0]
    if len(bad):
        keep = np.nonzero(lens <= MAX_LEN)[0]
        extra = _sample_docs(grammars, doc_grammar[bad], rng)
        c = _merge(c.subset(keep), extra)
    return c


def _merge(a, b):
    b.grammars = a.grammars
    return a.concat(b)


def get_corpus(spec, n_docs=None, seed=0):
    """Datastore/training corpus for a spec (cached under data/)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    grammars, w = spec_grammars(spec)
    if spec.startswith("meta"):
        K, M = int(spec.split(":")[1]), int(spec.split(":")[2])
        n_docs = K * M
    path = os.path.join(DATA_DIR, f"{spec.replace(':', '_')}_n{n_docs}_s{seed}.npz")
    if os.path.exists(path):
        return Corpus.load(path)
    from .disk_guard import check_disk
    check_disk(n_docs * 300 * 8)
    rng = np.random.default_rng([seed, 7])
    if spec.startswith("meta"):
        doc_grammar = np.repeat(np.arange(len(grammars)), n_docs // len(grammars))
    else:
        doc_grammar = rng.choice(len(grammars), size=n_docs, p=w)
    c = _sample_docs(grammars, doc_grammar, rng)
    c.grammars = grammars
    c.save(path)
    return c


def fresh_docs(corpus, n, seed, grammars=None, weights=None, gid_offset=0):
    """Held-out documents from the corpus grammars (never in the datastore)."""
    rng = np.random.default_rng([seed, 99])
    grammars = grammars or corpus.grammars
    if weights is None:
        counts = np.bincount(corpus.gid, minlength=len(grammars)).astype(float)
        weights = counts / counts.sum()
    dg = rng.choice(len(grammars), size=n, p=weights)
    c = _sample_docs(grammars, dg, rng)
    c.grammars = grammars
    c.gid = c.gid + gid_offset
    return c


def make_batch(corpus, doc_ids, device, chunk=32):
    """Padded (B, T) batch of full documents (BOS x EOS); T rounded up to a multiple of chunk."""
    pad = corpus.sp["pad"]
    docs = [corpus.doc(i) for i in doc_ids]
    T = max(len(d) for d in docs)
    T = ((T + chunk - 1) // chunk) * chunk + 1
    x = np.full((len(docs), T), pad, dtype=np.int64)
    for b, d in enumerate(docs):
        x[b, :len(d)] = d
    x = torch.as_tensor(x, device=device)
    off = torch.as_tensor(corpus.offsets[np.asarray(doc_ids)], device=device)
    gid = torch.as_tensor(corpus.gid[np.asarray(doc_ids)].astype(np.int64), device=device)
    return x, off, gid
