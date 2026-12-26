import numpy as np

from npscale.datastore import Corpus
from npscale.dedup import best_jaccard, signatures, store_docs


def _corpus(docs):
    seqs = [np.concatenate([[0], d, [1]]).astype(np.uint16) for d in docs]
    off = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
    return Corpus(np.concatenate(seqs), off, np.zeros(len(docs), np.int32), 1000)


def test_minhash_finds_lightly_edited_copies_and_ignores_unrelated_documents():
    rng = np.random.default_rng(0)
    base = [rng.integers(2, 1000, 400) for _ in range(3)]
    edited = base[0].copy()
    edited[::50] = 999
    store = _corpus([rng.integers(2, 1000, 400) for _ in range(50)] + [edited, base[2][:200]])
    val = _corpus(base)
    vs = signatures(val, np.arange(3))
    ss = signatures(store, np.arange(store.n_docs), chunk=1000)
    best = best_jaccard(vs, ss)
    assert best[0] > 0.6
    assert best[1] < 0.1
    assert 0.3 < best[2] < 0.7


def test_signature_agreement_estimates_jaccard_and_chunking_is_invisible():
    rng = np.random.default_rng(1)
    d = rng.integers(2, 1000, 300)
    c = _corpus([d, np.concatenate([d[:150], rng.integers(2, 1000, 150)])])
    s1, s2 = signatures(c, np.arange(2)), signatures(c, np.arange(2), chunk=10)
    assert np.array_equal(s1, s2)
    est = (s1[0] == s1[1]).mean()
    assert 0.2 < est < 0.5


def test_store_docs_covers_the_token_prefix_across_corpora():
    a, b = _corpus([np.arange(2, 12)] * 3), _corpus([np.arange(2, 12)] * 2)
    parts = store_docs([a, b], len(a.tokens) + 13)
    assert [len(ids) for _, ids in parts] == [3, 2]
    assert len(store_docs([a, b], 13)[0][1]) == 2
