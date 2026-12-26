import numpy as np

from npscale.datastore import Corpus
from npscale.realtext import SP, VOCAB
from npscale.rt_evidence import T, same_doc_chunks, sample_query_windows


def _corpus(lengths):
    toks = np.concatenate([np.arange(n) + 10_000 * (d + 1) for d, n in enumerate(lengths)]).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return Corpus(toks, off, np.zeros(len(lengths), np.int32), VOCAB)


def test_same_doc_chunks_never_overlap_query_window():
    c = _corpus([3000, 900])
    rng = np.random.default_rng(0)
    for q_start in [0, 700, 3000 - T]:
        chunks, got = same_doc_chunks(c, 0, q_start, 4, 256, rng)
        window = set(c.tokens[q_start:q_start + T].tolist())
        real = chunks[chunks != SP["pad"]]
        assert got > 0 and len(real)
        assert not window & set(real.tolist())
        assert np.all((real >= 10_000) & (real < 20_000))


def test_query_windows_come_from_long_enough_documents():
    c = _corpus([T + 10, T + 400, 200])
    x, starts, docs = sample_query_windows(c, 64, np.random.default_rng(0), min_extra=256)
    assert np.all(docs == 1)
    assert np.all(x[:, 0] == c.tokens[starts])


def test_cost_arms_and_flops_are_ordered():
    from npscale.rt_cost import arms, query_flops
    cfg = {"model": {"n_layer": 6, "n_head": 8, "d_head": 64, "vocab_size": 50261}}
    kw = dict(Q=257, L=256, prefix=64, n_doc_windows=900_000, knn_keys=2e7, key_dim=128,
              ivf_lists=4096, nprobe=8)
    none = query_flops(cfg, 0, False, **kw)
    docs4 = query_flops(cfg, 4, False, **kw)
    both = query_flops(cfg, 4, True, **kw)
    assert none["exact"] == none["ivf"] < docs4["exact"] == docs4["ivf"]
    assert docs4["ivf"] < both["ivf"] < both["exact"]

    rng = np.random.default_rng(0)
    base = np.log(rng.uniform(0.1, 0.9, (3, 10)))
    base[:, :2] = np.nan
    docs = np.log(rng.uniform(0.1, 0.9, (4, 3, 10)))
    knn = np.log(rng.uniform(0.1, 0.9, (2, 3, 10)))
    out = arms(base, docs, knn)
    assert set(out) == {"none", "knn", "docs_top1", "docs_top2", "docs_top4",
                        "docs_top1+knn", "docs_top2+knn", "docs_top4+knn"}
    assert all(np.array_equal(np.isnan(v), np.isnan(base)) for v in out.values())
