import numpy as np
import pytest
import torch
import torch.nn as nn

from npscale.datastore import Corpus
from npscale.model import GPT, GPTConfig
from npscale.realtext import (
    DocIndex,
    SP,
    VOCAB,
    TokenStore,
    build_model,
    paired_nll_gate,
    prefix_candidates,
    reader_prefix_scores,
    reader_window_nll,
    rerank_candidates,
    sample_document_windows,
    source_docs,
    store_swap_gate,
)


def _corpus(n_docs=4, doc_len=22):
    docs = []
    for d in range(n_docs):
        body = (np.arange(doc_len - 2) % 7 + 10 + 20 * d).astype(np.uint16)
        docs.append(np.concatenate([[SP["bos"]], body, [SP["eos"]]]).astype(np.uint16))
    lengths = [len(d) for d in docs]
    return Corpus(np.concatenate(docs),
                  np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
                  np.zeros(n_docs, np.int32), VOCAB)


def test_doc_index_l2_and_document_boundaries():
    c = _corpus()
    idx = DocIndex(c, key_len=8, stride=8, value_len=10, dim=32, device="cpu",
                   build_bs=3, search_chunk=2)
    q = torch.as_tensor(np.stack([c.doc(0)[:8], c.doc(1)[:8]]).astype(np.int64))
    cid = idx.search(q, 3, level="L2", q_doc=np.array([0, 1]), expansion=2)

    assert cid.shape == (2, 3)
    for row, source in zip(cid.numpy(), [0, 1]):
        assert all(i < 0 or idx.cdoc[i] != source for i in row)

    # A value beginning in the final partial window is padded, never continued from the next doc.
    last_doc0 = np.nonzero(idx.cdoc == 0)[0][-1]
    value = idx._windows([last_doc0], 10)[0]
    real = int(c.offsets[1] - idx.start[last_doc0])
    assert np.array_equal(value[:real], c.tokens[idx.start[last_doc0]:c.offsets[1]])
    assert np.all(value[real:] == SP["pad"])


def test_document_window_sampling_never_crosses_documents():
    c = _corpus(doc_len=22)
    x, starts = sample_document_windows(c, 50, np.random.default_rng(0), T=12)
    docs = source_docs(c, starts)
    assert x.shape == (50, 12)
    assert np.all(starts + 12 <= c.offsets[docs + 1])
    for row, start in zip(x, starts):
        assert np.array_equal(row, c.tokens[start:start + 12])


def test_doc_index_memory_bound_and_deep_reader_smoke():
    c = _corpus()
    with pytest.raises(MemoryError):
        DocIndex(c, key_len=8, stride=8, value_len=8, dim=32, device="cpu", max_key_bytes=1)

    idx = DocIndex(c, key_len=8, stride=8, value_len=8, dim=32, device="cpu",
                   build_bs=4, search_chunk=3)
    x = torch.as_tensor(np.stack([c.doc(0)[:16], c.doc(1)[:16]]).astype(np.int64))
    neigh, cid = idx.retrieve(x, k=2, level="L2", q_doc=np.array([0, 1]), prefix=8, expansion=2)
    assert neigh.shape == (2, 1, 2, 8)
    assert cid.shape == (2, 1, 2)

    cfg = GPTConfig(vocab_size=SP["n_tokens"], n_layer=2, n_head=2, d_head=8, block_size=32,
                    cca_layers=[0, 1], set_mode="deep", pad_id=SP["pad"])
    model = GPT(cfg).eval()
    with torch.no_grad():
        logits = model(x[:, :-1], neighbors=neigh)
    assert logits.shape == (2, 15, SP["n_tokens"])
    assert torch.isfinite(logits).all()


def test_host_token_store_streams_segments_with_identical_results():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=SP["n_tokens"], n_layer=1, n_head=2, d_head=8, block_size=32,
                    pad_id=SP["pad"])
    model = GPT(cfg).eval()
    windows = np.random.default_rng(0).integers(10, 200, (6, 13)).astype(np.int64)
    dense = TokenStore(model, windows, dim=8, dev="cpu")
    host = TokenStore(model, windows, dim=8, dev="cpu", host=True, host_seg=7)
    h = torch.randn(20, cfg.d_model)
    d0, i0 = dense.search(h, 5)
    d1, i1 = host.search(h, 5)
    assert torch.equal(i0, i1)
    assert torch.allclose(d0, d1)
    assert torch.equal(dense.vals, host.vals)


def test_realtext_setx_model_configuration():
    model = build_model("r20M", "setx")
    assert model.cfg.set_mode == "deep"
    assert model.cfg.cca_layers == list(range(model.cfg.n_layer))
    assert all(block.cross is not None for block in model.blocks)


def test_reader_reranking_selects_top_e_stably():
    candidates = np.array([[10, 11, 12, 13], [20, 21, -1, 23]])
    scores = np.array([[0.1, 0.9, 0.9, 0.2], [3.0, 2.0, 99.0, 4.0]])
    got = rerank_candidates(candidates, scores, E=2)
    assert np.array_equal(got, [[11, 12], [23, 20]])


class _FakeIndex:
    device = torch.device("cpu")
    value_len = 3

    def __init__(self):
        self.calls = []

    def search(self, q, k, level="L0", q_doc=None, expansion=0):
        self.calls.append((q.clone(), level, None if q_doc is None else np.asarray(q_doc).copy()))
        return torch.arange(k).repeat(len(q), 1)

    def _windows(self, ids, length):
        ids = np.asarray(ids)
        return np.repeat((ids[:, None] % 7) + 1, length, axis=1).astype(np.int64)


class _RecordingReader(nn.Module):
    def __init__(self, vocab=64):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.vocab = vocab
        self.calls = []

    def forward(self, x, neighbors=None):
        self.calls.append((x.detach().clone(), neighbors.detach().clone()))
        logits = torch.zeros(len(x), x.shape[1], self.vocab, device=x.device) + self.anchor
        logits[..., 1] = 4.0
        return logits


def test_prefix_only_candidates_and_teacher_scores_ignore_suffix():
    index = _FakeIndex()
    x = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [0, 2, 3, 4, 5, 6, 7, 8],
    ])
    changed = x.copy()
    changed[:, 4:] += 20
    source = np.array([7, 8])

    first = prefix_candidates(index, x, R=3, prefix=4, candidate_bs=1, q_doc=source)
    second = prefix_candidates(index, changed, R=3, prefix=4, candidate_bs=2, q_doc=source)
    assert np.array_equal(first, second)
    assert all(call[0].shape[1] == 4 and call[1] == "L2" for call in index.calls)
    assert np.array_equal(index.calls[0][2], [7])

    model = _RecordingReader()
    scores = reader_prefix_scores(model, x, first, index, prefix=4, reader_bs=2, device="cpu")
    scores_changed = reader_prefix_scores(model, changed, first, index, prefix=4, reader_bs=2, device="cpu")
    assert np.array_equal(scores, scores_changed)
    assert all(q.shape[1] == 3 and len(q) <= 2 for q, _ in model.calls)
    assert all(neigh.shape[2] == 1 for _, neigh in model.calls)


def test_reader_window_nll_scores_only_after_prefix():
    index = _FakeIndex()
    model = _RecordingReader(vocab=8)
    # Prefix targets differ in difficulty, but every post-prefix target is identical.
    x = np.array([
        [0, 1, 1, 1, 1, 1, 1],
        [0, 2, 2, 2, 1, 1, 1],
    ])
    nll = reader_window_nll(
        model, x, np.array([[0], [1]]), index, prefix=4, reader_bs=1, device="cpu",
    )
    assert nll[0] == pytest.approx(nll[1])
    assert all(len(q) == 1 for q, _ in model.calls)


def test_paired_nll_gate_uses_per_window_differences():
    baseline = np.array([1.0, 3.0, 8.0, 10.0])
    reranked = baseline - np.array([0.04, 0.06, 0.08, 0.06])
    gate = paired_nll_gate(baseline, reranked, threshold=0.05, n_boot=2000, seed=3)
    assert gate["improvement"] == pytest.approx(0.06)
    assert gate["pass"] is True
    assert gate["ci_low"] <= gate["improvement"] <= gate["ci_high"]
    assert paired_nll_gate(baseline, reranked, threshold=0.07, n_boot=100, seed=3)["pass"] is False


def test_store_swap_gate_compares_wikipedia_evidence_to_fineweb_evidence():
    fineweb = np.array([4.1, 4.3, 4.2])
    wikipedia = fineweb - 0.08
    stores = {
        "fineweb": {"per_window_nll": {"reranked": fineweb.tolist()}},
        "wikipedia": {"per_window_nll": {"reranked": wikipedia.tolist()}},
    }
    gate = store_swap_gate(stores, threshold=0.05, n_boot=200, seed=1)
    assert gate["pass"] is True
    assert gate["improvement"] == pytest.approx(0.08)
    assert gate["fineweb_store_nll"] == pytest.approx(fineweb.mean())
    assert gate["wikipedia_store_nll"] == pytest.approx(wikipedia.mean())
