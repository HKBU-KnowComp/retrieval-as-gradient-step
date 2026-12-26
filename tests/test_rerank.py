import json

import numpy as np
import torch

from npscale.datastore import Corpus
from npscale.rerank import atomic_dump_partial, expanded_query_features, rerank_top, score_segment
from npscale.theory import prefix_query_ids


class LengthCorpus:
    def __init__(self, lengths):
        self._lengths = np.asarray(lengths)

    def lengths(self):
        return self._lengths


def test_ceiling_prefix_filter_excludes_eos_and_short_queries():
    # A valid n-token grammar prefix needs BOS + n tokens + EOS in the stored document.
    corpus = LengthCorpus([65, 66, 67, 130])
    assert prefix_query_ids(corpus, np.arange(4), 64).tolist() == [1, 2, 3]
    assert prefix_query_ids(corpus, np.arange(4), 128).tolist() == [3]


def test_query_expansion_averages_first_pass_documents():
    q = torch.tensor([[1.0, 0.0]])
    keys = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    out = expanded_query_features(q, keys, np.array([[0, 1]]), 1).float()
    expected = torch.tensor([[2 ** -0.5, 2 ** -0.5]])
    assert torch.allclose(out, expected, atol=5e-4)


def test_rerank_is_limited_to_top_r_candidates():
    candidates = np.array([[10, 11, 12, 13]])
    scores = np.array([[0.1, 0.2, 100.0, 200.0]])
    assert rerank_top(candidates, scores, R=2, k=2).tolist() == [[11, 10]]


def test_partial_json_write_is_atomic(tmp_path):
    out = str(tmp_path / "result.json")
    atomic_dump_partial({"step": 1}, out)
    assert json.load(open(out + ".part")) == {"step": 1}
    assert not (tmp_path / "result.json").exists()


def test_segment_scoring_runs_on_cpu_and_keeps_only_requested_targets():
    docs = [np.array([0, 1, 2, 3, 4, 9], dtype=np.uint8)]
    corpus = Corpus(docs[0], np.array([0, len(docs[0])]), np.array([0], np.int32), vocab=8)

    class UniformReader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(()))

        def forward(self, x, neighbors=None):
            return torch.zeros(*x.shape, 12, device=x.device) + self.dummy

    nll, count = score_segment(
        UniformReader(), "setx", corpus, [0], [np.array([0])], corpus,
        start=2, end=4, tok_budget=1000, device="cpu",
    )
    assert count == 2
    assert np.isclose(nll, np.log(12))
