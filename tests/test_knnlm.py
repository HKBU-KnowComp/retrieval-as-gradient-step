import torch

from npscale.knnlm import (
    KNNLM,
    confidence_features,
    fit_logistic_gate,
    mix_probabilities,
    sq_norms,
)


def _knn(keys, vals, docs, k=2, vocab=4):
    knn = KNNLM.__new__(KNNLM)
    knn.keys = torch.as_tensor(keys, dtype=torch.float16)
    knn.vals = torch.as_tensor(vals, dtype=torch.long)
    knn.docs = torch.as_tensor(docs, dtype=torch.long)
    knn.knorm = sq_norms(knn.keys)
    knn.proj = None
    knn.k = k
    knn.temp = 1.0
    knn.lam = 0.25
    knn.vocab = vocab
    knn.exact_match_eps = 1e-6
    return knn


def test_confidence_statistics_have_per_query_shapes():
    knn = _knn([[0.0], [1.0], [3.0]], [0, 1, 1], [0, 1, 2])
    query = torch.tensor([[0.0], [2.0]])

    dist, idx, search_stats = knn.search(query, return_stats=True)
    probs, stats = knn.aggregate(dist, idx, return_stats=True)

    assert probs.shape == (2, 4)
    for name in (
        "nearest_distance",
        "distance_margin",
        "knn_entropy",
        "knn_max_vote",
        "exact_match_mask",
    ):
        assert stats[name].shape == (2,)
        assert search_stats[name].shape == (2,)
    assert stats["exact_match_mask"].tolist() == [True, False]
    assert confidence_features(stats).shape == (2, 4)
    torch.testing.assert_close(probs.sum(1), torch.ones(2))


def test_logistic_gate_is_bounded_and_fits_frozen_branches():
    features = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]], requires_grad=True)
    reader = torch.tensor(
        [[0.99, 0.01], [0.99, 0.01], [0.01, 0.99], [0.01, 0.99]],
        requires_grad=True,
    )
    knn = torch.tensor(
        [[0.01, 0.99], [0.01, 0.99], [0.99, 0.01], [0.99, 0.01]],
        requires_grad=True,
    )
    target = torch.tensor([0, 0, 0, 0])

    gate = fit_logistic_gate(
        features,
        reader,
        knn,
        target,
        sample_weight=torch.tensor([1.0, 2.0, 1.0, 2.0]),
        regularization=1e-3,
        max_iter=50,
    )
    values = gate(features.detach())

    assert torch.all((values >= 0) & (values <= 1))
    assert values[:2].max() < values[2:].min()
    assert features.grad is None
    assert reader.grad is None
    assert knn.grad is None


def test_mixture_normalizes_and_exact_match_bypasses_gate():
    reader = torch.tensor([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
    knn = torch.tensor([[0.1, 0.8, 0.1], [0.6, 0.1, 0.3]])
    gate = torch.tensor([0.25, 0.75])

    mixed = mix_probabilities(
        reader, knn, gate, exact_match_mask=torch.tensor([True, False])
    )

    torch.testing.assert_close(mixed.sum(1), torch.ones(2))
    assert torch.equal(mixed[0], knn[0])
    torch.testing.assert_close(mixed[1], 0.25 * reader[1] + 0.75 * knn[1])


def test_knnlm_mix_exact_match_bypass_is_knn_identity():
    knn = _knn([[0.0], [1.0]], [1, 2], [0, 1])
    query = torch.tensor([[0.0]])
    logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])

    expected = knn.p_knn(query)
    mixed, stats = knn.mix(
        logits,
        query,
        gate=torch.tensor([0.0]),
        exact_match_bypass=True,
        return_stats=True,
    )

    assert stats["exact_match_mask"].item()
    assert torch.equal(mixed, expected)


def test_search_excludes_all_keys_from_query_document():
    knn = _knn(
        [[0.0], [0.01], [0.02], [2.0]],
        [0, 0, 1, 2],
        [7, 7, 7, 8],
        k=1,
    )

    dist, idx = knn.search(torch.tensor([[0.0]]), exclude_doc=torch.tensor([7]))

    assert idx.item() == 3
    assert knn.docs[idx].item() == 8
    torch.testing.assert_close(dist, torch.tensor([[4.0]]))
