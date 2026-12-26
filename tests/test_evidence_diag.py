import numpy as np
import torch

from npscale.evidence_diag import (
    HYBRID_FEATURE_NAMES,
    _select_hybrid,
    balanced_hybrid_weights,
    counterfactual_knn_predictions,
    ending_ngram_seen,
    exact_predictive_metrics,
    hybrid_confidence_features,
    hybrid_knn_predictions,
    knn_target_mass,
    paired_bootstrap_summary,
)


def test_ending_ngram_seen():
    query = np.arange(12)
    evidence = [np.concatenate([np.arange(8), np.array([99, 98])])]
    got = ending_ngram_seen(query, evidence, n=8)
    assert len(got) == len(query) - 1
    assert got[:6].tolist() == [False] * 6
    assert got[6]
    assert not got[7:].any()


def test_knn_target_mass_and_tiling():
    keys = torch.tensor([[0.0], [1.0], [3.0]])
    vals = torch.tensor([4, 5, 4])
    q = torch.tensor([[0.0], [2.9]])
    target = torch.tensor([4, 4])
    got = knn_target_mass(
        q, keys, vals, target, k=2, temps=[0.5, 2.0], distance_budget=3
    )
    assert got.shape == (2, 2)
    # The nearest value is the target for both queries; lowering temperature
    # therefore gives it more mass. A tiny budget also exercises tiled search.
    assert torch.all(got[0] > got[1])
    assert torch.all((got >= 0) & (got <= 1))


def test_counterfactual_knn_separates_retrieval_and_aggregation():
    q_hidden = torch.tensor([[0.0]])
    q_posterior = torch.tensor([[0.0, 1.0]])
    key_hidden = torch.tensor([[0.0], [10.0]])
    key_posterior = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    # Deliberately make each observed target disagree with its exact posterior.
    key_values = torch.tensor([1, 0])
    got = counterfactual_knn_predictions(
        q_hidden, q_posterior, key_hidden, key_posterior, key_values,
        k=1, temperature=1.0, distance_budget=1,
    )
    torch.testing.assert_close(got["hidden_l2__hard_vote"], torch.tensor([[0.0, 1.0]]))
    torch.testing.assert_close(
        got["hidden_l2__posterior_mixture"], torch.tensor([[1.0, 0.0]])
    )
    torch.testing.assert_close(
        got["posterior_hellinger__hard_vote"], torch.tensor([[1.0, 0.0]])
    )
    torch.testing.assert_close(
        got["posterior_hellinger__posterior_mixture"], torch.tensor([[0.0, 1.0]])
    )


def test_exact_predictive_metrics_reports_missing_mass_and_confidence():
    exact = torch.tensor([[0.25, 0.75], [1.0, 0.0]])
    predicted = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    got = exact_predictive_metrics(exact, predicted)
    assert got["tokens"] == 2
    assert got["top1_disagreement"] == 0.5
    assert got["missing_posterior_mass"] == 0.375
    assert got["exact_predictive_kl"] > 0
    assert got["posterior_distortion"] > 0
    assert got["confidence"]["predicted_mean_max_probability"] == 1.0


def test_hybrid_knn_predictions_are_tiled_and_report_exact_matches():
    keys = torch.tensor([[0.0], [2.0], [4.0]])
    vals = torch.tensor([1, 1, 1])
    query = torch.tensor([[0.0], [3.9]])
    predictions, stats = hybrid_knn_predictions(
        query, keys, vals, k=2, temperatures=[0.1, 2.0],
        vocab_size=4, distance_budget=3,
    )
    assert set(predictions) == {0.1, 2.0}
    for probability in predictions.values():
        torch.testing.assert_close(probability.sum(1), torch.ones(2))
    assert stats["exact_match_mask"].tolist() == [True, False]
    assert stats["nearest_distance"][0] == 0
    assert torch.all(stats["distance_margin"] >= 0)
    # Both nearest neighbors have value 1, so aggregation preserves all mass.
    torch.testing.assert_close(predictions[0.1][:, 1], torch.ones(2))


def test_hybrid_features_include_both_branch_confidences():
    p_setx = torch.tensor([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])
    p_knn = torch.tensor([[0.0, 0.9, 0.1], [0.6, 0.3, 0.1]])
    got = hybrid_confidence_features(
        p_setx,
        p_knn,
        {
            "nearest_distance": torch.tensor([0.0, 2.0]),
            "distance_margin": torch.tensor([1.0, 3.0]),
            "exact_match_mask": torch.tensor([True, False]),
        },
    )
    assert got.shape == (2, len(HYBRID_FEATURE_NAMES))
    torch.testing.assert_close(got[:, :2], torch.tensor([[0.0, 1.0], [2.0, 3.0]]))
    torch.testing.assert_close(got[:, 3], torch.tensor([0.9, 0.6]))
    torch.testing.assert_close(got[:, 5], torch.tensor([0.8, 0.7]))
    torch.testing.assert_close(got[:, 6], torch.ones(2))
    torch.testing.assert_close(got[:, 7], torch.tensor([1.0, 0.0]))


def test_balanced_hybrid_weights_equalize_nonempty_groups():
    seen = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool)
    eligible = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool)
    exact = torch.tensor([1, 0, 0, 0, 0, 1, 0, 0], dtype=torch.bool)
    weight = balanced_hybrid_weights(seen, eligible, exact)
    masks = (
        exact,
        eligible & seen & ~exact,
        eligible & ~seen & ~exact,
        ~eligible & ~exact,
    )
    group_mass = torch.stack([weight[mask].sum() for mask in masks])
    torch.testing.assert_close(group_mass, group_mass[0].expand_as(group_mass))
    torch.testing.assert_close(weight.sum(), torch.tensor(float(len(weight))))


def test_hybrid_selection_uses_validation_nll_only():
    n = 8
    target = torch.zeros(n, dtype=torch.long)
    setx = torch.tensor([[0.6, 0.4]]).repeat(n, 1)
    validation = {
        "setx": setx,
        "target": target,
        "seen8": torch.tensor([1, 1, 0, 0, 1, 0, 0, 0], dtype=torch.bool),
        "eligible8": torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.bool),
        "exact": torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool),
        "nearest_distance": torch.arange(n, dtype=torch.float32),
        "distance_margin": torch.ones(n),
        "knn": {
            0.5: torch.tensor([[0.9, 0.1]]).repeat(n, 1),
            2.0: torch.tensor([[0.4, 0.6]]).repeat(n, 1),
        },
        "condition_counts": {"oracle": 4, "query_stored": 4},
    }
    gate, selection = _select_hybrid(
        validation, temperatures=[0.5, 2.0], lambdas=[0.0, 0.5, 1.0],
        regularization=1e-3, max_iter=10,
    )
    assert selection["temperature"]["selected"] == 0.5
    assert selection["fixed_lambda"]["selected"] == 1.0
    assert selection["gate"]["feature_names"] == list(HYBRID_FEATURE_NAMES)
    assert torch.isfinite(gate(torch.zeros(1, len(HYBRID_FEATURE_NAMES)))).all()


def test_paired_bootstrap_flags_only_supported_regressions():
    regression = paired_bootstrap_summary(
        np.full(32, 0.1), seed=3, n_boot=100
    )
    assert regression["statistically_supported_regression"]
    assert regression["ci_lower"] > 0
    improvement = paired_bootstrap_summary(
        np.full(32, -0.1), seed=3, n_boot=100
    )
    assert not improvement["statistically_supported_regression"]
    assert improvement["ci_upper"] < 0
