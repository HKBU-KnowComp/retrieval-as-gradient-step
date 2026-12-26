import numpy as np
import torch

from npscale.clusterbma import (
    ClusterNgramLM,
    context_codes,
    fixed_share_logprobs,
    online_mixture_logprobs,
    paired_bootstrap,
    segment_sums,
    spherical_kmeans,
    terminal_sequence,
)


def test_terminal_sequence_drops_specials_and_shifts_ids():
    assert terminal_sequence([0, 3, 1, 2, 4, 6], 3).tolist() == [2, 0, 1]


def test_context_codes_are_base_v_windows():
    assert context_codes([0, 1, 2, 1], 2, 3).tolist() == [1, 5, 7]
    assert len(context_codes([0, 1], 3, 3)) == 0


def test_single_hypothesis_mixture_is_identity():
    lp = np.log(np.random.default_rng(0).uniform(0.1, 0.9, (1, 2, 5)))
    lp[0, 1, 3:] = np.nan
    mix = online_mixture_logprobs(lp)
    assert np.allclose(np.nan_to_num(mix), np.nan_to_num(lp[0]))
    assert np.array_equal(np.isnan(mix), np.isnan(lp[0]))


def test_mixture_weight_at_t_ignores_token_t_and_later():
    rng = np.random.default_rng(1)
    lp = np.log(rng.uniform(0.05, 0.95, (3, 1, 8)))
    base = online_mixture_logprobs(lp)
    changed = lp.copy()
    changed[:, :, 5:] = np.log(rng.uniform(0.05, 0.95, (3, 1, 3)))
    after = online_mixture_logprobs(changed)
    assert np.allclose(base[:, :5], after[:, :5])


def test_mixture_tracks_the_better_hypothesis():
    good = np.full((1, 200), np.log(0.9))
    bad = np.full((1, 200), np.log(0.1))
    mix = online_mixture_logprobs(np.stack([bad, good]))
    total = -mix.sum()
    assert total <= -good.sum() + np.log(2) + 1e-9


def test_fixed_share_without_sharing_equals_bayesian_mixture():
    rng = np.random.default_rng(2)
    lp = np.log(rng.uniform(0.05, 0.95, (4, 3, 12)))
    lp[:, 1, :3] = np.nan
    prior = np.log([0.4, 0.3, 0.2, 0.1])
    a = online_mixture_logprobs(lp, prior)
    b = fixed_share_logprobs(lp, 0.0, prior)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(b))


def test_fixed_share_recovers_after_a_switch():
    first = np.concatenate([np.full(100, np.log(0.9)), np.full(100, np.log(0.1))])
    second = first[::-1].copy()
    lp = np.stack([first, second])[:, None]
    bayes = -online_mixture_logprobs(lp)[0, 100:].sum()
    share = -fixed_share_logprobs(lp, 0.01)[0, 100:].sum()
    assert share < bayes - 50


def test_segment_sums_match_score_segment_positions():
    lp = np.log(np.full((1, 10), 0.5))
    s, n = segment_sums(lp, start=4, end=7)
    assert n.tolist() == [3]
    assert np.isclose(s[0], 3 * np.log(2))


def test_cluster_lm_prefers_the_generating_cluster():
    rng = np.random.default_rng(0)
    a = [np.tile([0, 1, 2], 40) for _ in range(4)]
    b = [rng.integers(0, 3, 120) for _ in range(4)]
    lm = ClusterNgramLM(a + b, [0] * 4 + [1] * 4, 2, V=3, orders=(2, 4))
    assert int(lm.loglik(np.tile([0, 1, 2], 10)).argmax()) == 0


def test_spherical_kmeans_separates_clear_groups():
    torch.manual_seed(0)
    x = torch.cat([torch.tensor([[1.0, 0.0]]).repeat(20, 1), torch.tensor([[0.0, 1.0]]).repeat(20, 1)])
    x = torch.nn.functional.normalize(x + 0.01 * torch.randn_like(x), dim=1)
    assign = spherical_kmeans(x, 2, iters=5, seed=0, chunk=7)
    assert len(set(assign[:20])) == 1 and len(set(assign[20:])) == 1 and assign[0] != assign[20]


def test_paired_bootstrap_detects_consistent_gain():
    n = np.full(100, 10.0)
    a = np.full(100, 9.0) + np.random.default_rng(0).normal(0, 0.1, 100)
    b = np.full(100, 10.0)
    out = paired_bootstrap(a, b, n, n_boot=200)
    assert out["ci95"][1] < 0 and np.isclose(out["diff"], (a.sum() - b.sum()) / n.sum())
