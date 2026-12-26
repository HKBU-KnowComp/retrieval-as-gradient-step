import numpy as np
import pytest
import torch

from npscale.cfg import Grammar


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("seed", [0, 1])
def test_prefix_probability_identity(seed):
    """P(prefix x) = sum_v P(prefix x v) + P(x exactly), and P(empty-free prefix of length 1) sums to 1."""
    rng = np.random.default_rng(seed)
    g = Grammar.random(rng)
    V = g.vocab
    first = g.prefix_logprob([[v] for v in range(1, V + 1)])
    assert abs(np.exp(first).sum() - 1) < 1e-9
    for s in g.sample_many(rng, 4):
        for n in [1, 5, 20, len(s) - 1, len(s)]:
            x = list(s[:n])
            lhs = np.exp(g.prefix_logprob([x])[0])
            ext = np.exp(g.prefix_logprob([x + [v] for v in range(1, V + 1)]))
            exact = np.exp(g.inside_logprob([x])[0])
            assert np.isclose(lhs, ext.sum() + exact, rtol=1e-8), (n, lhs, ext.sum(), exact)
        assert g.prefix_logprob([list(s)])[0] >= g.inside_logprob([list(s)])[0] - 1e-9


def test_next_token_posterior_empty_prefix_and_eos_cpu():
    g = Grammar([[[[0], [1]]]], n_terminals=2)
    eos = g.vocab + 1
    got = g.next_token_posterior(
        [[], [1], [2], [1, eos]], device="cpu", batch_size=2, scale=1.0
    )
    np.testing.assert_allclose(got[0], [0.5, 0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(got[1], [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(got[2], [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(got[3], [0.0, 0.0, 1.0], atol=1e-12)
    assert g.prefix_logprob([[]], device="cpu", scale=1.0)[0] == 0.0
    with pytest.raises(ValueError, match="EOS"):
        g.next_token_posterior([[eos, 1]], device="cpu", scale=1.0)


def test_emit_aware_prefix_and_next_token_posterior_cpu():
    g = Grammar([[[[0]]]], n_terminals=1, emit=[[0.25, 0.75]])
    got = g.next_token_posterior([[], [1], [2]], device="cpu", scale=1.0)
    np.testing.assert_allclose(got[0], [0.25, 0.75, 0.0], atol=1e-12)
    np.testing.assert_allclose(got[1:], [[0.0, 0.0, 1.0]] * 2, atol=1e-12)
    lp = g.prefix_logprob([[1], [2]], device="cpu", scale=1.0)
    np.testing.assert_allclose(np.exp(lp), [0.25, 0.75], atol=1e-12)
