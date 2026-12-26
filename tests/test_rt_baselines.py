import numpy as np
import torch

from npscale.ann import IVFPQSearch, assign, kmeans
from npscale.rt_baselines import apply_adaptive, fit_adaptive, interp, tune_fixed, window_nll
from npscale.rt_sweep import knn_probs


class _Store:
    def __init__(self, keys, vals):
        self.keys, self.vals = keys, vals
        self.segs = [(keys[: len(keys) // 2], None), (keys[len(keys) // 2:], None)]


def test_kmeans_reduces_error_and_assigns_nearest_centroid():
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(8, 16, generator=g) * 10
    x = (centers[:, None] + 0.1 * torch.randn(8, 200, 16, generator=g)).reshape(-1, 16)
    c = kmeans(x, 32, iters=20)
    a = assign(x, c, max_elems=300 * len(c))
    assert torch.equal(a, torch.cdist(x, c).argmin(1))
    sse = ((x - c[a]) ** 2).sum()
    assert sse < 0.01 * ((x - x.mean(0)) ** 2).sum()


def test_ivfpq_with_refinement_matches_exact_neighbours():
    g = torch.Generator().manual_seed(1)
    keys = torch.randn(20000, 32, generator=g).half()
    store = _Store(keys, torch.zeros(len(keys), dtype=torch.int32))
    q = keys[:50].float() + 0.01 * torch.randn(50, 32, generator=g)
    ivf = IVFPQSearch(store, n_lists=64, m=8, nprobe=64, refine=8, n_train=20000, dev="cpu", add_bs=7000)
    d, i = ivf(q, 4)
    exact = ((keys.float()[None] - q[:, None]) ** 2).sum(-1)
    ed, ei = exact.topk(4, dim=1, largest=False)
    assert (i[:, 0] == ei[:, 0]).float().mean() == 1.0
    assert torch.allclose(d[:, 0], ed[:, 0], atol=1e-2)
    assert ivf.index.ntotal == len(keys)
    ivf.refine, ivf.index.nprobe = 0, 4
    assert ivf.flops_per_query() < 2.0 * 32 * len(keys)


def test_streaming_pq_store_matches_window_layout_and_finds_itself():
    from npscale.ann import StreamingPQStore, store_window_batches
    from npscale.datastore import Corpus
    from npscale.model import GPT, GPTConfig
    from npscale.realtext import random_projection
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50, n_layer=1, n_head=2, d_head=8, block_size=520)).eval()
    rng = np.random.default_rng(0)
    corpora = [Corpus(rng.integers(0, 50, n).astype(np.uint16), np.array([0, n]), np.zeros(1, np.int32), 50)
               for n in (3 * 512 + 7, 2 * 512 + 1)]
    windows = np.concatenate(list(store_window_batches(corpora, 4 * 512, 2)))
    assert windows.shape == (4, 513)
    assert np.array_equal(windows[3], corpora[1].tokens[:513])
    st = StreamingPQStore(model, corpora, 4 * 512, n_lists=4, m=4, nprobe=4, dim=16, n_train=4 * 512,
                          win_bs=3, dev="cpu")
    assert torch.equal(st.vals, torch.as_tensor(windows[:, 1:].reshape(-1).astype(np.int32)))
    assert torch.allclose(st.proj.float(), random_projection(16, 16).half().float())
    with torch.no_grad():
        _, h = model(torch.as_tensor(windows[:, :-1]), return_hidden=True)
    keys = (h.reshape(-1, 16).half() @ st.proj).float()
    q = keys[::37] + 0.01 * torch.randn(len(keys[::37]), 16)
    exact = torch.cdist(q, keys).argmin(1)
    _, i = st.search(q, 8)
    assert (i == exact[:, None]).any(1).float().mean() > 0.8


def test_knn_probs_features_do_not_depend_on_targets():
    vals = torch.tensor([1, 2, 1, 3], dtype=torch.int32)
    dist = torch.tensor([[0.5, 1.0, 2.0], [1.0, 1.0, 1.0]])
    idx = torch.tensor([[0, 1, 2], [3, 3, 3]])
    pk1, s1, f1 = knn_probs(vals, dist, idx, torch.tensor([1, 3]), [1.0])
    pk2, s2, f2 = knn_probs(vals, dist, idx, torch.tensor([2, 9]), [1.0])
    assert torch.equal(f1, f2) and s1 == s2
    assert torch.allclose(pk1[0, 1], torch.tensor(1.0)) and pk2[0, 1] == 0
    assert f1[0, 2] == 2 / 3 and f1[1, 2] == 1 / 3


def test_tuning_recovers_the_generating_interpolation():
    rng = np.random.default_rng(0)
    p_lm = rng.uniform(0.01, 0.5, (40, 30))
    pk = np.stack([rng.uniform(0, 1, p_lm.shape), np.where(rng.uniform(size=p_lm.shape) < 0.5, 0.9, 0.0)])
    lm = np.log(p_lm)
    lam, ti = tune_fixed(lm, pk, np.arange(40))
    assert ti in (0, 1) and 0.05 <= lam <= 0.95
    best = window_nll(interp(lm, pk[ti], lam), np.arange(40)).mean()
    for lam2 in (0.05, 0.5, 0.95):
        for t2 in (0, 1):
            assert best <= window_nll(interp(lm, pk[t2], lam2), np.arange(40)).mean() + 1e-12


def test_adaptive_lambda_beats_fixed_when_a_feature_predicts_knn_quality():
    rng = np.random.default_rng(0)
    n, T = 64, 50
    good = rng.uniform(size=(n, T)) < 0.5
    feat = np.stack([good + 0.1 * rng.normal(size=(n, T)), rng.normal(size=(n, T))], -1)
    lm = np.log(np.full((n, T), 0.1))
    pk = np.where(good, 0.95, 0.001)[None]
    rows = np.arange(n)
    lam, _ = tune_fixed(lm, pk, rows)
    params = fit_adaptive(lm, pk[0], feat, rows)
    fixed = window_nll(interp(lm, pk[0], lam), rows).mean()
    adaptive = window_nll(apply_adaptive(lm, pk[0], feat, params), rows).mean()
    assert adaptive < fixed - 0.1


def test_all_prior_puts_w_on_adaptive_and_sums_to_one():
    from npscale.rt_baselines import all_prior
    p = np.exp(all_prior(16, 4, 0.4))
    assert len(p) == 1 + 16 + 4 + 1
    assert np.isclose(p.sum(), 1.0) and np.isclose(p[-1], 0.4)
    assert np.isclose(p[1:17].sum(), 2 * p[0]) and np.isclose(p[17:21].sum(), p[0])
