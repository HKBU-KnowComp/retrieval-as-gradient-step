import numpy as np
import torch

from npscale.datastore import Corpus, NgramFeaturizer
from npscale.keydistill import (
    StudentKeys,
    build_candidate_sets,
    direct_search,
    distillation_loss,
    grammar_infonce_loss,
    listwise_kl_loss,
    ngram_features,
    sample_grammar_pairs,
    topk_overlap,
    truncate_query_corpus,
)


def tiny_corpus(docs, gid=None):
    docs = [np.asarray(d, dtype=np.uint8) for d in docs]
    lengths = np.asarray([len(d) for d in docs])
    return Corpus(
        np.concatenate(docs),
        np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        np.arange(len(docs), dtype=np.int32) if gid is None else np.asarray(gid, dtype=np.int32),
        vocab=8,
    )


def test_listwise_kl_and_pairwise_ranking_loss():
    teacher = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    assert listwise_kl_loss(teacher, teacher).item() < 1e-6
    assert listwise_kl_loss(-teacher, teacher).item() > 1.0
    good = distillation_loss(teacher, teacher, pairwise_weight=1.0)
    bad = distillation_loss(-teacher, teacher, pairwise_weight=1.0)
    assert good < bad


def test_prefix_features_are_invariant_to_later_tokens():
    corpus = tiny_corpus([[0, 1, 2, 3, 4, 9], [0, 1, 2, 3, 8, 7]])
    cut = truncate_query_corpus(corpus, [0, 1], P=4)
    assert cut.doc(0).tolist() == [0, 1, 2, 3]
    assert cut.doc(1).tolist() == [0, 1, 2, 3]
    ng = NgramFeaturizer(dim=32, ns=(2, 3), pad_id=11)
    feats = ngram_features(corpus, [0, 1], ng, P=4, device="cpu")
    assert torch.equal(feats[0], feats[1])


def test_top4_overlap_is_set_based():
    teacher = torch.tensor([[9.0, 8.0, 7.0, 6.0, 0.0]])
    reordered = torch.tensor([[6.0, 7.0, 8.0, 9.0, 0.0]])
    displaced = torch.tensor([[9.0, 8.0, 7.0, 0.0, 6.0]])
    assert topk_overlap(reordered, teacher, 4) == 1.0
    assert topk_overlap(displaced, teacher, 4) == 0.75


def test_direct_search_returns_exact_asymmetric_ranking():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    keys = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]])
    got = direct_search(q, keys, k=2, query_bs=1, document_bs=2)
    assert got.tolist() == [[0, 1], [2, 1]]


def test_source_document_is_excluded_from_search_and_candidates():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    keys = q.clone()
    got = direct_search(q, keys, k=1, exclude=[0, 1])
    assert got.tolist() == [[1], [0]]

    top = np.array([[0, 1, 2], [1, 0, 2]])
    cand = build_candidate_sets(top, n_docs=6, source_ids=[0, 1], n_top=2,
                                n_random=1, inbatch_ids=[0, 1],
                                n_inbatch=1, seed=3)
    assert cand.shape == (2, 4)
    assert 0 not in cand[0]
    assert 1 not in cand[1]
    assert all(len(set(row)) == len(row) for row in cand)


def test_student_training_scores_match_index_search():
    torch.manual_seed(0)
    for residual in (False, True):
        net = StudentKeys(16, 8, residual=residual)
        q, d = torch.randn(3, 16), torch.randn(3, 5, 16)
        scores = net.score(q, d)
        index = net.keys(q, "q")[:, None, :] @ net.keys(d.reshape(15, 16), "k").view(3, 5, -1).transpose(1, 2)
        assert torch.allclose(scores, index[:, 0], atol=1e-5)
        assert net.keys(q, "q").shape[1] == net.index_dim


def test_student_scores_are_not_bounded_by_cosine():
    torch.manual_seed(0)
    net = StudentKeys(16, 8, residual=False, init_scale=1.0)
    q, d = torch.randn(4, 16), torch.randn(4, 3, 16)
    teacher = torch.tensor([[40.0, 0.0, -40.0]] * 4)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        loss = listwise_kl_loss(net.score(q, d), teacher, 2.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    spread = net.score(q, d)
    assert net.log_scale.exp().item() > 2.0
    assert (spread[:, 0] - spread[:, 2]).min().item() > 2.0


def test_grammar_pairs_share_grammar_and_differ():
    gid = np.repeat(np.arange(6), 3)
    a, b, p = sample_grammar_pairs(gid, 4, [64, 128], np.random.default_rng(0))
    assert len(set(gid[a])) == 4
    assert np.all(gid[a] == gid[b]) and np.all(a != b)
    assert set(p) <= {0, 1}
    net = StudentKeys(16, 8, residual=True)
    loss = grammar_infonce_loss(net, torch.randn(4, 16), torch.randn(4, 16))
    assert torch.isfinite(loss)
