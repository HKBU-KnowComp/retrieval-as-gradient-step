import numpy as np

from npscale.realtext import SP
from npscale.rt_facts import answer_scores, sequences, summarize


def _items():
    return [{"prop": "sport", "s_pop": 50, "prompt": "a", "prompt_ids": [SP["bos"], 5, 6],
             "cand_ids": [[7], [8, 9]]},
            {"prop": "color", "s_pop": 5000, "prompt": "b", "prompt_ids": [SP["bos"], 5],
             "cand_ids": [[10, 11, 12], [13]]}]


def test_sequences_mask_prompt_evidence_and_answer_targets():
    x, ev, ans = sequences(_items())
    assert x.shape == (4, 5)
    assert x[1].tolist() == [SP["bos"], 5, 6, 8, 9]
    assert x[3].tolist() == [SP["bos"], 5, 13, SP["pad"], SP["pad"]]
    assert ev[0].tolist() == [True, True, False, False]
    assert ans[1].tolist() == [False, False, True, True]
    assert ans[2].tolist() == [False, True, True, True]
    assert not (ev & ans).any()
    for r in range(4):
        assert (x[r, 1:][ans[r]] != SP["pad"]).all()


def test_answer_scores_and_summary_pick_the_highest_candidate():
    items = _items()
    x, ev, ans = sequences(items)
    lp = np.full(ans.shape, -1.0)
    lp[1] = -0.1
    s, m = answer_scores(lp, ans, 2)
    assert np.allclose(s, [[-1.0, -0.2], [-3.0, -1.0]])
    assert np.allclose(m, [[-1.0, -0.1], [-1.0, -1.0]])
    good = np.where(ans, -0.1, -5.0)
    good[[1, 3]] = -5.0
    out, acc, nll = summarize({"none": (s, m), "knn_fixed": answer_scores(good, ans, 2)}, items, 50)
    assert out["acc"] == {"none": 0.0, "knn_fixed": 1.0}
    assert out["per_relation"]["sport"]["n"] == 1
    assert set(out["per_popularity"]) == {"[0,100)", "[1000,10000)"}
    assert np.allclose(nll["knn_fixed"], [0.1, 0.3])
