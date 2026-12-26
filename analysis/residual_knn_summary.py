"""Ablation ladder from kNN-LM towards a gradient step (npscale.residual_knn): test-half NLL change from
the plain model for kNN-LM and each logit-space variant, with temperature and strength chosen on the
tuning half (window split as in rt_baselines) for each evaluation set and store, plus the same
settings carried from the in-domain set to the others.

    python analysis/residual_knn_summary.py --runs qwen3_1.7B_base rt2B_r85M_s0
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npscale.clusterbma import fixed_share_logprobs  # noqa: E402
from npscale.mixvariants import group_prior  # noqa: E402
from npscale.rt_evidence import paired_ci  # noqa: E402

FAMILIES = ("knn", "onehot", "residual", "spread", "resspread")
OWN = {"wikipedia": "wikipedia_val", "wiki20M": "wikipedia_val", "code": "code_val", "code20M": "code_val",
       "fineweb": "fineweb_val"}


def window_nll(lp, rows):
    lp = lp[rows].astype(np.float64)
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0).sum(1) / m.sum(1)


def docs_in_context(run, ev, store, test):
    """Test-half NLL of the same documents read in context (MoRS over the plain model and 16 documents,
    as in docstore_summary), from the knn_bma log-probs, or None."""
    for f in ("domain_s20M_lps.npz", "knn_bma_dense_lps.npz"):
        p = os.path.join(ROOT, "runs", run, f)
        if not os.path.exists(p):
            continue
        z = np.load(p)
        if f"{ev}__{store}__docs" not in z.files:
            continue
        base, docs = z[f"{ev}__{store}__base"], list(z[f"{ev}__{store}__docs"])
        avg = fixed_share_logprobs([base] + docs, 0.01, group_prior(len(docs), 0, w_none=0.5, w_docs=0.5))
        return window_nll(avg, test)
    return None


STORE_FILES = {"fineweb": "fineweb_train.npz", "wikipedia": "wiki_store.npz", "code": "code_store.npz",
               "wiki20M": "wiki_extra_20M.npz", "code20M": "code_extra_20M.npz"}
EVAL_FILES = {"fineweb_val": "fineweb_val.npz", "wikipedia_val": "wiki_val.npz", "code_val": "code_val.npz"}
_targets, _unigram = {}, {}


def unigram_control(run, ev, store, plain, tune, test, n, Q=257, store_tokens=2e7,
                    lams=(0.01, 0.02, 0.05, 0.1, 0.25)):
    """Smoothing without retrieval: (1 - lam) p_LM + lam * unigram of the store's first 20M tokens."""
    from npscale.rt_evidence import eval_windows_q
    from npscale.realtext import load_corpus
    data = os.path.join(ROOT, "data", "rt_qwen3" if run.startswith("qwen") else "rt")
    if (data, ev) not in _targets:
        _targets[(data, ev)] = eval_windows_q(load_corpus(os.path.join(data, EVAL_FILES[ev])), n, Q)[0][:, 1:]
    if (data, store) not in _unigram:
        tok = np.asarray(load_corpus(os.path.join(data, STORE_FILES[store])).tokens[:int(store_tokens)])
        c = np.bincount(tok.astype(np.int64)).astype(np.float64) + 0.5
        _unigram[(data, store)] = c / c.sum()
    y, u = _targets[(data, ev)], _unigram[(data, store)]
    uy = u[np.minimum(y, len(u) - 1)]
    pl = np.exp(plain.astype(np.float64))
    mixes = {lam: np.log((1 - lam) * pl + lam * uy) for lam in lams}
    best = min(mixes, key=lambda lam: window_nll(mixes[lam], tune).mean())
    return window_nll(mixes[best], test)


def summarize(path, run):
    z = np.load(path)
    groups = defaultdict(dict)
    for k in z.files:
        ev, store, name = k.split("__")
        groups[(ev, store)][name] = z[k]
    res, tuned = {}, {}
    for (ev, store), arms in groups.items():
        n = len(arms["plain"])
        perm = np.random.default_rng(0).permutation(n)
        tune, test = np.sort(perm[:n // 2]), np.sort(perm[n // 2:])
        plain_tune, plain_test = window_nll(arms["plain"], tune), window_nll(arms["plain"], test)
        row = {"plain": float(plain_test.mean())}
        for fam in FAMILIES:
            cands = [k for k in arms if k.startswith(fam + "_T")]
            if not cands:
                continue
            best = min(cands, key=lambda k: window_nll(arms[k], tune).mean())
            tuned[(ev, store, fam)] = best
            row[fam] = {"setting": best, **paired_ci(window_nll(arms[best], test), plain_test)}
        if "@" not in store:
            row["unigram"] = paired_ci(unigram_control(run, ev, store, arms["plain"], tune, test, n), plain_test)
        ctx = docs_in_context(run, ev, store.split("@")[0], test)
        if ctx is not None:
            row["docs_ctx"] = paired_ci(ctx, plain_test)
        res[f"{ev}/{store}"] = row
    # settings tuned on the store's own domain, applied to the other evaluation sets
    for (ev, store), arms in groups.items():
        own = OWN.get(store.split("@")[0])
        if own is None or own == ev or (own, store, "knn") not in tuned:
            continue
        n = len(arms["plain"])
        test = np.sort(np.random.default_rng(0).permutation(n)[n // 2:])
        plain_test = window_nll(arms["plain"], test)
        res[f"{ev}/{store}"]["carried"] = {
            fam: paired_ci(window_nll(arms[tuned[(own, store, fam)]], test), plain_test)
            for fam in FAMILIES if (own, store, fam) in tuned}
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["qwen3_1.7B_base", "rt2B_r85M_s0"])
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "residual_knn_summary.json"))
    a = p.parse_args(argv)
    out = {}
    for run in a.runs:
        out[run] = {}
        for f in ("residual_knn.npz", "residual_knn_docs.npz"):
            path = os.path.join(ROOT, "runs", run, f)
            if os.path.exists(path):
                out[run].update(summarize(path, run))
        for key, row in out[run].items():
            cells = " ".join(f"{f} {row[f]['diff']:+.4f}" for f in ("unigram",) + FAMILIES + ("docs_ctx",) if f in row)
            car = row.get("carried")
            extra = (" | carried " + " ".join(f"{f} {v['diff']:+.4f}" for f, v in car.items())) if car else ""
            print(f"{run:18s} {key:28s} plain {row['plain']:.3f} | {cells}{extra}")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
