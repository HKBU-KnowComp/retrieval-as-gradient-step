"""Weighting schemes for averaging a reader over {no evidence, document sets, kNN-LM} hypotheses.

Every scheme maps per-position log-probabilities of each hypothesis, (H, n, T) with NaN at
non-target positions, to (n, T) mixture log-probabilities. Two oracles bound what any
weighting can reach: the best single hypothesis per sequence (``oracle_sequence``, the
limit of sequence-level averaging) and the best hypothesis per token (``oracle_token``,
not attainable by a causal mixture).
"""
import numpy as np

from .clusterbma import fixed_share_logprobs, online_mixture_logprobs

ALPHAS = (0.001, 0.01, 0.05)


def group_prior(n_docs, n_knn, w_none=1 / 3, w_docs=1 / 3, w_knn=1 / 3):
    """Log prior over [none] + docs + knn that splits each group's mass evenly inside the group."""
    parts = [np.log([w_none])]
    if n_docs:
        parts.append(np.full(n_docs, np.log(w_docs / n_docs)))
    if n_knn:
        parts.append(np.full(n_knn, np.log(w_knn / n_knn)))
    return np.concatenate(parts)


def oracle_sequence(lps, keep):
    """Per sequence, the hypothesis with the highest log-likelihood on the kept positions."""
    H = np.asarray(lps, dtype=np.float64)
    tot = np.where(keep[None], np.nan_to_num(H, nan=0.0), 0.0).sum(2)
    return H[tot.argmax(0), np.arange(H.shape[1])]


def oracle_token(lps):
    return np.max(np.asarray(lps, dtype=np.float64), axis=0)


def variants(base, docs, knn, keep, alphas=ALPHAS):
    """{name: (n, T) log-probs}. ``keep`` (n, T) marks scored positions for the sequence oracle."""
    docs, knn = list(docs), list(knn)
    out = {"none": np.asarray(base, dtype=np.float64)}
    if docs:
        out["docs"] = online_mixture_logprobs([base] + docs)
    if knn:
        out["knn"] = online_mixture_logprobs([base] + knn)
    allh = [base] + docs + knn
    if docs and knn:
        out["docs+knn"] = online_mixture_logprobs(allh)
        prior = group_prior(len(docs), len(knn))
        out["docs+knn_grouped"] = online_mixture_logprobs(allh, prior)
        for a in alphas:
            out[f"docs+knn_grouped_share{a}"] = fixed_share_logprobs(allh, a, prior)
    if knn:
        for a in alphas:
            out[f"knn_share{a}"] = fixed_share_logprobs([base] + knn, a)
    out["oracle_sequence"] = oracle_sequence(allh, keep)
    out["oracle_token"] = oracle_token(allh)
    return out
