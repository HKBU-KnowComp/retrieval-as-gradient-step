"""Section-D diagnostics for oracle evidence models.

This compares a trained ``setx`` reader with a conventional token-level
kNN-LM whose keys are final hidden states from the frozen E=0 prefix model.
The two readers always receive the same evidence documents for a query.

    python -m npscale.evidence_diag \
        --setx-run ev_setx_E4_1.3M --out runs/evidence_diag.json

The output is checkpointed to ``<out>.part`` after each experiment.  Model
batches, evidence stores, and exact-L2 distance tiles are bounded separately
by ``--tok-budget``, ``--max-store-tokens``, and ``--distance-budget``.
"""
import argparse
from contextlib import nullcontext
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .data import random_grammars
from .diagnose import load_run
from .evidence import Evidence, build_inputs, choose_evidence, micro_batches, sample_corpus
from .knnlm import LogisticGate, mix_probabilities


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ending_ngram_seen(query, evidence, n=8):
    """For each next-token target, whether its ending n-gram occurs in evidence.

    ``query`` includes BOS/EOS, so result item ``t`` describes the target
    ``query[t + 1]``.  Targets before a complete n-gram are False; the
    evaluator excludes them from both the seen and novel slices.
    """
    query = np.asarray(query)
    seen = set()
    for doc in evidence:
        doc = np.asarray(doc)
        seen.update(tuple(doc[i:i + n]) for i in range(max(0, len(doc) - n + 1)))
    out = np.zeros(max(0, len(query) - 1), dtype=bool)
    for t in range(n - 2, len(query) - 1):
        out[t] = tuple(query[t - (n - 2):t + 2]) in seen
    return out


@torch.no_grad()
def knn_target_mass(q, keys, vals, target, k, temps, distance_budget=8_000_000):
    """Probability assigned to each target by fixed token-level kNN aggregation.

    Exact squared-L2 search is tiled over query positions.  Only target-token
    mass is returned; constructing a dense (positions x vocabulary) tensor is
    unnecessary for NLL evaluation.
    """
    if len(keys) == 0:
        raise ValueError("kNN evidence store has no target tokens")
    k = min(int(k), len(keys))
    if k <= 0:
        raise ValueError("k must be positive")
    temps = tuple(float(t) for t in temps)
    if any(t <= 0 for t in temps):
        raise ValueError("temperatures must be positive")
    step = max(1, int(distance_budget) // len(keys))
    out = torch.empty((len(temps), len(q)), dtype=torch.float32, device=q.device)
    kf = keys.float()
    kn = (kf * kf).sum(1)[None]
    for s in range(0, len(q), step):
        qf = q[s:s + step].float()
        dist = (qf * qf).sum(1, keepdim=True) + kn - 2 * (qf @ kf.T)
        d, idx = dist.topk(k, dim=1, largest=False)
        hit = vals[idx] == target[s:s + len(qf), None]
        for j, temp in enumerate(temps):
            out[j, s:s + len(qf)] = (F.softmax(-d / temp, 1) * hit).sum(1)
    return out


@torch.no_grad()
def hybrid_knn_predictions(q, keys, vals, k, temperatures, vocab_size,
                           distance_budget=8_000_000, exact_match_eps=1e-6):
    """Dense kNN distributions and observable retrieval statistics.

    Search is exact squared L2 and tiled by ``distance_budget``.  The returned
    distance statistics do not depend on temperature; vote entropy and maximum
    vote are computed later from each returned distribution.
    """
    q = torch.as_tensor(q)
    keys = torch.as_tensor(keys, device=q.device)
    vals = torch.as_tensor(vals, device=q.device, dtype=torch.long)
    if q.ndim != 2 or keys.ndim != 2 or q.shape[1] != keys.shape[1]:
        raise ValueError("query and key hidden states must be 2D with the same width")
    if len(keys) == 0 or len(vals) != len(keys):
        raise ValueError("a nonempty value is required for every key")
    if vocab_size < 1 or bool(((vals < 0) | (vals >= vocab_size)).any()):
        raise ValueError("values must index the vocabulary")
    temperatures = tuple(float(t) for t in temperatures)
    if k < 1 or distance_budget < 1 or any(t <= 0 for t in temperatures):
        raise ValueError("k, distance_budget, and temperatures must be positive")
    k = min(int(k), len(keys))
    step = max(1, int(distance_budget) // len(keys))
    predictions = {
        temp: torch.empty((len(q), vocab_size), device=q.device, dtype=torch.float32)
        for temp in temperatures
    }
    nearest = torch.empty(len(q), device=q.device, dtype=torch.float32)
    margin = torch.empty_like(nearest)
    kf = keys.float()
    kn = (kf * kf).sum(1)[None]
    for s in range(0, len(q), step):
        qf = q[s:s + step].float()
        dist = (
            (qf * qf).sum(1, keepdim=True) + kn - 2 * (qf @ kf.T)
        ).clamp_min_(0)
        d, idx = dist.topk(k, dim=1, largest=False)
        nearest[s:s + len(qf)] = d[:, 0]
        margin[s:s + len(qf)] = d[:, 1] - d[:, 0] if k > 1 else 0
        for temp in temperatures:
            p = predictions[temp][s:s + len(qf)]
            p.zero_()
            p.scatter_add_(1, vals[idx], F.softmax(-d / temp, dim=1))
    stats = {
        "nearest_distance": nearest,
        "distance_margin": margin,
        "exact_match_mask": nearest <= float(exact_match_eps),
    }
    return predictions, stats


HYBRID_FEATURE_NAMES = (
    "nearest_distance",
    "distance_margin",
    "knn_entropy",
    "knn_max_vote",
    "setx_entropy",
    "setx_probability_of_knn_top",
    "branch_agreement",
    "exact_match",
)


def hybrid_confidence_features(p_setx, p_knn, retrieval_stats):
    """Features available at inference time for the learned interpolation gate."""
    p_setx = torch.as_tensor(p_setx).float()
    p_knn = torch.as_tensor(p_knn, device=p_setx.device).float()
    if p_setx.shape != p_knn.shape or p_setx.ndim != 2:
        raise ValueError("setx and kNN probabilities must have the same 2D shape")
    nearest = torch.as_tensor(
        retrieval_stats["nearest_distance"], device=p_setx.device
    ).float()
    margin = torch.as_tensor(
        retrieval_stats["distance_margin"], device=p_setx.device
    ).float()
    exact = torch.as_tensor(
        retrieval_stats["exact_match_mask"], device=p_setx.device
    ).float()
    if (nearest.shape != (len(p_setx),) or margin.shape != nearest.shape
            or exact.shape != nearest.shape):
        raise ValueError("retrieval statistics must have one value per prediction")
    knn_top = p_knn.argmax(1)
    knn_entropy = -(p_knn * p_knn.clamp_min(1e-30).log()).sum(1)
    setx_entropy = -(p_setx * p_setx.clamp_min(1e-30).log()).sum(1)
    setx_at_knn_top = p_setx.gather(1, knn_top[:, None]).squeeze(1)
    agreement = (p_setx.argmax(1) == knn_top).float()
    return torch.stack(
        (
            nearest,
            margin,
            knn_entropy,
            p_knn.max(1).values,
            setx_entropy,
            setx_at_knn_top,
            agreement,
            exact,
        ),
        dim=1,
    )


def balanced_hybrid_weights(seen8, eligible8, exact_match):
    """Equalize exact, seen8, novel8, and unclassified token group mass.

    The fourth group contains the first positions for which an ending 8-gram
    does not exist.  Keeping it gives the overall metric calibration coverage
    while the three requested groups receive equal influence when nonempty.
    """
    seen8 = torch.as_tensor(seen8, dtype=torch.bool)
    eligible8 = torch.as_tensor(eligible8, dtype=torch.bool, device=seen8.device)
    exact_match = torch.as_tensor(exact_match, dtype=torch.bool, device=seen8.device)
    if seen8.shape != eligible8.shape or seen8.shape != exact_match.shape:
        raise ValueError("hybrid calibration masks must have the same shape")
    groups = torch.full(seen8.shape, 3, device=seen8.device, dtype=torch.long)
    groups[eligible8 & ~seen8] = 2
    groups[eligible8 & seen8] = 1
    groups[exact_match] = 0
    weight = torch.zeros(seen8.shape, device=seen8.device, dtype=torch.float32)
    present = 0
    for group in range(4):
        mask = groups == group
        n = int(mask.sum())
        if n:
            weight[mask] = 1.0 / n
            present += 1
    if present:
        weight *= len(weight) / present
    return weight


@torch.no_grad()
def counterfactual_knn_predictions(q_hidden, q_posterior, key_hidden, key_posterior,
                                   key_values, k, temperature, distance_budget=8_000_000):
    """Return the four retrieval/aggregation counterfactual predictions.

    Retrieval is either squared L2 in hidden-state space or squared Hellinger
    distance in exact-posterior space.  Aggregation is either the conventional
    weighted vote for observed neighbor targets or a weighted mixture of the
    neighbors' exact next-token posteriors.  Distances are tiled, so peak search
    memory is bounded by ``distance_budget``.
    """
    q_hidden = torch.as_tensor(q_hidden)
    q_posterior = torch.as_tensor(q_posterior, device=q_hidden.device)
    key_hidden = torch.as_tensor(key_hidden, device=q_hidden.device)
    key_posterior = torch.as_tensor(key_posterior, device=q_hidden.device)
    key_values = torch.as_tensor(key_values, device=q_hidden.device, dtype=torch.long)
    if q_hidden.ndim != 2 or key_hidden.ndim != 2 or q_hidden.shape[1] != key_hidden.shape[1]:
        raise ValueError("query and key hidden states must be 2D with the same width")
    if q_posterior.ndim != 2 or key_posterior.ndim != 2:
        raise ValueError("posteriors must be 2D")
    if q_posterior.shape[0] != len(q_hidden) or key_posterior.shape[0] != len(key_hidden):
        raise ValueError("posterior and hidden-state row counts must match")
    if q_posterior.shape[1] != key_posterior.shape[1]:
        raise ValueError("query and key posteriors must have the same width")
    if len(key_values) != len(key_hidden) or len(key_hidden) == 0:
        raise ValueError("key_values must provide one value for each nonempty key row")
    if k < 1 or temperature <= 0 or distance_budget < 1:
        raise ValueError("k, temperature, and distance_budget must be positive")
    V = q_posterior.shape[1]
    if bool(((key_values < 0) | (key_values >= V)).any()):
        raise ValueError("key values must index posterior columns")
    for name, posterior in (("query", q_posterior), ("key", key_posterior)):
        if bool((posterior < 0).any()) or not torch.isfinite(posterior).all():
            raise ValueError(f"{name} posteriors must be finite and nonnegative")
        if not torch.allclose(
            posterior.sum(1), torch.ones(len(posterior), device=posterior.device),
            atol=1e-5, rtol=1e-5,
        ):
            raise ValueError(f"{name} posterior rows must sum to one")

    names = (
        "hidden_l2__hard_vote",
        "hidden_l2__posterior_mixture",
        "posterior_hellinger__hard_vote",
        "posterior_hellinger__posterior_mixture",
    )
    out = {
        name: torch.empty((len(q_hidden), V), device=q_hidden.device, dtype=torch.float32)
        for name in names
    }
    k = min(int(k), len(key_hidden))
    step = max(1, int(distance_budget) // len(key_hidden))
    kh = key_hidden.float()
    kp = key_posterior.float()
    sqrt_kp = kp.sqrt()
    khn = (kh * kh).sum(1)[None]
    skn = (sqrt_kp * sqrt_kp).sum(1)[None]
    for s in range(0, len(q_hidden), step):
        qh = q_hidden[s:s + step].float()
        qp = q_posterior[s:s + step].float()
        sqrt_qp = qp.sqrt()
        distances = {
            "hidden_l2": (qh * qh).sum(1, keepdim=True) + khn - 2 * (qh @ kh.T),
            "posterior_hellinger": 0.5 * (
                (sqrt_qp * sqrt_qp).sum(1, keepdim=True) + skn
                - 2 * (sqrt_qp @ sqrt_kp.T)
            ),
        }
        for retrieval, dist in distances.items():
            d, idx = dist.clamp_min_(0).topk(k, dim=1, largest=False)
            weights = F.softmax(-d / float(temperature), dim=1)
            hard = torch.zeros((len(qh), V), device=qh.device, dtype=torch.float32)
            hard.scatter_add_(1, key_values[idx], weights)
            mixture = torch.einsum("qk,qkv->qv", weights, kp[idx])
            out[f"{retrieval}__hard_vote"][s:s + len(qh)] = hard
            out[f"{retrieval}__posterior_mixture"][s:s + len(qh)] = mixture
    return out


class _PredictiveTotals:
    """Streaming exact-posterior metrics without retaining per-token predictions."""

    def __init__(self, epsilon=1e-12):
        self.epsilon = float(epsilon)
        self.n = 0
        self.sums = {
            "exact_predictive_kl": 0.0,
            "top1_disagreement": 0.0,
            "missing_posterior_mass": 0.0,
            "posterior_distortion": 0.0,
            "total_variation": 0.0,
            "exact_confidence": 0.0,
            "predicted_confidence": 0.0,
            "exact_entropy": 0.0,
            "predicted_entropy": 0.0,
        }

    def add(self, exact, predicted):
        exact = torch.as_tensor(exact).double()
        predicted = torch.as_tensor(predicted, device=exact.device).double()
        if exact.shape != predicted.shape or exact.ndim != 2:
            raise ValueError("exact and predicted posteriors must have the same 2D shape")
        if (not torch.isfinite(exact).all() or not torch.isfinite(predicted).all()
                or bool((exact < 0).any()) or bool((predicted < 0).any())):
            raise ValueError("posteriors must be finite and nonnegative")
        exact_sum = exact.sum(1, keepdim=True)
        predicted_sum = predicted.sum(1, keepdim=True)
        if bool((exact_sum <= 0).any()) or bool((predicted_sum <= 0).any()):
            raise ValueError("posterior rows must have positive mass")
        exact = exact / exact_sum
        predicted = predicted / predicted_sum
        safe_e = exact.clamp_min(self.epsilon)
        safe_p = predicted.clamp_min(self.epsilon)
        self.sums["exact_predictive_kl"] += (
            exact * (safe_e.log() - safe_p.log())
        ).sum().item()
        self.sums["top1_disagreement"] += (
            exact.argmax(1) != predicted.argmax(1)
        ).sum().item()
        self.sums["missing_posterior_mass"] += (
            exact * (predicted <= 0)
        ).sum().item()
        self.sums["posterior_distortion"] += (
            0.5 * ((exact.sqrt() - predicted.sqrt()) ** 2).sum(1)
        ).sum().item()
        self.sums["total_variation"] += (
            0.5 * (exact - predicted).abs().sum(1)
        ).sum().item()
        self.sums["exact_confidence"] += exact.max(1).values.sum().item()
        self.sums["predicted_confidence"] += predicted.max(1).values.sum().item()
        self.sums["exact_entropy"] += -(exact * safe_e.log()).sum().item()
        self.sums["predicted_entropy"] += -(predicted * safe_p.log()).sum().item()
        self.n += len(exact)

    def result(self):
        if not self.n:
            raise ValueError("no predictive positions were evaluated")
        out = {name: float(value / self.n) for name, value in self.sums.items()}
        out["tokens"] = int(self.n)
        out["confidence"] = {
            "exact_mean_max_probability": out.pop("exact_confidence"),
            "predicted_mean_max_probability": out.pop("predicted_confidence"),
            "exact_mean_entropy": out.pop("exact_entropy"),
            "predicted_mean_entropy": out.pop("predicted_entropy"),
        }
        return out


def exact_predictive_metrics(exact, predicted, epsilon=1e-12):
    """Reusable metric summary for predictions against exact CFG posteriors."""
    totals = _PredictiveTotals(epsilon)
    totals.add(exact, predicted)
    return totals.result()


def _unseen_set(pool_seed):
    """Build exactly the unseen split from evidence.eval_sets without loading the 524k-doc pool."""
    gseed = pool_seed + 1000
    grammars = random_grammars(128, seed=gseed)
    rng = np.random.default_rng([gseed, 5])
    query = sample_corpus(grammars, np.repeat(np.arange(128), 4), rng)
    evidence = sample_corpus(grammars, np.repeat(np.arange(128), 32), rng)
    return query, Evidence(evidence)


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.float16) if str(device).startswith("cuda") else nullcontext()


class _Totals:
    """Bounded aggregate NLL statistics for all / seen / novel target positions."""

    names = ("all", "seen", "novel")

    def __init__(self):
        self.sums = np.zeros(3, dtype=np.float64)
        self.counts = np.zeros(3, dtype=np.int64)

    def add(self, nll, seen, eligible=None):
        nll = nll.detach()
        seen = seen.to(device=nll.device, dtype=torch.bool)
        if eligible is None:
            eligible = torch.ones_like(seen)
        else:
            eligible = eligible.to(device=nll.device, dtype=torch.bool)
        masks = (torch.ones_like(seen), seen & eligible, ~seen & eligible)
        for i, mask in enumerate(masks):
            self.sums[i] += nll[mask].sum().item()
            self.counts[i] += int(mask.sum())

    def result(self):
        out = {
            f"{name}_nll": (float(self.sums[i] / self.counts[i]) if self.counts[i] else None)
            for i, name in enumerate(self.names)
        }
        out.update({f"{name}_tokens": int(self.counts[i]) for i, name in enumerate(self.names)})
        return out


def _empty_sweep(temps, lams):
    return [[_Totals() for _ in lams] for _ in temps]


def _sweep_result(sweep, temps, lams):
    rows = {}
    best = None
    for ti, temp in enumerate(temps):
        rows[str(temp)] = {}
        for li, lam in enumerate(lams):
            r = sweep[ti][li].result()
            rows[str(temp)][str(lam)] = r
            candidate = (r["all_nll"], float(temp), float(lam))
            if best is None or candidate < best:
                best = candidate
    return rows, {"nll": best[0], "temp": best[1], "lambda": best[2]}


@torch.no_grad()
def _evaluate(model, key_model, qc, store, ev_lists, temps, lams, k, device, tok_budget,
              max_store_tokens, distance_budget):
    """Evaluate baseline, setx, and per-query kNN stores in bounded micro-batches."""
    E = len(ev_lists[0])
    base, setx = _Totals(), _Totals()
    sweep = _empty_sweep(temps, lams)
    pad = qc.sp["pad"]
    ids = np.arange(qc.n_docs)
    for s, e in micro_batches(len(ids), E, tok_budget):
        qids = ids[s:e]
        chosen = ev_lists[s:e]
        store_sizes = [sum(len(store.doc(int(j))) - 1 for j in row) for row in chosen]
        if max(store_sizes) > max_store_tokens:
            raise ValueError(
                f"evidence store has {max(store_sizes)} tokens; "
                f"increase --max-store-tokens (currently {max_store_tokens})"
            )
        x, tm, neigh = build_inputs("setx", qc, qids, chosen, store, device)
        with _autocast(device):
            set_logits = model(x[:, :-1], neighbors=neigh)
            base_logits, qhidden = key_model(x[:, :-1], return_hidden=True)
            flat = neigh[:, 0].reshape(-1, neigh.shape[-1])
            _, ehidden = key_model(flat[:, :-1], return_hidden=True)
        y = x[:, 1:]
        base_lp = F.log_softmax(base_logits.float(), -1).gather(2, y[..., None]).squeeze(2)
        set_lp = F.log_softmax(set_logits.float(), -1).gather(2, y[..., None]).squeeze(2)
        B, _, E_, Le = neigh.shape
        ehidden = ehidden.reshape(B, E_, Le - 1, -1)
        evals = neigh[:, 0, :, 1:]
        for b, qid in enumerate(qids):
            valid = tm[b]
            target = y[b, valid]
            ev_valid = evals[b] != pad
            keys = ehidden[b][ev_valid]
            vals = evals[b][ev_valid]
            pk = knn_target_mass(
                qhidden[b, valid], keys, vals, target, k, temps, distance_budget
            )
            evidence_docs = [store.doc(int(j)) for j in chosen[b]]
            seen_np = ending_ngram_seen(qc.doc(int(qid)), evidence_docs)
            seen = torch.as_tensor(seen_np, device=device)
            eligible = torch.arange(len(seen), device=device) >= 6
            blp = base_lp[b, valid]
            slp = set_lp[b, valid]
            base.add(-blp, seen, eligible)
            setx.add(-slp, seen, eligible)
            pb = blp.exp()
            for ti in range(len(temps)):
                for li, lam in enumerate(lams):
                    p = (1.0 - lam) * pb + lam * pk[ti]
                    sweep[ti][li].add(-torch.log(p.clamp_min(1e-30)), seen, eligible)
        del x, tm, neigh, set_logits, base_logits, qhidden, ehidden
    rows, best = _sweep_result(sweep, temps, lams)
    return {"baseline": base.result(), "setx": setx.result(), "knn_sweep": rows, "knn_best": best}


def _d3_from(oracle):
    best = oracle["knn_best"]
    selected = oracle["knn_sweep"][str(best["temp"])][str(best["lambda"])]
    keep = ("seen_nll", "novel_nll", "seen_tokens", "novel_tokens")
    out = {
        "definition": "target's ending 8-gram occurs anywhere in that query's evidence documents",
        "selection": "kNN temperature/lambda minimizing all-token NLL on this diagnostic split",
        "baseline": {k: oracle["baseline"][k] for k in keep},
        "setx": {k: oracle["setx"][k] for k in keep},
    }
    out["knn"] = {k: selected[k] for k in keep}
    out["knn"].update({"temp": best["temp"], "lambda": best["lambda"]})
    return out


def _counterfactual_split(seed, n_grammars, queries_per_grammar, store_docs):
    grammars = random_grammars(n_grammars, seed=seed)
    rng = np.random.default_rng([seed, 5])
    query = sample_corpus(
        grammars, np.repeat(np.arange(n_grammars), queries_per_grammar), rng
    )
    store = sample_corpus(
        grammars, np.repeat(np.arange(n_grammars), store_docs), rng
    )
    return query, store


def _position_ids(length, positions_per_doc):
    """Model-input positions whose following token is evaluated, including BOS and EOS."""
    n = length - 1
    if positions_per_doc >= n:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, positions_per_doc).round().astype(np.int64))


@torch.no_grad()
def _counterfactual_features(model, corpus, doc_ids, grammar, positions_per_doc,
                             device, tok_budget, posterior_batch_size):
    hidden, posterior, values = [], [], []
    max_len = max(len(corpus.doc(int(i))) for i in doc_ids)
    bs = max(1, int(tok_budget) // max_len)
    for start in range(0, len(doc_ids), bs):
        ids = np.asarray(doc_ids[start:start + bs], dtype=np.int64)
        empty = [np.zeros(0, dtype=np.int64) for _ in ids]
        x, _, _ = build_inputs("setx", corpus, ids, empty, corpus, device)
        with _autocast(device):
            _, h = model(x[:, :-1], return_hidden=True)
        prefixes, targets = [], []
        for b, i in enumerate(ids):
            doc = corpus.doc(int(i)).astype(np.int64)
            pos = _position_ids(len(doc), positions_per_doc)
            hidden.append(h[b, torch.as_tensor(pos, device=h.device)].float())
            prefixes.extend([doc[1:t + 1] for t in pos])
            target = doc[pos + 1]
            targets.extend(np.where(target == corpus.sp["eos"], corpus.vocab, target - 1))
        exact = grammar.next_token_posterior(
            prefixes, device=device, batch_size=posterior_batch_size
        )
        posterior.append(torch.as_tensor(exact, device=device, dtype=torch.float32))
        values.append(torch.as_tensor(targets, device=device, dtype=torch.long))
        del x, h
    return torch.cat(hidden), torch.cat(posterior), torch.cat(values)


def _counterfactual_evaluate(model, query, store, ks, temps, positions_per_doc,
                             device, tok_budget, posterior_batch_size, distance_budget,
                             collect_grammar_kl=False):
    names = (
        "hidden_l2__hard_vote",
        "hidden_l2__posterior_mixture",
        "posterior_hellinger__hard_vote",
        "posterior_hellinger__posterior_mixture",
    )
    combos = [(int(k), float(temp)) for k in ks for temp in temps]
    totals = {
        name: {combo: _PredictiveTotals() for combo in combos}
        for name in names
    }
    grammar_kl = (
        {name: {combo: [] for combo in combos} for name in names}
        if collect_grammar_kl else None
    )
    for gid, grammar in enumerate(query.grammars):
        qids = np.nonzero(query.gid == gid)[0]
        kids = np.nonzero(store.gid == gid)[0]
        qh, qp, _ = _counterfactual_features(
            model, query, qids, grammar, positions_per_doc, device,
            tok_budget, posterior_batch_size,
        )
        kh, kp, kv = _counterfactual_features(
            model, store, kids, grammar, positions_per_doc, device,
            tok_budget, posterior_batch_size,
        )
        for combo in combos:
            pred = counterfactual_knn_predictions(
                qh, qp, kh, kp, kv, combo[0], combo[1], distance_budget
            )
            for name in names:
                totals[name][combo].add(qp, pred[name])
                if grammar_kl is not None:
                    grammar_kl[name][combo].append(
                        exact_predictive_metrics(qp, pred[name])[
                            "exact_predictive_kl"
                        ]
                    )
        del qh, qp, kh, kp, kv
    return {
        name: {
            f"k={k},temp={temp}": (
                {
                    **summary.result(),
                    "grammar_exact_predictive_kl": grammar_kl[name][(k, temp)],
                }
                if grammar_kl is not None else summary.result()
            )
            for (k, temp), summary in by_combo.items()
        }
        for name, by_combo in totals.items()
    }


def _select_counterfactual(validation):
    selected = {}
    for name, sweep in validation.items():
        key, metrics = min(
            sweep.items(),
            key=lambda item: (item[1]["exact_predictive_kl"], item[0]),
        )
        parts = dict(x.split("=") for x in key.split(","))
        selected[name] = {
            "k": int(parts["k"]),
            "temperature": float(parts["temp"]),
            "validation_metrics": metrics,
        }
    return selected


def _run_counterfactual(model, pool_seed, a, tok_budget):
    val_q, val_store = _counterfactual_split(
        pool_seed + 1001, a.cf_val_grammars, a.cf_queries_per_grammar, a.cf_store_docs
    )
    validation = _counterfactual_evaluate(
        model, val_q, val_store, a.cf_ks, a.cf_temps, a.cf_positions_per_doc,
        a.device, tok_budget, a.cf_posterior_batch_size, a.distance_budget,
    )
    selected = _select_counterfactual(validation)
    test_q, test_store = _counterfactual_split(
        pool_seed + 1000, a.cf_test_grammars, a.cf_queries_per_grammar, a.cf_store_docs
    )
    test_grid = _counterfactual_evaluate(
        model, test_q, test_store,
        sorted({v["k"] for v in selected.values()}),
        sorted({v["temperature"] for v in selected.values()}),
        a.cf_positions_per_doc, a.device, tok_budget,
        a.cf_posterior_batch_size, a.distance_budget, collect_grammar_kl=True,
    )
    test = {}
    for name, choice in selected.items():
        key = f"k={choice['k']},temp={choice['temperature']}"
        test[name] = {
            "k": choice["k"],
            "temperature": choice["temperature"],
            **test_grid[name][key],
        }
    baseline = np.asarray(
        test["hidden_l2__hard_vote"]["grammar_exact_predictive_kl"],
        dtype=np.float64,
    )
    for index, row in enumerate(test.values()):
        values = np.asarray(row["grammar_exact_predictive_kl"], dtype=np.float64)
        row["exact_predictive_kl_confidence"] = bootstrap_mean_summary(
            values, seed=a.seed + index
        )
        row["paired_kl_delta_vs_hidden_l2_hard_vote"] = paired_bootstrap_summary(
            values - baseline, seed=a.seed + index
        )
    return {
        "definition": {
            "retrieval": {
                "hidden_l2": "squared L2 between frozen E=0 final hidden states",
                "posterior_hellinger": "squared Hellinger distance between exact CFG next-token posteriors",
            },
            "aggregation": {
                "hard_vote": "softmax-weighted observed next-token one-hot vectors",
                "posterior_mixture": "softmax-weighted exact neighbor posteriors",
            },
            "selection": "k and temperature independently minimize exact predictive KL on unseen validation grammars",
            "kl_epsilon": 1e-12,
        },
        "validation_sweep": validation,
        "selected": selected,
        "heldout_test": test,
    }


def _hybrid_split(seed, n_grammars, queries_per_grammar, store_docs):
    grammars = random_grammars(n_grammars, seed=seed)
    rng = np.random.default_rng([seed, 5])
    query = sample_corpus(
        grammars, np.repeat(np.arange(n_grammars), queries_per_grammar), rng
    )
    store = sample_corpus(
        grammars, np.repeat(np.arange(n_grammars), store_docs), rng
    )
    return query, Evidence(store)


def _hybrid_evidence(query, source, E, seed, condition):
    ids = np.arange(query.n_docs)
    oracle = choose_evidence(query, ids, source, E, seed, exclude_self=False)
    if condition == "oracle":
        return source.c, oracle
    if condition == "wrong_evidence":
        wrong = choose_evidence(
            query, ids, source, E, seed, exclude_self=False, mode="wrong"
        )
        return source.c, wrong
    if condition != "query_stored":
        raise ValueError(f"unknown hybrid condition: {condition}")
    combined = source.c.concat(query)
    offset = source.c.n_docs
    stored = [
        np.concatenate([row[:E - 1], np.asarray([offset + i])]).astype(np.int64)
        for i, row in enumerate(oracle)
    ]
    return combined, stored


@torch.no_grad()
def _hybrid_batches(model, key_model, query, source, E, evidence_seed, condition,
                    temperatures, k, device, tok_budget, max_store_tokens,
                    distance_budget, exact_match_eps):
    """Yield one query's frozen branch predictions without retaining a split."""
    store, ev_lists = _hybrid_evidence(query, source, E, evidence_seed, condition)
    pad = query.sp["pad"]
    ids = np.arange(query.n_docs)
    vocab_size = int(model.cfg.vocab_size)
    for s, e in micro_batches(len(ids), E, tok_budget):
        qids = ids[s:e]
        chosen = ev_lists[s:e]
        store_sizes = [sum(len(store.doc(int(j))) - 1 for j in row) for row in chosen]
        if max(store_sizes) > max_store_tokens:
            raise ValueError(
                f"evidence store has {max(store_sizes)} tokens; "
                f"increase --max-store-tokens (currently {max_store_tokens})"
            )
        x, tm, neigh = build_inputs("setx", query, qids, chosen, store, device)
        with _autocast(device):
            set_logits = model(x[:, :-1], neighbors=neigh)
            _, qhidden = key_model(x[:, :-1], return_hidden=True)
            flat = neigh[:, 0].reshape(-1, neigh.shape[-1])
            _, ehidden = key_model(flat[:, :-1], return_hidden=True)
        p_setx_all = F.softmax(set_logits.float(), dim=-1)
        y = x[:, 1:]
        B, _, E_, Le = neigh.shape
        ehidden = ehidden.reshape(B, E_, Le - 1, -1)
        evals = neigh[:, 0, :, 1:]
        for b, qid in enumerate(qids):
            valid = tm[b]
            target = y[b, valid]
            ev_valid = evals[b] != pad
            predictions, stats = hybrid_knn_predictions(
                qhidden[b, valid],
                ehidden[b][ev_valid],
                evals[b][ev_valid],
                k,
                temperatures,
                vocab_size,
                distance_budget,
                exact_match_eps,
            )
            evidence_docs = [store.doc(int(j)) for j in chosen[b]]
            seen = torch.as_tensor(
                ending_ngram_seen(query.doc(int(qid)), evidence_docs),
                device=target.device,
            )
            eligible = torch.arange(len(seen), device=target.device) >= 6
            yield {
                "setx": p_setx_all[b, valid].cpu(),
                "knn": {temp: p.cpu() for temp, p in predictions.items()},
                "target": target.cpu(),
                "seen8": seen.cpu(),
                "eligible8": eligible.cpu(),
                "stats": {name: value.cpu() for name, value in stats.items()},
            }
        del x, tm, neigh, set_logits, qhidden, ehidden, p_setx_all


def _weighted_nll(probability, target, weight):
    probability = torch.as_tensor(probability)
    target = torch.as_tensor(target, device=probability.device, dtype=torch.long)
    weight = torch.as_tensor(weight, device=probability.device, dtype=probability.dtype)
    nll = -torch.log(
        probability.gather(1, target[:, None]).squeeze(1).clamp_min(1e-30)
    )
    return float((nll * weight).sum() / weight.sum())


def _collect_hybrid_validation(model, key_model, query, source, a, tok_budget):
    conditions = ("oracle", "query_stored")
    total_limit = int(a.hybrid_max_calibration_tokens)
    limits = {
        "oracle": (total_limit + 1) // 2,
        "query_stored": total_limit // 2,
    }
    chunks = []
    for condition in conditions:
        per_condition = limits[condition]
        used = 0
        for batch in _hybrid_batches(
            model, key_model, query, source, a.E, a.seed, condition,
            a.temps, a.k, a.device, tok_budget, a.max_store_tokens,
            a.distance_budget, a.hybrid_exact_match_eps,
        ):
            keep = min(len(batch["target"]), per_condition - used)
            if keep <= 0:
                break
            chunks.append({
                "condition": condition,
                "setx": batch["setx"][:keep],
                "knn": {temp: p[:keep] for temp, p in batch["knn"].items()},
                "target": batch["target"][:keep],
                "seen8": batch["seen8"][:keep],
                "eligible8": batch["eligible8"][:keep],
                "stats": {name: value[:keep] for name, value in batch["stats"].items()},
            })
            used += keep
    if not chunks:
        raise ValueError("hybrid validation produced no tokens")
    data = {
        "setx": torch.cat([x["setx"] for x in chunks]),
        "target": torch.cat([x["target"] for x in chunks]),
        "seen8": torch.cat([x["seen8"] for x in chunks]),
        "eligible8": torch.cat([x["eligible8"] for x in chunks]),
        "exact": torch.cat([x["stats"]["exact_match_mask"] for x in chunks]),
        "nearest_distance": torch.cat(
            [x["stats"]["nearest_distance"] for x in chunks]
        ),
        "distance_margin": torch.cat(
            [x["stats"]["distance_margin"] for x in chunks]
        ),
        "knn": {
            float(temp): torch.cat([x["knn"][float(temp)] for x in chunks])
            for temp in a.temps
        },
    }
    data["condition_counts"] = {
        condition: int(sum(len(x["target"]) for x in chunks if x["condition"] == condition))
        for condition in conditions
    }
    return data


def _select_hybrid(validation, temperatures, lambdas, regularization, max_iter,
                   bypass_min_votes=(0.5, 0.75, 0.9, 0.99, 1.0)):
    weight = balanced_hybrid_weights(
        validation["seen8"], validation["eligible8"], validation["exact"]
    )
    target = validation["target"]
    temp_sweep = {
        str(float(temp)): _weighted_nll(validation["knn"][float(temp)], target, weight)
        for temp in temperatures
    }
    selected_temp = min(
        (float(value), float(temp)) for temp, value in temp_sweep.items()
    )[1]
    exact = validation["exact"]
    exact_temp_sweep = {
        str(float(temp)): (
            _weighted_nll(
                validation["knn"][float(temp)][exact], target[exact],
                torch.ones(int(exact.sum())),
            ) if bool(exact.any()) else temp_sweep[str(float(temp))]
        )
        for temp in temperatures
    }
    selected_exact_temp = min(
        (float(value), float(temp)) for temp, value in exact_temp_sweep.items()
    )[1]
    p_setx = validation["setx"]
    p_knn = validation["knn"][selected_temp]
    lambda_sweep = {}
    for lam in lambdas:
        mixed = mix_probabilities(p_setx, p_knn, float(lam))
        lambda_sweep[str(float(lam))] = _weighted_nll(mixed, target, weight)
    selected_lambda = min(
        (float(value), float(lam)) for lam, value in lambda_sweep.items()
    )[1]
    features = hybrid_confidence_features(
        p_setx,
        p_knn,
        {
            "nearest_distance": validation["nearest_distance"],
            "distance_margin": validation["distance_margin"],
            "exact_match_mask": validation["exact"],
        },
    )
    gate = LogisticGate(features.shape[1]).cpu()
    gate.fit(
        features, p_setx, p_knn, target, sample_weight=weight,
        regularization=regularization, max_iter=max_iter,
    )
    with torch.no_grad():
        learned = mix_probabilities(p_setx, p_knn, gate(features))
    p_exact = validation["knn"][selected_exact_temp]
    bypass_sweep = {}
    for min_vote in bypass_min_votes:
        mask = exact & (p_exact.max(1).values >= float(min_vote))
        prediction = torch.where(mask[:, None], p_exact, learned)
        bypass_sweep[str(float(min_vote))] = {
            "balanced_nll": _weighted_nll(prediction, target, weight),
            "bypass_tokens": int(mask.sum()),
        }
    selected_bypass_vote = min(
        (row["balanced_nll"], float(min_vote))
        for min_vote, row in bypass_sweep.items()
    )[1]
    group_masks = {
        "exact": validation["exact"],
        "seen8_nonexact": (
            validation["eligible8"] & validation["seen8"] & ~validation["exact"]
        ),
        "novel8_nonexact": (
            validation["eligible8"] & ~validation["seen8"] & ~validation["exact"]
        ),
        "other": ~validation["eligible8"] & ~validation["exact"],
    }
    return gate, {
        "temperature": {
            "selected": selected_temp,
            "balanced_nll": temp_sweep[str(selected_temp)],
            "sweep": temp_sweep,
        },
        "exact_match_temperature": {
            "selected": selected_exact_temp,
            "exact_token_nll": exact_temp_sweep[str(selected_exact_temp)],
            "sweep": exact_temp_sweep,
        },
        "exact_bypass_min_vote": {
            "selected": selected_bypass_vote,
            "balanced_nll": bypass_sweep[str(selected_bypass_vote)]["balanced_nll"],
            "sweep": bypass_sweep,
        },
        "fixed_lambda": {
            "selected": selected_lambda,
            "balanced_nll": lambda_sweep[str(selected_lambda)],
            "sweep": lambda_sweep,
        },
        "gate": {
            "feature_names": list(HYBRID_FEATURE_NAMES),
            "balanced_training_nll": gate.final_loss_,
            "regularization": float(regularization),
            "max_iter": int(max_iter),
            "coefficient": gate.linear.weight.detach().flatten().tolist(),
            "intercept": float(gate.linear.bias.detach()),
            "feature_mean": gate.feature_mean.detach().tolist(),
            "feature_scale": gate.feature_scale.detach().tolist(),
        },
        "calibration_tokens": int(len(target)),
        "condition_tokens": validation["condition_counts"],
        "balanced_group_tokens": {
            name: int(mask.sum()) for name, mask in group_masks.items()
        },
    }


class _HybridMethodTotals:
    def __init__(self, bootstrap_seed=0):
        self.totals = {
            name: _Totals()
            for name in (
                "setx", "knn", "fixed_mixture", "learned_gate",
                "learned_gate_exact_bypass",
            )
        }
        self.bootstrap_seed = int(bootstrap_seed)
        self.query_nll = {name: [] for name in self.totals}

    def add(self, predictions, target, seen8, eligible8):
        for name, probability in predictions.items():
            nll = -torch.log(
                probability.gather(1, target[:, None]).squeeze(1).clamp_min(1e-30)
            )
            self.totals[name].add(nll, seen8, eligible8)
            self.query_nll[name].append(float(nll.mean()))

    def result(self):
        out = {}
        setx = np.asarray(self.query_nll["setx"], dtype=np.float64)
        for name, totals in self.totals.items():
            raw = totals.result()
            out[name] = {
                "overall": {"nll": raw["all_nll"], "tokens": raw["all_tokens"]},
                "seen8": {"nll": raw["seen_nll"], "tokens": raw["seen_tokens"]},
                "novel8": {"nll": raw["novel_nll"], "tokens": raw["novel_tokens"]},
                "paired_query_delta_vs_setx": paired_bootstrap_summary(
                    np.asarray(self.query_nll[name], dtype=np.float64) - setx,
                    seed=self.bootstrap_seed,
                ),
            }
        return out


def bootstrap_mean_summary(values, seed=0, n_boot=10000, confidence=0.95):
    """Bootstrap confidence interval for the mean of independent groups."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("bootstrap requires a non-empty 1D array")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 1000):
        end = min(start + 1000, n_boot)
        sample = rng.integers(0, len(values), size=(end - start, len(values)))
        means[start:end] = values[sample].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": float(values.mean()),
        "confidence": float(confidence),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "groups": int(len(values)),
    }


def paired_bootstrap_summary(values, seed=0, n_boot=10000, confidence=0.95):
    """Paired-group NLL delta CI; positive means worse than the reference."""
    out = bootstrap_mean_summary(values, seed, n_boot, confidence)
    return {
        "mean_nll_delta": out["mean"],
        "confidence": out["confidence"],
        "ci_lower": out["ci_lower"],
        "ci_upper": out["ci_upper"],
        "queries": out["groups"],
        "statistically_supported_regression": bool(out["ci_lower"] > 0.0),
    }


class _GateCalibration:
    """Gate summaries against the observable per-token kNN branch advantage."""

    def __init__(self, n_bins=10):
        self.n_bins = int(n_bins)
        self.count = np.zeros(self.n_bins, dtype=np.int64)
        self.gate_sum = np.zeros(self.n_bins, dtype=np.float64)
        self.win_sum = np.zeros(self.n_bins, dtype=np.float64)
        self.advantage_sum = np.zeros(self.n_bins, dtype=np.float64)
        self.gate_sq_sum = 0.0
        self.total = 0

    def add(self, gate, p_setx_target, p_knn_target):
        gate = torch.as_tensor(gate).detach().double().cpu().numpy()
        ps = torch.as_tensor(p_setx_target).detach().double().cpu().numpy()
        pk = torch.as_tensor(p_knn_target).detach().double().cpu().numpy()
        win = (pk > ps).astype(np.float64)
        advantage = np.log(np.maximum(pk, 1e-30)) - np.log(np.maximum(ps, 1e-30))
        bins = np.minimum((gate * self.n_bins).astype(np.int64), self.n_bins - 1)
        for b in range(self.n_bins):
            mask = bins == b
            self.count[b] += int(mask.sum())
            self.gate_sum[b] += gate[mask].sum()
            self.win_sum[b] += win[mask].sum()
            self.advantage_sum[b] += advantage[mask].sum()
        self.gate_sq_sum += ((gate - win) ** 2).sum()
        self.total += len(gate)

    def result(self):
        bins = []
        ece = 0.0
        for b in range(self.n_bins):
            n = int(self.count[b])
            mean_gate = float(self.gate_sum[b] / n) if n else None
            win_rate = float(self.win_sum[b] / n) if n else None
            if n:
                ece += n * abs(mean_gate - win_rate)
            bins.append({
                "lower": b / self.n_bins,
                "upper": (b + 1) / self.n_bins,
                "tokens": n,
                "mean_gate": mean_gate,
                "knn_branch_win_rate": win_rate,
                "mean_knn_nll_advantage": (
                    float(self.advantage_sum[b] / n) if n else None
                ),
            })
        return {
            "tokens": int(self.total),
            "mean_gate": (
                float(self.gate_sum.sum() / self.total) if self.total else None
            ),
            "branch_win_brier": (
                float(self.gate_sq_sum / self.total) if self.total else None
            ),
            "branch_win_ece": float(ece / self.total) if self.total else None,
            "bins": bins,
        }


def _evaluate_hybrid_test(model, key_model, gate, query, source, selection, a,
                          tok_budget):
    temperature = float(selection["temperature"]["selected"])
    exact_temperature = float(selection["exact_match_temperature"]["selected"])
    bypass_min_vote = float(selection["exact_bypass_min_vote"]["selected"])
    fixed_lambda = float(selection["fixed_lambda"]["selected"])
    results = {}
    calibrations = {"overall": _GateCalibration()}
    for condition_index, condition in enumerate(
        ("oracle", "wrong_evidence", "query_stored")
    ):
        totals = _HybridMethodTotals(bootstrap_seed=a.seed + condition_index)
        condition_calibration = _GateCalibration()
        for batch in _hybrid_batches(
            model, key_model, query, source, a.E, a.seed, condition,
            sorted({temperature, exact_temperature}), a.k, a.device,
            tok_budget, a.max_store_tokens,
            a.distance_budget, a.hybrid_exact_match_eps,
        ):
            p_setx = batch["setx"]
            p_knn = batch["knn"][temperature]
            target = batch["target"]
            features = hybrid_confidence_features(p_setx, p_knn, batch["stats"])
            with torch.no_grad():
                gate_value = gate(features)
            learned = mix_probabilities(p_setx, p_knn, gate_value)
            exact_knn = batch["knn"][exact_temperature]
            exact = (
                batch["stats"]["exact_match_mask"]
                & (exact_knn.max(1).values >= bypass_min_vote)
            )[:, None]
            predictions = {
                "setx": p_setx,
                "knn": p_knn,
                "fixed_mixture": mix_probabilities(
                    p_setx, p_knn, fixed_lambda
                ),
                "learned_gate": learned,
                "learned_gate_exact_bypass": torch.where(
                    exact, exact_knn, learned
                ),
            }
            totals.add(
                predictions, target, batch["seen8"], batch["eligible8"]
            )
            rows = torch.arange(len(target))
            ps = p_setx[rows, target]
            pk = p_knn[rows, target]
            condition_calibration.add(gate_value, ps, pk)
            calibrations["overall"].add(gate_value, ps, pk)
        results[condition] = totals.result()
        calibrations[condition] = condition_calibration
    return results, {
        name: calibration.result() for name, calibration in calibrations.items()
    }


def _run_hybrid(model, key_model, pool_seed, a, tok_budget):
    val_query, val_source = _hybrid_split(
        pool_seed + 1001,
        a.hybrid_val_grammars,
        a.hybrid_val_queries_per_grammar,
        a.hybrid_store_docs,
    )
    validation = _collect_hybrid_validation(
        model, key_model, val_query, val_source, a, tok_budget
    )
    gate, selection = _select_hybrid(
        validation, a.temps, a.lambdas,
        a.hybrid_gate_regularization, a.hybrid_gate_max_iter,
    )
    test_query, test_source = _hybrid_split(
        pool_seed + 1000,
        a.hybrid_test_grammars,
        a.hybrid_test_queries_per_grammar,
        a.hybrid_store_docs,
    )
    heldout, calibration = _evaluate_hybrid_test(
        model, key_model, gate, test_query, test_source, selection, a, tok_budget
    )
    method = "learned_gate_exact_bypass"
    oracle = heldout["oracle"][method]
    stored = heldout["query_stored"][method]
    supported_regression = {
        condition: heldout[condition][method][
            "paired_query_delta_vs_setx"
        ]["statistically_supported_regression"]
        for condition in ("oracle", "wrong_evidence")
    }
    gates = {
        "memorization_nll": {
            "value": stored["overall"]["nll"], "threshold": 0.25,
            "passed": stored["overall"]["nll"] <= 0.25,
        },
        "overall_nll": {
            "value": oracle["overall"]["nll"], "threshold": 0.93,
            "passed": oracle["overall"]["nll"] <= 0.93,
        },
        "novel8_nll": {
            "value": oracle["novel8"]["nll"], "threshold": 1.04,
            "passed": oracle["novel8"]["nll"] <= 1.04,
        },
        "no_supported_setx_regression": {
            "conditions": supported_regression,
            "passed": not any(supported_regression.values()),
        },
    }
    gates["all_passed"] = all(row["passed"] for row in gates.values())
    return {
        "definition": {
            "validation_grammars_seed": pool_seed + 1001,
            "test_grammars_seed": pool_seed + 1000,
            "selection": (
                "kNN temperature, fixed lambda, and logistic gate selected only "
                "on unseen validation grammars; held-out test evaluated once"
            ),
            "conditions": {
                "oracle": "E same-grammar evidence documents, query not stored",
                "wrong_evidence": "E documents from a different grammar",
                "query_stored": "query itself plus E-1 same-grammar documents",
            },
            "seen8": (
                "target's ending 8-gram occurs in that query's evidence; first "
                "six targets are excluded from seen8/novel8 only"
            ),
            "hard_exact_match_bypass": (
                "nearest squared-L2 distance <= threshold and validation-selected "
                "kNN vote consensus route wholly to kNN"
            ),
            "gate_calibration": (
                "gate values binned against whether kNN assigns more target "
                "probability than setx; NLL advantage is positive when kNN wins"
            ),
        },
        "validation_selection": selection,
        "heldout_test": heldout,
        "gate_calibration": calibration,
        "gates": gates,
    }


def _write(path, result):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description="Oracle-evidence section-D diagnostics")
    p.add_argument("--setx-run", default="ev_setx_E4_1.3M")
    p.add_argument("--key-run", default="ev_prefix_E0_1.3M",
                   help="frozen E=0 model used for baseline logits and kNN keys")
    p.add_argument("--E", type=int, default=4)
    p.add_argument("--n-eval", type=int, default=512)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--temps", type=float, nargs="+", default=[0.3, 1.0, 3.0, 10.0])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75])
    p.add_argument("--what", nargs="+",
                   choices=["memorization", "d2", "d3", "counterfactual", "hybrid"],
                   default=["memorization", "d2", "d3"])
    p.add_argument("--tok-budget", type=int, default=None,
                   help="maximum approximate query+evidence tokens in a model micro-batch")
    p.add_argument("--max-store-tokens", type=int, default=16384,
                   help="fail rather than build a larger per-query token datastore")
    p.add_argument("--distance-budget", type=int, default=8_000_000,
                   help="maximum entries in an exact-L2 distance tile")
    p.add_argument("--cf-ks", type=int, nargs="+", default=[1, 4, 16, 32],
                   help="counterfactual k values selected on validation grammars")
    p.add_argument("--cf-temps", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0],
                   help="counterfactual temperatures selected on validation grammars")
    p.add_argument("--cf-val-grammars", type=int, default=16)
    p.add_argument("--cf-test-grammars", type=int, default=32)
    p.add_argument("--cf-queries-per-grammar", type=int, default=2)
    p.add_argument("--cf-store-docs", type=int, default=4)
    p.add_argument("--cf-positions-per-doc", type=int, default=8,
                   help="evenly spaced prediction positions per document, including BOS/EOS")
    p.add_argument("--cf-posterior-batch-size", type=int, default=4,
                   help="batch size for exact CFG inside calculations")
    p.add_argument("--hybrid-val-grammars", type=int, default=64)
    p.add_argument("--hybrid-test-grammars", type=int, default=128)
    p.add_argument("--hybrid-val-queries-per-grammar", type=int, default=2)
    p.add_argument("--hybrid-test-queries-per-grammar", type=int, default=4)
    p.add_argument("--hybrid-store-docs", type=int, default=32)
    p.add_argument("--hybrid-max-calibration-tokens", type=int, default=100000,
                   help="maximum validation tokens retained across both hybrid conditions")
    p.add_argument("--hybrid-gate-regularization", type=float, default=1e-3)
    p.add_argument("--hybrid-gate-max-iter", type=int, default=100)
    p.add_argument("--hybrid-exact-match-eps", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "evidence_diag.json"))
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.E < 1:
        p.error("--E must be at least 1 (memorization stores the query itself)")
    if a.n_eval < 1 or a.k < 1:
        p.error("--n-eval and --k must be positive")
    if any(t <= 0 for t in a.temps):
        p.error("--temps must be positive")
    if not all(0 <= x <= 1 for x in a.lambdas):
        p.error("--lambdas must be in [0, 1]")
    if a.max_store_tokens < 1 or a.distance_budget < 1:
        p.error("--max-store-tokens and --distance-budget must be positive")
    cf_positive = (
        a.cf_ks + [
            a.cf_val_grammars, a.cf_test_grammars, a.cf_queries_per_grammar,
            a.cf_store_docs, a.cf_positions_per_doc, a.cf_posterior_batch_size,
        ]
    )
    if any(x < 1 for x in cf_positive) or any(t <= 0 for t in a.cf_temps):
        p.error("all counterfactual sizes, k values, and temperatures must be positive")
    hybrid_positive = [
        a.hybrid_val_grammars, a.hybrid_test_grammars,
        a.hybrid_val_queries_per_grammar, a.hybrid_test_queries_per_grammar,
        a.hybrid_store_docs, a.hybrid_max_calibration_tokens,
        a.hybrid_gate_max_iter,
    ]
    if any(x < 1 for x in hybrid_positive):
        p.error("all hybrid split sizes and bounds must be positive")
    if a.hybrid_max_calibration_tokens < 2:
        p.error("--hybrid-max-calibration-tokens must be at least 2")
    if a.hybrid_gate_regularization < 0 or a.hybrid_exact_match_eps < 0:
        p.error("hybrid regularization and exact-match epsilon must be non-negative")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable; pass --device cpu for a small smoke run")
    part = a.out + ".part"
    if os.path.exists(a.out) and not a.force:
        print("already done", a.out)
        return

    torch.manual_seed(0)
    key_model, key_cfg = load_run(a.key_run, a.device)
    if key_cfg.get("arm") != "prefix" or int(key_cfg.get("E", -1)) != 0:
        raise ValueError("--key-run must be an E=0 prefix checkpoint")
    key_model.eval().requires_grad_(False)
    need_legacy = any(name in a.what for name in ("memorization", "d2", "d3"))
    need_setx = need_legacy or "hybrid" in a.what
    model = cfg = qc = src = ids = oracle = None
    if need_setx:
        model, cfg = load_run(a.setx_run, a.device)
        if cfg.get("arm") != "setx":
            raise ValueError(f"--setx-run must be a setx checkpoint, got {cfg.get('arm')!r}")
        if model.cfg.vocab_size != key_model.cfg.vocab_size:
            raise ValueError("setx and key checkpoints have different vocabularies")
        if ("hybrid" in a.what
                and int(cfg.get("pool_seed", 2000))
                != int(key_cfg.get("pool_seed", 2000))):
            raise ValueError("setx and key checkpoints have different pool seeds")
        model.eval().requires_grad_(False)
    if need_legacy:
        qc, src = _unseen_set(int(cfg.get("pool_seed", 2000)))
        n_eval = min(a.n_eval, qc.n_docs)
        qc = qc.subset(np.arange(n_eval))
        qc.grammars = src.c.grammars
        ids = np.arange(n_eval)
        oracle = choose_evidence(qc, ids, src, a.E, a.seed, exclude_self=False)
    else:
        n_eval = 0
    run_cfg = cfg if cfg is not None else key_cfg
    tok_budget = a.tok_budget or int(run_cfg["tok_budget"])

    config = {
        "setx_run": a.setx_run, "key_run": a.key_run, "E": a.E, "n_eval": n_eval,
        "k": a.k, "temps": a.temps, "lambdas": a.lambdas, "seed": a.seed,
        "tok_budget": tok_budget, "max_store_tokens": a.max_store_tokens,
        "distance_budget": a.distance_budget,
    }
    if "counterfactual" in a.what:
        config["counterfactual"] = {
            "ks": a.cf_ks, "temps": a.cf_temps,
            "val_grammars": a.cf_val_grammars, "test_grammars": a.cf_test_grammars,
            "queries_per_grammar": a.cf_queries_per_grammar,
            "store_docs": a.cf_store_docs,
            "positions_per_doc": a.cf_positions_per_doc,
            "posterior_batch_size": a.cf_posterior_batch_size,
        }
    if "hybrid" in a.what:
        config["hybrid"] = {
            "val_grammars": a.hybrid_val_grammars,
            "test_grammars": a.hybrid_test_grammars,
            "val_queries_per_grammar": a.hybrid_val_queries_per_grammar,
            "test_queries_per_grammar": a.hybrid_test_queries_per_grammar,
            "store_docs": a.hybrid_store_docs,
            "max_calibration_tokens": a.hybrid_max_calibration_tokens,
            "gate_regularization": a.hybrid_gate_regularization,
            "gate_max_iter": a.hybrid_gate_max_iter,
            "exact_match_eps": a.hybrid_exact_match_eps,
        }
    result = {"config": config}
    if os.path.exists(part) and not a.force:
        with open(part) as f:
            previous = json.load(f)
        if previous.get("config") != config:
            raise ValueError(f"partial output has a different configuration: {part}")
        result.update(previous)

    if "memorization" in a.what and "memorization" not in result:
        combined = src.c.concat(qc)
        self_ids = src.c.n_docs + ids
        mem_ev = [np.concatenate([row[:a.E - 1], [self_ids[i]]]).astype(np.int64)
                  for i, row in enumerate(oracle)]
        result["memorization"] = _evaluate(
            model, key_model, qc, combined, mem_ev, a.temps, a.lambdas, a.k,
            a.device, tok_budget, a.max_store_tokens, a.distance_budget
        )
        result["memorization"]["evidence"] = (
            "query itself plus E-1 oracle same-grammar documents"
        )
        _write(part, result)
        print("memorization done", flush=True)

    need_oracle = {name for name in ("d2", "d3") if name in a.what and name not in result}
    if need_oracle:
        if need_oracle == {"d3"} and "d2" in result:
            result["d3"] = _d3_from(result["d2"])
            _write(part, result)
            print("D3 split done", flush=True)
        else:
            scored = _evaluate(
                model, key_model, qc, src.c, oracle, a.temps, a.lambdas, a.k,
                a.device, tok_budget, a.max_store_tokens, a.distance_budget
            )
            if "d2" in need_oracle:
                result["d2"] = scored
                result["d2"]["evidence"] = "same fixed oracle evidence IDs for setx and kNN"
            if "d3" in need_oracle:
                result["d3"] = _d3_from(scored)
            _write(part, result)
            print("oracle diagnostics done", flush=True)

    if "counterfactual" in a.what and "counterfactual" not in result:
        result["counterfactual"] = _run_counterfactual(
            key_model, int(key_cfg.get("pool_seed", 2000)), a, tok_budget
        )
        _write(part, result)
        print("counterfactual diagnostic done", flush=True)

    if "hybrid" in a.what and "hybrid" not in result:
        result["hybrid"] = _run_hybrid(
            model, key_model, int(cfg.get("pool_seed", 2000)), a, tok_budget
        )
        _write(part, result)
        print("hybrid diagnostic done", flush=True)

    if os.path.exists(part):
        os.replace(part, a.out)
    else:
        _write(a.out, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
