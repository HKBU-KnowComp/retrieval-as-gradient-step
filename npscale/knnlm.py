"""kNN-LM (Khandelwal et al. 2020) on top of a frozen parametric model.

Keys are final hidden states h_t (the input of the LM head) at every datastore position, values the next
token. Keys wider than `max_dim` are randomly projected (Johnson-Lindenstrauss) to keep the token-level
datastore within the GPU/disk budget. p = (1 - lam) p_LM + lam p_kNN, p_kNN = softmax(-dist / temp)
aggregated by value.
"""
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import make_batch


def sq_norms(keys, step=1 << 20):
    return torch.cat([(keys[i:i + step].float() ** 2).sum(1) for i in range(0, len(keys), step)])


def _tile_topk(dist, k, g=64):
    """Smallest-k per row. The k smallest entries lie in the k groups (of g columns) with the smallest
    group minima, so a full topk is only needed over those k*g candidates."""
    n = dist.shape[1]
    if n <= 4 * k * g:
        return dist.topk(min(k, n), dim=1, largest=False)
    if n % g:
        dist = F.pad(dist, (0, g - n % g), value=float("inf"))
    grp = dist.view(len(dist), -1, g)
    _, gi = grp.amin(-1).topk(k, dim=1, largest=False)
    cand = grp.gather(1, gi[..., None].expand(-1, -1, g)).reshape(len(dist), -1)
    v, j = cand.topk(k, dim=1, largest=False)
    return v, gi.gather(1, j // g) * g + j % g


@torch.no_grad()
def l2_topk(q, keys, knorm, k, budget=1 << 28):
    """Exact k nearest keys by squared L2; queries and keys are tiled so a distance tile has <= budget entries."""
    ks = min(len(keys), 1 << 18)
    qs = max(1, budget // ks)
    qf = q.float()
    best = [None] * ((len(q) + qs - 1) // qs)
    for i in range(0, len(keys), ks):
        kt, kn = keys[i:i + ks].float(), knorm[i:i + ks].float()[None]
        for t, a in enumerate(range(0, len(q), qs)):
            dist = torch.addmm(kn, qf[a:a + qs], kt.T, alpha=-2)
            v, j = _tile_topk(dist, k)
            del dist
            j = j + i
            if best[t] is not None:
                cd, ci = torch.cat([best[t][0], v], 1), torch.cat([best[t][1], j], 1)
                v, o = cd.topk(min(k, cd.shape[1]), dim=1, largest=False)
                j = ci.gather(1, o)
            best[t] = (v, j)
    # Roundoff in ||q||^2 + ||k||^2 - 2q.k can make exact matches
    # slightly negative. Squared distances are non-negative by definition.
    D = (torch.cat([b[0] for b in best]) + (qf ** 2).sum(1, keepdim=True)).clamp_min_(0)
    return D, torch.cat([b[1] for b in best])


def mix_probabilities(p_reader, p_knn, gate, exact_match_mask=None):
    """Interpolate two distributions, optionally routing exact matches wholly to kNN.

    ``gate`` may be a scalar, ``(N,)``, or ``(N, 1)`` tensor. The hard bypass is
    applied after interpolation so exact-match rows are bit-for-bit identical to
    ``p_knn``.
    """
    if p_reader.shape != p_knn.shape:
        raise ValueError("p_reader and p_knn must have the same shape")
    g = torch.as_tensor(gate, device=p_reader.device, dtype=p_reader.dtype)
    if g.ndim == 1:
        g = g[:, None]
    if g.ndim > 2 or (g.ndim == 2 and g.shape[-1] != 1):
        raise ValueError("gate must be a scalar or have shape (N,) or (N, 1)")
    mixed = (1 - g) * p_reader + g * p_knn
    if exact_match_mask is not None:
        exact = torch.as_tensor(exact_match_mask, device=p_reader.device, dtype=torch.bool)
        if exact.ndim == 1:
            exact = exact[:, None]
        mixed = torch.where(exact, p_knn, mixed)
    return mixed


# A descriptive alias for callers that use "distribution" terminology.
mix_distributions = mix_probabilities


def confidence_features(stats, include_exact_match=False):
    """Stack observable kNN confidence statistics into a gate feature matrix."""
    names = ("nearest_distance", "distance_margin", "knn_entropy", "knn_max_vote")
    missing = [name for name in names if name not in stats]
    if missing:
        raise KeyError(f"missing confidence statistics: {', '.join(missing)}")
    features = torch.stack([stats[name].float() for name in names], dim=1)
    if include_exact_match:
        features = torch.cat([features, stats["exact_match_mask"].float()[:, None]], dim=1)
    return features


def mixture_nll(p_reader, p_knn, target, gate, sample_weight=None, eps=1e-12):
    """Mean target NLL of a reader/kNN mixture."""
    mixed = mix_probabilities(p_reader, p_knn, gate)
    target = torch.as_tensor(target, device=mixed.device, dtype=torch.long)
    loss = -torch.log(mixed.gather(1, target[:, None]).squeeze(1).clamp_min(eps))
    if sample_weight is None:
        return loss.mean()
    weight = torch.as_tensor(sample_weight, device=loss.device, dtype=loss.dtype)
    if weight.shape != loss.shape:
        raise ValueError("sample_weight must have shape (N,)")
    if not torch.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
        raise ValueError("sample_weight must be finite, non-negative, and have positive sum")
    return (loss * weight).sum() / weight.sum()


class LogisticGate(nn.Module):
    """A reusable sigmoid-linear gate trained while both probability branches stay frozen."""

    def __init__(self, n_features, standardize=True):
        super().__init__()
        if n_features < 1:
            raise ValueError("n_features must be positive")
        self.linear = nn.Linear(n_features, 1)
        self.standardize = standardize
        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_scale", torch.ones(n_features))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def _matrix(self, features):
        x = torch.as_tensor(features, device=self.linear.weight.device, dtype=self.linear.weight.dtype)
        if x.ndim == 1:
            x = x[:, None] if self.linear.in_features == 1 else x[None]
        if x.ndim != 2 or x.shape[1] != self.linear.in_features:
            raise ValueError(f"features must have shape (N, {self.linear.in_features})")
        return (x - self.feature_mean) / self.feature_scale

    def forward(self, features):
        return torch.sigmoid(self.linear(self._matrix(features))).squeeze(-1)

    def fit(self, features, p_reader, p_knn, target, sample_weight=None,
            regularization=0.0, l2=None, max_iter=100, lr=1.0):
        """Fit by mixture NLL; reader/kNN probabilities and features are detached.

        ``regularization`` is L2 on the logistic weights (the intercept is not
        penalized). ``l2`` is accepted as a convenient alias.
        """
        if l2 is not None:
            if regularization:
                raise ValueError("specify only one of regularization and l2")
            regularization = l2
        if regularization < 0:
            raise ValueError("regularization must be non-negative")

        device, dtype = self.linear.weight.device, self.linear.weight.dtype
        x = torch.as_tensor(features, device=device, dtype=dtype).detach()
        if x.ndim == 1:
            x = x[:, None] if self.linear.in_features == 1 else x[None]
        if x.ndim != 2 or x.shape[1] != self.linear.in_features:
            raise ValueError(f"features must have shape (N, {self.linear.in_features})")
        pr = torch.as_tensor(p_reader, device=device, dtype=dtype).detach()
        pk = torch.as_tensor(p_knn, device=device, dtype=dtype).detach()
        y = torch.as_tensor(target, device=device, dtype=torch.long).detach()
        if pr.shape != pk.shape or pr.ndim != 2 or len(pr) != len(x) or y.shape != (len(x),):
            raise ValueError("probabilities must be (N, V) and target must be (N,)")
        weight = None
        if sample_weight is not None:
            weight = torch.as_tensor(sample_weight, device=device, dtype=dtype).detach()
            if weight.shape != (len(x),):
                raise ValueError("sample_weight must have shape (N,)")
            if not torch.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
                raise ValueError("sample_weight must be finite, non-negative, and have positive sum")

        if self.standardize:
            with torch.no_grad():
                if weight is None:
                    mean = x.mean(0)
                    var = ((x - mean) ** 2).mean(0)
                else:
                    wn = weight / weight.sum()
                    mean = (wn[:, None] * x).sum(0)
                    var = (wn[:, None] * (x - mean) ** 2).sum(0)
                self.feature_mean.copy_(mean)
                self.feature_scale.copy_(var.sqrt().clamp_min(1e-6))

        optimizer = torch.optim.LBFGS(
            self.parameters(), lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            gate = self(x)
            loss = mixture_nll(pr, pk, y, gate, weight)
            if regularization:
                loss = loss + 0.5 * regularization * self.linear.weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.final_loss_ = float(mixture_nll(pr, pk, y, self(x), weight))
        return self


def fit_logistic_gate(features, p_reader, p_knn, target, sample_weight=None,
                      regularization=0.0, l2=None, standardize=True, max_iter=100, lr=1.0):
    """Construct and fit a :class:`LogisticGate` on the feature tensor's device."""
    x = torch.as_tensor(features)
    n_features = 1 if x.ndim == 1 else x.shape[-1]
    gate = LogisticGate(n_features, standardize=standardize).to(x.device)
    return gate.fit(x, p_reader, p_knn, target, sample_weight=sample_weight,
                    regularization=regularization, l2=l2, max_iter=max_iter, lr=lr)


class KNNLM:
    def __init__(self, model, corpus, doc_ids=None, k=32, temp=1.0, lam=0.25, max_dim=128,
                 max_tokens=30_000_000, device="cuda", seed=0, exact_match_eps=1e-6):
        self.model, self.k, self.temp, self.lam, self.device = model.eval(), k, temp, lam, device
        self.exact_match_eps = exact_match_eps
        self.vocab = model.cfg.vocab_size
        d = model.cfg.d_model
        self.proj = None
        if d > max_dim:
            g = torch.Generator().manual_seed(seed)
            q, _ = torch.linalg.qr(torch.randn(d, max_dim, generator=g))
            self.proj = (q * (d / max_dim) ** 0.5).to(device).half()
        doc_ids = np.arange(corpus.n_docs) if doc_ids is None else np.asarray(doc_ids)
        pad = corpus.sp["pad"]
        cap = min(max_tokens, int(sum(corpus.offsets[i + 1] - corpus.offsets[i] for i in doc_ids)))
        kd = max_dim if self.proj is not None else d
        self.keys = torch.empty(cap, kd, dtype=torch.float16, device=device)
        self.vals = torch.empty(cap, dtype=torch.long, device=device)
        self.docs = torch.empty(cap, dtype=torch.long, device=device)
        n = 0
        with torch.no_grad():
            for s in range(0, len(doc_ids), 128):
                ids = doc_ids[s:s + 128]
                x, _, _ = make_batch(corpus, ids, device, model.cfg.chunk)
                autocast = torch.autocast("cuda", dtype=torch.float16) if torch.device(device).type == "cuda" else nullcontext()
                with autocast:
                    _, h = model(x[:, :-1], return_hidden=True)
                y = x[:, 1:]
                m = y != pad
                hk = self._key(h[m])[:cap - n]
                e = n + len(hk)
                self.keys[n:e] = hk
                self.vals[n:e] = y[m][:len(hk)]
                self.docs[n:e] = torch.as_tensor(ids, device=device).repeat_interleave(m.sum(1))[:len(hk)]
                n = e
                if n >= cap:
                    break
        self.keys, self.vals, self.docs = self.keys[:n], self.vals[:n], self.docs[:n]
        self.knorm = sq_norms(self.keys)

    def _key(self, h):
        h = h.half()
        return h @ self.proj if self.proj is not None else h

    def key_bytes(self):
        return self.keys.numel() * 2 + self.vals.numel()

    def _distance_stats(self, dist):
        nearest = dist[:, 0]
        margin = dist[:, 1] - nearest if dist.shape[1] > 1 else torch.zeros_like(nearest)
        return {
            "nearest_distance": nearest,
            "distance_margin": margin,
            "exact_match_mask": nearest <= getattr(self, "exact_match_eps", 1e-6),
        }

    @torch.no_grad()
    def search(self, h, exclude_doc=None, extra=0, return_confidence=False, return_stats=None):
        q = self._key(h)
        search_k = min(len(self.keys), self.k + max(extra, 0))
        dist, best_i = l2_topk(q, self.keys, self.knorm, search_k)
        best_d = -dist
        if exclude_doc is not None:
            exclude_doc = torch.as_tensor(exclude_doc, device=self.docs.device).reshape(-1)
            if len(exclude_doc) == 1:
                exclude_doc = exclude_doc.expand(len(q))
            if len(exclude_doc) != len(q):
                raise ValueError("exclude_doc must be scalar or have one value per query")
            # Expand the candidate set only when needed. This makes exclusion
            # reliable even if many of the nearest keys belong to the query doc.
            needed = torch.minimum(
                torch.full((len(q),), self.k, device=self.docs.device),
                (self.docs[None] != exclude_doc[:, None]).sum(1),
            )
            while search_k < len(self.keys):
                valid = (self.docs[best_i] != exclude_doc[:, None]).sum(1)
                if torch.all(valid >= needed):
                    break
                search_k = min(len(self.keys), max(search_k + 1, 2 * search_k))
                dist, best_i = l2_topk(q, self.keys, self.knorm, search_k)
                best_d = -dist
            bad = self.docs[best_i] == exclude_doc[:, None]
            best_d = best_d.masked_fill(bad, -float("inf"))
            best_d, o = best_d.topk(min(self.k, best_d.shape[1]), dim=1)
            best_i = best_i.gather(1, o)
        dist = -best_d
        want_stats = return_confidence if return_stats is None else return_stats
        if want_stats:
            _, stats = self.aggregate(dist, best_i, return_stats=True)
            return dist, best_i, stats
        return dist, best_i

    def p_knn(self, h, exclude_doc=None, return_confidence=False, return_stats=None):
        nb = self.search(h, exclude_doc, extra=64 if exclude_doc is not None else 0)
        return self.aggregate(*nb, return_confidence=return_confidence, return_stats=return_stats)

    def aggregate(self, dist, idx, temp=None, return_confidence=False, return_stats=None):
        w = F.softmax(-dist / (self.temp if temp is None else temp), dim=1)
        w = torch.nan_to_num(w, nan=0.0)
        p = torch.zeros(len(dist), self.vocab, device=dist.device)
        p.scatter_add_(1, self.vals[idx], w)
        want_stats = return_confidence if return_stats is None else return_stats
        if want_stats:
            stats = self._distance_stats(dist)
            stats["knn_entropy"] = -(p * p.clamp_min(1e-30).log()).sum(1)
            stats["knn_max_vote"] = p.max(1).values
            return p, stats
        return p

    def mix(self, logits, h, lam=None, gate=None, gate_features=None, exclude_doc=None,
            exact_match_bypass=False, return_confidence=False, return_stats=None):
        """Mix reader and kNN probabilities.

        Existing constant-``lam`` calls retain their behavior. Pass a
        ``LogisticGate`` or precomputed gate values via ``gate`` for adaptive
        interpolation. By default a callable gate receives the four confidence
        features from :func:`confidence_features`; ``gate_features`` overrides
        them. ``exact_match_bypass=True`` routes exact-match rows entirely to kNN.
        """
        want_stats = return_confidence if return_stats is None else return_stats
        callable_gate = isinstance(gate, nn.Module) or callable(gate)
        need_stats = want_stats or exact_match_bypass or (callable_gate and gate_features is None)
        knn_out = self.p_knn(h, exclude_doc=exclude_doc, return_stats=need_stats)
        if need_stats:
            pk, stats = knn_out
        else:
            pk, stats = knn_out, None
        if gate is None:
            g = self.lam if lam is None else lam
        elif callable_gate:
            if gate_features is None:
                gate_features = confidence_features(stats)
            g = gate(gate_features)
        else:
            g = gate
        exact = stats["exact_match_mask"] if exact_match_bypass else None
        p = mix_probabilities(F.softmax(logits.float(), -1), pk, g, exact)
        if want_stats:
            stats = dict(stats)
            gate_stat = torch.as_tensor(g, device=p.device, dtype=p.dtype)
            if gate_stat.ndim:
                gate_stat = gate_stat.reshape(-1)
            stats["gate"] = gate_stat.expand(len(p))
            return p, stats
        return p

    @torch.no_grad()
    def score_docs(self, corpus, doc_ids, lams=(0.0, 0.1, 0.25, 0.5, 0.75), in_index=False, index_doc_ids=None,
                   exclude_same_doc=False, bs=32, temps=None):
        """Per-document log q(x) for every interpolation weight in lams. With a list of temps the neighbors
        are searched once and the result is {temp: (out, stats)}."""
        pad = corpus.sp["pad"]
        if temps is not None:
            res = {t: ({lam: np.zeros(len(doc_ids)) for lam in lams}, {"copy_hit": 0.0, "n": 0}) for t in temps}
        else:
            res = {None: ({lam: np.zeros(len(doc_ids)) for lam in lams}, {"copy_hit": 0.0, "n": 0})}
        for s in range(0, len(doc_ids), bs):
            ids = np.asarray(doc_ids[s:s + bs])
            x, _, _ = make_batch(corpus, ids, self.device, self.model.cfg.chunk)
            autocast = torch.autocast("cuda", dtype=torch.float16) if torch.device(self.device).type == "cuda" else nullcontext()
            with autocast:
                logits, h = self.model(x[:, :-1], return_hidden=True)
            y = x[:, 1:]
            m = y != pad
            ex = None
            if exclude_same_doc and in_index:
                ex = torch.as_tensor(index_doc_ids[ids], device=self.device)[:, None].expand_as(m)[m]
            nb = self.search(h[m], ex, extra=64 if ex is not None else 0)
            pl = F.softmax(logits[m].float(), -1)
            yt = y[m]
            rows = torch.arange(len(ids), device=self.device)[:, None].expand_as(m)[m]
            for t, (out, stats) in res.items():
                pk = self.aggregate(*nb, temp=t)
                stats["copy_hit"] += (pk.argmax(1) == yt).float().sum().item()
                stats["n"] += len(yt)
                for lam in lams:
                    lp = torch.log((1 - lam) * pl.gather(1, yt[:, None]).squeeze(1) + lam * pk.gather(1, yt[:, None]).squeeze(1) + 1e-30)
                    per = torch.zeros(len(ids), device=self.device).scatter_add_(0, rows, lp)
                    out[lam][s:s + len(ids)] = per.cpu().numpy()
        for out, stats in res.values():
            stats["knn_top1_acc"] = stats["copy_hit"] / max(stats["n"], 1)
        return res if temps is not None else res[None]
