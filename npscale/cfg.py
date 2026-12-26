"""Layered probabilistic CFGs (Physics of LMs Part 1), exact sampling and exact inside probabilities.

Token layout shared by every grammar with V observable symbols:
    0 = BOS, 1..V = observable symbols, V+1 = EOS, V+2 = SEP, V+3 = PAD.
"""
import json
import math
import os

import numpy as np
import torch

CFG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "cfg")


def special_tokens(vocab):
    return {"bos": 0, "eos": vocab + 1, "sep": vocab + 2, "pad": vocab + 3, "n_tokens": vocab + 4}


class Grammar:
    """rules[l][a] is the list of right-hand sides (tuples of level-(l+1) indices) of symbol a at level l.

    Level 0 holds the root, level D holds the terminal symbols. Rule choice is uniform per symbol.
    `emit` (n_terminals x vocab, row-stochastic) turns terminals into bags of observable tokens
    (the paper's implicit CFG); without it terminal t is observed as token t + 1.
    """

    def __init__(self, rules, n_terminals, emit=None, name=None):
        self.rules = [[tuple(tuple(r) for r in sym) for sym in lvl] for lvl in rules]
        self.D = len(self.rules)
        self.n_terminals = n_terminals
        self.sizes = [len(lvl) for lvl in self.rules] + [n_terminals]
        self.emit = None if emit is None else np.asarray(emit, dtype=np.float64)
        self.vocab = n_terminals if emit is None else self.emit.shape[1]
        self.name = name
        self._scale = None
        self._build_tables()

    def _build_tables(self):
        self.deg, self.child, self.clen = [], [], []
        for lvl in self.rules:
            maxdeg = max(len(sym) for sym in lvl)
            maxlen = max(len(r) for sym in lvl for r in sym)
            child = np.full((len(lvl), maxdeg, maxlen), -1, dtype=np.int64)
            clen = np.zeros((len(lvl), maxdeg), dtype=np.int64)
            for a, sym in enumerate(lvl):
                for k, r in enumerate(sym):
                    child[a, k, : len(r)] = r
                    clen[a, k] = len(r)
            self.deg.append(np.array([len(sym) for sym in lvl], dtype=np.int64))
            self.child.append(child)
            self.clen.append(clen)
        if self.emit is not None:
            self._emit_cdf = np.cumsum(self.emit, axis=1)

    @classmethod
    def from_physics_json(cls, name_or_path):
        path = name_or_path if name_or_path.endswith(".json") else os.path.join(CFG_DIR, name_or_path + ".json")
        d = json.load(open(path))
        depth = d["depth"]
        rules = [[node["children"] for node in d["all"][l]] for l in range(depth)]
        return cls(rules, d["sizes"][depth], name=os.path.basename(path)[:-5])

    @classmethod
    def random(cls, rng, depth=6, n_sym=3, deg_min=3, deg_max=4, len_min=2, len_max=3, name=None):
        """Same construction as the PhysicsLM4 generator (num_sym_mode=2, disallow_duplicate_seq=True)."""
        sizes = [1] + [n_sym] * depth
        rules = []
        for l in range(depth):
            seen, lvl = set(), []
            for _ in range(sizes[l]):
                sym = []
                for _ in range(int(rng.integers(deg_min, deg_max + 1))):
                    while True:
                        rhs = tuple(int(x) for x in rng.integers(0, sizes[l + 1], size=int(rng.integers(len_min, len_max + 1))))
                        if rhs not in seen:
                            break
                    seen.add(rhs)
                    sym.append(rhs)
                lvl.append(sym)
            rules.append(lvl)
        return cls(rules, sizes[-1], name=name)

    def to_dict(self):
        return {"rules": [[list(map(list, sym)) for sym in lvl] for lvl in self.rules],
                "n_terminals": self.n_terminals,
                "emit": None if self.emit is None else self.emit.tolist(), "name": self.name}

    @classmethod
    def from_dict(cls, d):
        return cls(d["rules"], d["n_terminals"], emit=d.get("emit"), name=d.get("name"))

    def with_emit(self, emit, name=None):
        return Grammar(self.rules, self.n_terminals, emit=emit, name=name or self.name)

    def edited(self, level, symbol, rule_idx, new_rhs):
        """Copy of the grammar with one right-hand side replaced (rule-edit experiment E5)."""
        rules = [[list(sym) for sym in lvl] for lvl in self.rules]
        rules[level][symbol][rule_idx] = tuple(new_rhs)
        return Grammar(rules, self.n_terminals, emit=self.emit, name=(self.name or "g") + "-edit")

    # ------------------------------------------------------------------ sampling
    def sample(self, rng, tree=False):
        """Returns observable tokens (1..V). With tree=True also returns ancestors and boundaries.

        anc[l, i]: symbol at level l (1..D-1) above token i; bnd[l, i]: token i ends a level-l subtree.
        """
        syms = np.zeros(1, dtype=np.int64)
        level_syms, parents = [syms], []
        for l in range(self.D):
            r = (rng.random(len(syms)) * self.deg[l][syms]).astype(np.int64)
            lens = self.clen[l][syms, r]
            ch = self.child[l][syms, r]
            syms = ch[np.arange(ch.shape[1])[None, :] < lens[:, None]]
            parents.append(np.repeat(np.arange(len(lens)), lens))
            level_syms.append(syms)
        if self.emit is None:
            tokens = syms + 1
        else:
            u = rng.random(len(syms))
            tokens = (self._emit_cdf[syms] < u[:, None]).sum(1) + 1
        tokens = tokens.astype(np.int64)
        if not tree:
            return tokens
        n = len(syms)
        anc = np.zeros((self.D, n), dtype=np.int8)
        bnd = np.zeros((self.D, n), dtype=bool)
        idx = np.arange(n)
        for l in range(self.D - 1, 0, -1):
            idx = parents[l][idx]
            anc[l] = level_syms[l][idx]
            bnd[l, :-1] = idx[:-1] != idx[1:]
            bnd[l, -1] = True
        return tokens, anc, bnd

    def sample_many(self, rng, n, max_len=None, tree=False):
        out = []
        while len(out) < n:
            s = self.sample(rng, tree=tree)
            if max_len is None or len(s[0] if tree else s) <= max_len:
                out.append(s)
        return out

    # ------------------------------------------------------------------ inside algorithm
    @torch.no_grad()
    def inside_logprob(self, seqs, device="cuda", batch_size=8, scale=None):
        """Exact log p*(x) for each sequence of observable tokens (-inf if x is not in the language).

        P_s[i, j] = probability that symbol s derives x[i:j]; a rule a -> b c d contributes
        P_b @ P_c @ P_d / deg(a), so the split-point sums are matrix products. Terminal entries are
        multiplied by `scale`, which multiplies every span probability by scale**len and keeps
        fp64 away from underflow; it is divided out exactly at the end.
        """
        if scale is None:
            scale = self._scale or self._estimate_scale(device)
        out = np.full(len(seqs), -np.inf)
        order = np.argsort([len(s) for s in seqs])
        emit = None if self.emit is None else torch.tensor(self.emit, device=device, dtype=torch.float64)
        for start in range(0, len(seqs), batch_size):
            ids = order[start:start + batch_size]
            lens = [len(seqs[i]) for i in ids]
            N = max(lens)
            if N == 0:
                continue
            B = len(ids)
            x = torch.zeros(B, N, dtype=torch.long, device=device)
            valid = torch.zeros(B, N, dtype=torch.bool, device=device)
            for b, i in enumerate(ids):
                s = torch.as_tensor(np.asarray(seqs[i]), device=device)
                x[b, : len(s)] = s
                valid[b, : len(s)] = True
            P = torch.zeros(B, self.n_terminals, N + 1, N + 1, dtype=torch.float64, device=device)
            pos = torch.arange(N, device=device)
            for t in range(self.n_terminals):
                if emit is None:
                    val = (x == t + 1).double()
                else:
                    in_vocab = (x >= 1) & (x <= self.vocab)
                    val = torch.where(in_vocab, emit[t][(x - 1).clamp(0, self.vocab - 1)], torch.zeros_like(x, dtype=torch.float64))
                P[:, t, pos, pos + 1] = val * valid * scale
            for l in range(self.D - 1, -1, -1):
                Pn = torch.zeros(B, self.sizes[l], N + 1, N + 1, dtype=torch.float64, device=device)
                for a, sym in enumerate(self.rules[l]):
                    acc = None
                    for rhs in sym:
                        M = P[:, rhs[0]]
                        for c in rhs[1:]:
                            M = torch.matmul(M, P[:, c])
                        acc = M if acc is None else acc + M
                    Pn[:, a] = acc / len(sym)
                P = Pn
            root = P[:, 0]
            for b, i in enumerate(ids):
                v = root[b, 0, lens[b]].item()
                if v > 0 and math.isfinite(v):
                    out[i] = math.log(v) - lens[b] * math.log(scale)
                elif not math.isfinite(v):
                    raise FloatingPointError("inside overflow; lower the scale")
        return out

    @torch.no_grad()
    def prefix_logprob(self, seqs, device="cuda", batch_size=64, scale=None):
        """Exact log P(the generated string starts with x) for each token sequence x.

        Q_s[i] = probability that symbol s derives a string starting with x[i:n] (nonempty remainder).
        For a rule a -> c_1..c_m, the last prefix token lies in exactly one child c_r: children before it
        derive x[i:j] exactly (span matrices P), c_r has prefix x[j:n], later children are free (prob 1).
        """
        if scale is None:
            scale = self._scale or self._estimate_scale(device)
        out = np.full(len(seqs), -np.inf)
        order = np.argsort([len(s) for s in seqs])
        for start in range(0, len(seqs), batch_size):
            ids = order[start:start + batch_size]
            nonempty = np.asarray([i for i in ids if len(seqs[i])], dtype=np.int64)
            out[np.asarray([i for i in ids if not len(seqs[i])], dtype=np.int64)] = 0.0
            if not len(nonempty):
                continue
            ids = nonempty
            lens = torch.as_tensor([len(seqs[i]) for i in ids], device=device)
            N = int(lens.max())
            B = len(ids)
            x = torch.zeros(B, N, dtype=torch.long, device=device)
            valid = torch.zeros(B, N, dtype=torch.bool, device=device)
            for b, i in enumerate(ids):
                s = torch.as_tensor(np.asarray(seqs[i]), device=device)
                x[b, :len(s)] = s
                valid[b, :len(s)] = True
            pos = torch.arange(N, device=device)
            last = (pos[None] == (lens[:, None] - 1))
            P = torch.zeros(B, self.n_terminals, N + 1, N + 1, dtype=torch.float64, device=device)
            Q = torch.zeros(B, self.n_terminals, N + 1, 1, dtype=torch.float64, device=device)
            emit = None if self.emit is None else torch.as_tensor(
                self.emit, device=device, dtype=torch.float64
            )
            for t in range(self.n_terminals):
                if emit is None:
                    val = (x == t + 1).double()
                else:
                    in_vocab = (x >= 1) & (x <= self.vocab)
                    val = torch.where(
                        in_vocab,
                        emit[t][(x - 1).clamp(0, self.vocab - 1)],
                        torch.zeros_like(x, dtype=torch.float64),
                    )
                val = val * valid * scale
                P[:, t, pos, pos + 1] = val
                Q[:, t, pos, 0] = val * last
            for l in range(self.D - 1, -1, -1):
                Pn = torch.zeros(B, self.sizes[l], N + 1, N + 1, dtype=torch.float64, device=device)
                Qn = torch.zeros(B, self.sizes[l], N + 1, 1, dtype=torch.float64, device=device)
                for a, sym in enumerate(self.rules[l]):
                    accP = accQ = None
                    for rhs in sym:
                        M, q = None, Q[:, rhs[0]]
                        for c in rhs[1:]:
                            M = P[:, rhs[0]] if M is None else torch.matmul(M, P[:, prev])
                            q = q + torch.matmul(M, Q[:, c])
                            prev = c
                        M = P[:, rhs[0]] if M is None else torch.matmul(M, P[:, prev])
                        accP = M if accP is None else accP + M
                        accQ = q if accQ is None else accQ + q
                    Pn[:, a] = accP / len(sym)
                    Qn[:, a] = accQ / len(sym)
                P, Q = Pn, Qn
            v = Q[:, 0, 0, 0].cpu().numpy()
            if not np.isfinite(v).all():
                raise FloatingPointError("prefix inside overflow; lower the scale")
            with np.errstate(divide="ignore"):
                out[ids] = np.log(v) - lens.cpu().numpy() * math.log(scale)
        return out

    @torch.no_grad()
    def next_token_posterior(self, prefixes, device="cuda", batch_size=64, scale=None):
        """Exact ``P(next token | prefix)`` for a batch of observable-token prefixes.

        The returned array has ``vocab + 1`` columns: observable tokens ``1..V``
        followed by EOS.  Prefixes do not include BOS.  An empty prefix is valid;
        a prefix ending in EOS is treated as an already-completed sequence and
        returns an EOS point mass.  EOS anywhere else, or any other special token,
        is rejected.
        """
        prefixes = [np.asarray(s, dtype=np.int64).reshape(-1) for s in prefixes]
        eos = self.vocab + 1
        out = np.zeros((len(prefixes), self.vocab + 1), dtype=np.float64)
        active = []
        for i, prefix in enumerate(prefixes):
            where_eos = np.nonzero(prefix == eos)[0]
            if len(where_eos):
                if len(where_eos) != 1 or where_eos[0] != len(prefix) - 1:
                    raise ValueError("EOS may only appear once, at the end of a prefix")
                if np.any((prefix[:-1] < 1) | (prefix[:-1] > self.vocab)):
                    raise ValueError("prefixes may contain only observable tokens and a final EOS")
                out[i, -1] = 1.0
                continue
            if np.any((prefix < 1) | (prefix > self.vocab)):
                raise ValueError("prefixes may contain only observable tokens (BOS is implicit)")
            active.append(i)
        if not active:
            return out

        seqs = [prefixes[i].tolist() for i in active]
        den = self.prefix_logprob(seqs, device=device, batch_size=batch_size, scale=scale)
        if not np.isfinite(den).all():
            bad = [active[j] for j in np.nonzero(~np.isfinite(den))[0]]
            raise ValueError(f"prefix has zero probability under the grammar: rows {bad}")

        extended = [s + [tok] for s in seqs for tok in range(1, self.vocab + 1)]
        obs_lp = self.prefix_logprob(
            extended, device=device, batch_size=batch_size, scale=scale
        ).reshape(len(seqs), self.vocab)
        eos_lp = self.inside_logprob(
            seqs, device=device, batch_size=batch_size, scale=scale
        )
        log_num = np.concatenate([obs_lp, eos_lp[:, None]], axis=1)
        probs = np.exp(log_num - den[:, None])
        # The inside identity makes rows sum to one.  Renormalization only removes
        # floating-point drift and is important for long, low-probability prefixes.
        z = probs.sum(1, keepdims=True)
        if np.any(~np.isfinite(z)) or np.any(z <= 0):
            raise FloatingPointError("invalid next-token posterior normalization")
        probs /= z
        out[np.asarray(active)] = probs
        return out

    def _estimate_scale(self, device):
        rng = np.random.default_rng(12345)
        seqs = self.sample_many(rng, 16)
        lp = self.inside_logprob(seqs, device=device, scale=2.0)
        per_tok = np.mean([l / len(s) for l, s in zip(lp, seqs)])
        self._scale = float(np.exp(-per_tok))
        return self._scale

    def contains(self, seqs, device="cuda", batch_size=8):
        return np.isfinite(self.inside_logprob(seqs, device=device, batch_size=batch_size))


def zipf_weights(K, alpha):
    w = 1.0 / np.arange(1, K + 1) ** alpha
    return w / w.sum()


def load_grammar(name):
    return Grammar.from_physics_json(name)
