"""Raw-text datastore: documents -> overlapping chunks (stored as offsets) -> similarity index.

Coordinates: every document is stored as its full model input (BOS x EOS) in one flat token array,
so chunk offsets, query blocks and parse annotations all share one coordinate system.

Leakage levels for a query block of document q whose targets occupy [t0, t1) in corpus coordinates:
    L0  no filter
    L1  drop chunks of document q whose value span overlaps [t0, t1)
    L2  drop every chunk of document q
    L3  L2 plus every chunk of a near-duplicate document (MinHash Jaccard over 8-gram sets)
"""
import os

import numpy as np
import torch

from .cfg import special_tokens


class Corpus:
    def __init__(self, tokens, offsets, gid, vocab, anc=None, grammars=None, bnd=None):
        self.tokens = tokens            # uint8/uint16 flat array of BOS x EOS sequences
        self.offsets = offsets          # int64 (n_docs + 1)
        self.gid = gid                  # int32 grammar id per document
        self.vocab = vocab
        self.anc = anc                  # int8 (D, n_tokens) parse ancestors, -1 on BOS/EOS
        self.bnd = bnd                  # uint8 (n_tokens) bit l set = token ends a level-l subtree
        self.grammars = grammars or []
        self.sp = special_tokens(vocab)

    @property
    def n_docs(self):
        return len(self.offsets) - 1

    def doc(self, i):
        return self.tokens[self.offsets[i]:self.offsets[i + 1]]

    def lengths(self):
        return np.diff(self.offsets)

    @classmethod
    def build(cls, grammars, doc_grammar, rng, tree=True):
        """doc_grammar: grammar index for every document to sample."""
        vocab = grammars[0].vocab
        sp = special_tokens(vocab)
        D = grammars[0].D
        toks, ancs, bnds, lens = [], [], [], []
        bits = (1 << np.arange(D)).astype(np.uint8)[:, None]
        for g in doc_grammar:
            if tree:
                t, a, bd = grammars[g].sample(rng, tree=True)
                a = np.concatenate([np.full((D, 1), -1, np.int8), a, np.full((D, 1), -1, np.int8)], axis=1)
                ancs.append(a)
                bnds.append(np.concatenate([[0], (bd * bits).sum(0).astype(np.uint8), [0]]).astype(np.uint8))
            else:
                t = grammars[g].sample(rng)
            toks.append(np.concatenate([[sp["bos"]], t, [sp["eos"]]]))
            lens.append(len(t) + 2)
        dtype = np.uint8 if sp["n_tokens"] < 256 else np.uint16
        tokens = np.concatenate(toks).astype(dtype)
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        anc = np.concatenate(ancs, axis=1) if tree else None
        bnd = np.concatenate(bnds) if tree else None
        return cls(tokens, offsets, np.asarray(doc_grammar, np.int32), vocab, anc, grammars, bnd)

    def save(self, path):
        np.savez(path, tokens=self.tokens, offsets=self.offsets, gid=self.gid, vocab=self.vocab,
                 anc=self.anc if self.anc is not None else np.zeros(0, np.int8),
                 bnd=self.bnd if self.bnd is not None else np.zeros(0, np.uint8),
                 grammars=np.array([repr(g.to_dict()) for g in self.grammars], dtype=object))

    @classmethod
    def load(cls, path):
        from .cfg import Grammar
        z = np.load(path, allow_pickle=True)
        anc = z["anc"] if z["anc"].size else None
        bnd = z["bnd"] if "bnd" in z and z["bnd"].size else None
        grammars = [Grammar.from_dict(eval(s)) for s in z["grammars"]]
        return cls(z["tokens"], z["offsets"], z["gid"], int(z["vocab"]), anc, grammars, bnd)

    def subset(self, doc_ids):
        doc_ids = np.asarray(doc_ids)
        parts = [self.doc(i) for i in doc_ids]
        lens = [len(p) for p in parts]
        anc = bnd = None
        if self.anc is not None:
            anc = np.concatenate([self.anc[:, self.offsets[i]:self.offsets[i + 1]] for i in doc_ids], axis=1)
        if self.bnd is not None:
            bnd = np.concatenate([self.bnd[self.offsets[i]:self.offsets[i + 1]] for i in doc_ids])
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        return Corpus(np.concatenate(parts), offsets, self.gid[doc_ids], self.vocab, anc, self.grammars, bnd)

    def concat(self, other):
        """Append another corpus; its grammar ids are shifted past ours unless it shares our grammars."""
        anc = bnd = None
        if self.anc is not None and other.anc is not None:
            anc = np.concatenate([self.anc, other.anc], axis=1)
        if self.bnd is not None and other.bnd is not None:
            bnd = np.concatenate([self.bnd, other.bnd])
        shared = other.grammars is self.grammars
        gid_shift = 0 if shared else len(self.grammars)
        return Corpus(np.concatenate([self.tokens, other.tokens]),
                      np.concatenate([self.offsets, other.offsets[1:] + self.offsets[-1]]),
                      np.concatenate([self.gid, other.gid + gid_shift]), self.vocab, anc,
                      self.grammars if shared else self.grammars + other.grammars, bnd)


# ---------------------------------------------------------------------- featurizers
class NgramFeaturizer:
    """Signed feature hashing of all n-grams (n in ns) inside a window; L2-normalized, sqrt counts."""

    def __init__(self, dim=512, ns=(3, 4, 5, 6), pad_id=None, seed=0):
        self.dim, self.ns, self.pad_id = dim, ns, pad_id
        g = torch.Generator().manual_seed(seed)
        self.mult = torch.randint(1, 2 ** 31 - 1, (max(ns),), generator=g)

    @torch.no_grad()
    def __call__(self, win):
        N, L = win.shape
        dev = win.device
        feats = torch.zeros(N, self.dim, device=dev, dtype=torch.float32)
        valid = win != self.pad_id if self.pad_id is not None else torch.ones_like(win, dtype=torch.bool)
        w = (win.long() + 1)
        mult = self.mult.to(dev)
        for n in self.ns:
            if L < n:
                continue
            h = torch.zeros(N, L - n + 1, dtype=torch.long, device=dev)
            ok = torch.ones(N, L - n + 1, dtype=torch.bool, device=dev)
            for j in range(n):
                h = h + w[:, j:L - n + 1 + j] * mult[j]
                ok &= valid[:, j:L - n + 1 + j]
            h = h + n * 1000003
            bucket = (h % self.dim)
            sign = ((h // self.dim) % 2) * 2 - 1
            feats.scatter_add_(1, bucket, (sign * ok).float())
        feats = feats.sign() * feats.abs().sqrt()
        return torch.nn.functional.normalize(feats, dim=1).half()


class LMFeaturizer:
    """Mean-pooled final hidden states of a frozen LM over the window (kNN-LM-style similarity space)."""

    def __init__(self, model, pad_id):
        self.model, self.pad_id = model.eval(), pad_id

    @torch.no_grad()
    def __call__(self, win, bs=4096):
        outs = []
        for i in range(0, len(win), bs):
            w = win[i:i + bs]
            with torch.autocast("cuda", dtype=torch.float16):
                _, h = self.model(w.clamp(max=self.model.cfg.vocab_size - 1), return_hidden=True)
            m = (w != self.pad_id).unsqueeze(-1).float()
            v = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            outs.append(torch.nn.functional.normalize(v, dim=1).half())
        return torch.cat(outs)


# ---------------------------------------------------------------------- MinHash near-duplicates
def minhash_signatures(corpus, n=8, n_perm=32, seed=0, doc_ids=None):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2 ** 31 - 1, n_perm, dtype=np.int64)
    b = rng.integers(0, 2 ** 31 - 1, n_perm, dtype=np.int64)
    p = np.int64(2 ** 31 - 1)
    doc_ids = range(corpus.n_docs) if doc_ids is None else doc_ids
    sig = []
    for i in doc_ids:
        d = corpus.doc(i).astype(np.int64)
        if len(d) < n:
            sig.append(np.zeros(n_perm, np.int64))
            continue
        h = np.zeros(len(d) - n + 1, np.int64)
        for j in range(n):
            h = (h * 1000003 + d[j:len(d) - n + 1 + j]) % p
        h = np.unique(h)
        sig.append(((a[:, None] * h[None, :] + b[:, None]) % p).min(1))
    return np.stack(sig)


def near_duplicate_groups(sig, threshold=0.5):
    """Union-find over docs whose estimated Jaccard >= threshold (band LSH, 8 bands x 4 rows)."""
    n, P = sig.shape
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows = 4
    for bnd in range(P // rows):
        buckets = {}
        keys = [tuple(r) for r in sig[:, bnd * rows:(bnd + 1) * rows]]
        for i, k in enumerate(keys):
            buckets.setdefault(k, []).append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for j in members[1:]:
                if (sig[members[0]] == sig[j]).mean() >= threshold:
                    parent[find(j)] = find(members[0])
    return np.array([find(i) for i in range(n)])


# ---------------------------------------------------------------------- chunk index
class ChunkIndex:
    def __init__(self, corpus, key_len=32, stride=16, value_len=64, featurizer=None, device="cuda",
                 backend="torch", dup_threshold=0.5, build_dups=True, ctx_model=None):
        """ctx_model: frozen LM whose contextual hidden state at the last key token (computed with the full
        document prefix, as in kNN-LM) is the key; queries then need `qvec` from `ctx_query`."""
        self.c, self.key_len, self.stride, self.value_len = corpus, key_len, stride, value_len
        self.device, self.backend = device, backend
        self.ctx_model = ctx_model.eval() if ctx_model is not None else None
        self.pad = corpus.sp["pad"]
        self.feat = featurizer or NgramFeaturizer(pad_id=self.pad)
        starts, docs = [], []
        for i in range(corpus.n_docs):
            L = corpus.offsets[i + 1] - corpus.offsets[i]
            s = np.arange(0, max(L - key_len, 0) + 1, stride)
            starts.append(corpus.offsets[i] + s)
            docs.append(np.full(len(s), i))
        self.start = torch.as_tensor(np.concatenate(starts), device=device)
        self.cdoc = torch.as_tensor(np.concatenate(docs), device=device)
        self.cgid = torch.as_tensor(corpus.gid, device=device)[self.cdoc]
        self.doc_end = torch.as_tensor(corpus.offsets[1:], device=device)[self.cdoc]
        self.tok = torch.as_tensor(corpus.tokens.astype(np.int64), device=device)
        self.n = len(self.start)
        self.dup = None
        if build_dups:
            self.dup_sig = minhash_signatures(corpus)
            self.dup_group = torch.as_tensor(near_duplicate_groups(self.dup_sig, dup_threshold), device=device)
        self._build_keys()

    def _windows(self, start, length, end):
        idx = start[:, None] + torch.arange(length, device=self.device)[None, :]
        w = self.tok[idx.clamp(max=len(self.tok) - 1)]
        return torch.where(idx < end[:, None], w, torch.full_like(w, self.pad))

    @torch.no_grad()
    def ctx_query(self, x, ends):
        """x: (B, T) token prefixes; ends: (Q,) flat indices b * T + t of the last key token -> (Q, d) keys."""
        with torch.autocast("cuda", dtype=torch.float16):
            _, h = self.ctx_model(x, return_hidden=True)
        h = h.reshape(-1, h.shape[-1])[ends].float()
        return torch.nn.functional.normalize(h, dim=1).half()

    @torch.no_grad()
    def _ctx_keys(self, bs=128):
        keys = torch.empty(self.n, self.ctx_model.cfg.d_model, dtype=torch.float16, device=self.device)
        off = torch.as_tensor(self.c.offsets, device=self.device)
        for d0 in range(0, self.c.n_docs, bs):
            d1 = min(d0 + bs, self.c.n_docs)
            L = (off[d0 + 1:d1 + 1] - off[d0:d1])
            T = int(L.max())
            pos = off[d0:d1, None] + torch.arange(T, device=self.device)[None]
            x = torch.where(pos < off[d0 + 1:d1 + 1, None], self.tok[pos.clamp(max=len(self.tok) - 1)],
                            torch.full_like(pos, self.pad))
            c0, c1 = torch.searchsorted(self.cdoc, torch.tensor([d0, d1], device=self.device)).tolist()
            rel_doc = self.cdoc[c0:c1] - d0
            end = torch.minimum(self.start[c0:c1] - off[self.cdoc[c0:c1]] + self.key_len - 1, L[rel_doc] - 1)
            keys[c0:c1] = self.ctx_query(x, rel_doc * T + end)
        return keys

    def _build_keys(self, bs=65536):
        if self.ctx_model is not None:
            self.keys = self._ctx_keys()
        else:
            self.keys = torch.cat([self.feat(self._windows(self.start[i:i + bs], self.key_len, self.doc_end[i:i + bs]))
                                   for i in range(0, self.n, bs)])
        if self.backend == "faiss":
            import faiss
            x = self.keys.float().cpu().numpy()
            d = x.shape[1]
            nlist = max(16, int(4 * np.sqrt(self.n)))
            q = faiss.IndexFlatIP(d)
            self.faiss = faiss.IndexIVFPQ(q, d, nlist, min(64, d // 8), 8, faiss.METRIC_INNER_PRODUCT)
            self.faiss.train(x[np.random.default_rng(0).choice(self.n, min(self.n, 100000), replace=False)])
            self.faiss.add(x)
            self.faiss.nprobe = 16
            self.keys = None

    def key_bytes(self):
        if self.backend == "faiss":
            return self.faiss.ntotal * self.faiss.pq.code_size
        return self.keys.numel() * self.keys.element_size()

    def values(self, cid):
        """cid: (Q, k) chunk ids, -1 = missing -> (Q, k, value_len) tokens padded with PAD."""
        Q, K = cid.shape
        flat = cid.reshape(-1)
        ok = flat >= 0
        st = torch.where(ok, self.start[flat.clamp(min=0)], torch.zeros_like(flat))
        end = torch.where(ok, self.doc_end[flat.clamp(min=0)], torch.zeros_like(flat))
        return self._windows(st, self.value_len, end).view(Q, K, self.value_len)

    @torch.no_grad()
    def _topk(self, q, k):
        if self.backend == "faiss":
            _, I = self.faiss.search(q.float().cpu().numpy(), k)
            return torch.as_tensor(I, device=self.device)
        best_s, best_i = None, None
        step = 1 << 20
        for i in range(0, self.n, step):
            s = q @ self.keys[i:i + step].T
            v, j = s.float().topk(min(k, s.shape[1]), dim=1)
            j = j + i
            if best_s is None:
                best_s, best_i = v, j
            else:
                cs, ci = torch.cat([best_s, v], 1), torch.cat([best_i, j], 1)
                best_s, o = cs.topk(k, dim=1)
                best_i = ci.gather(1, o)
        return best_i

    @torch.no_grad()
    def search(self, qwin, k, level="L2", q_doc=None, q_t0=None, q_t1=None, q_gid=None, mode="sim",
               extra=32, rng=None, qvec=None):
        """qwin: (Q, key_len) query key windows (or precomputed key vectors qvec). Returns chunk ids (Q, k).

        q_doc: corpus doc id of each query (-1 for documents outside the corpus).
        q_t0, q_t1: target span of the query block in corpus coordinates (for L1).
        mode: "sim" similarity, "oracle" random chunks of the same grammar, "random" random chunks.
        """
        Q = qwin.shape[0]
        dev = self.device
        if q_doc is None:
            q_doc = torch.full((Q,), -1, device=dev, dtype=torch.long)
        if mode == "sim":
            cand = self._topk(qvec if qvec is not None else self.feat(qwin), k + extra)
        else:
            g = torch.Generator(device=dev)
            g.manual_seed(int(rng.integers(1 << 30)) if rng is not None else 0)
            if mode == "random":
                cand = torch.randint(0, self.n, (Q, k + extra), device=dev, generator=g)
            else:
                cand = self._oracle(q_gid, k + extra, g)
        cand_c = cand.clamp(min=0)
        keep = cand >= 0
        same = self.cdoc[cand_c] == q_doc[:, None]
        if level == "L1":
            vs = self.start[cand_c]
            ve = torch.minimum(vs + self.value_len, self.doc_end[cand_c])
            overlap = (vs < q_t1[:, None]) & (ve > q_t0[:, None])
            keep &= ~(same & overlap)
        elif level in ("L2", "L3"):
            keep &= ~same
            if level == "L3":
                qd = q_doc.clamp(min=0)
                qgrp = torch.where(q_doc >= 0, self.dup_group[qd], torch.full_like(q_doc, -2))
                keep &= self.dup_group[self.cdoc[cand_c]] != qgrp[:, None]
        rank = torch.cumsum(keep.long(), 1)
        sel = keep & (rank <= k)
        out = torch.full((Q, k), -1, dtype=torch.long, device=dev)
        rows, cols = sel.nonzero(as_tuple=True)
        out[rows, rank[rows, cols] - 1] = cand[rows, cols]
        return out

    def _oracle(self, q_gid, n, g):
        if not hasattr(self, "_by_gid"):
            order = torch.argsort(self.cgid)
            self._by_gid = order
            counts = torch.bincount(self.cgid, minlength=len(self.c.grammars) or int(self.cgid.max()) + 1)
            self._gid_start = torch.cat([torch.zeros(1, device=self.device, dtype=torch.long), counts.cumsum(0)])
        s = self._gid_start[q_gid]
        e = self._gid_start[q_gid + 1]
        r = torch.rand(len(q_gid), n, device=self.device, generator=g)
        pos = s[:, None] + (r * (e - s)[:, None].float()).long()
        return self._by_gid[pos.clamp(max=self.n - 1)]


def retrieve_for_batch(index, x, k, level, chunk, q_doc=None, q_off=None, q_gid=None, mode="sim", rng=None):
    """Causal block retrieval for a padded batch x (B, T): block b uses block b-1 as its key.

    q_off: corpus offset of each query document (to express target spans in corpus coordinates).
    Returns neighbors (B, nb, k, Lv) and chunk ids (B, nb, k).
    """
    B, T = x.shape
    nb = (T + chunk - 1) // chunk
    pad = index.pad
    Lv = index.value_len
    neigh = torch.full((B, nb, k, Lv), pad, dtype=torch.long, device=x.device)
    cids = torch.full((B, nb, k), -1, dtype=torch.long, device=x.device)
    if nb <= 1:
        return neigh, cids
    xp = torch.nn.functional.pad(x, (0, nb * chunk - T), value=pad)
    keys = xp.view(B, nb, chunk)[:, :-1]                                  # blocks 0..nb-2 as keys
    live = (keys != pad).any(-1) & (xp.view(B, nb, chunk)[:, 1:] != pad).any(-1)
    bb, kb = live.nonzero(as_tuple=True)
    if len(bb) == 0:
        return neigh, cids
    qwin = keys[bb, kb]
    qd = None
    if q_doc is not None:
        qd = q_doc[bb, kb + 1] if q_doc.dim() == 2 else q_doc[bb]   # 2-D: per-block doc ids (packed windows)
    t0 = t1 = None
    if q_off is not None:
        t0 = q_off[bb] + (kb + 1) * chunk
        t1 = t0 + chunk
    qg = q_gid[bb] if q_gid is not None else None
    qvec = None
    if getattr(index, "ctx_model", None) is not None and mode == "sim":
        qvec = index.ctx_query(x, bb * T + (kb + 1) * chunk - 1)
    cid = index.search(qwin, k, level=level, q_doc=qd, q_t0=t0, q_t1=t1, q_gid=qg, mode=mode, rng=rng, qvec=qvec)
    neigh[bb, kb + 1] = index.values(cid)
    cids[bb, kb + 1] = cid
    return neigh, cids
