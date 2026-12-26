"""Compressed approximate kNN search over a ``realtext.TokenStore``: faiss IVF-PQ.

Coarse centroids are trained and every key is assigned on the GPU (k-means over 10^6 keys and the
assignment of 4*10^8 keys are too slow on the CPU at 65k lists); faiss then encodes residuals with
product quantization and searches on the CPU. ``refine`` > 1 re-scores refine * k PQ candidates with
the exact fp16 keys still held by the store (the memory saving then applies only to search, not to
storage).
"""
import time

import numpy as np
import torch


def _segments(store):
    for keys, _ in store.segs:
        yield keys


def _sample_keys(store, n, seed, dev):
    total = sum(len(k) for k in _segments(store))
    pick = np.sort(np.random.default_rng(seed).choice(total, min(n, total), replace=False))
    out, off = [], 0
    for keys in _segments(store):
        sel = pick[(pick >= off) & (pick < off + len(keys))] - off
        out.append(keys[torch.as_tensor(sel, device=keys.device)].to(dev).float())
        off += len(keys)
    return torch.cat(out)


@torch.no_grad()
def assign(x, centroids, max_elems=1 << 28):
    """Nearest centroid (squared L2) of every row of x, on x's device. On the GPU the dot products
    run in fp16 (tensor cores); near-ties between centroids may then resolve either way. Rows are
    processed in blocks of at most ``max_elems`` distances (1 GiB of fp32)."""
    bs = max(1, max_elems // len(centroids))
    cn = (centroids.float() ** 2).sum(1)
    half = x.device.type == "cuda"
    c = centroids.half() if half else centroids.float()
    out = torch.empty(len(x), dtype=torch.int64, device=x.device)
    for s in range(0, len(x), bs):
        xb = x[s:s + bs].half() if half else x[s:s + bs].float()
        out[s:s + bs] = (cn[None] - 2.0 * (xb @ c.T).float()).argmin(1)
    return out


@torch.no_grad()
def kmeans(x, k, iters=10, seed=0):
    """Lloyd's k-means on the GPU; empty clusters are re-seeded from random points."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = assign(x, c)
        s = torch.zeros_like(c).index_add_(0, a, x)
        n = torch.bincount(a, minlength=k).float()
        empty = n == 0
        c = s / n.clamp(min=1)[:, None]
        if empty.any():
            c[empty] = x[torch.randint(len(x), (int(empty.sum()),), generator=g, device=x.device)]
    return c


class IVFPQSearch:
    """``search(q, k)`` on projected query keys (as ``TokenStore.search`` after projection)."""

    def __init__(self, store, n_lists=65536, m=32, nprobe=64, refine=0, n_train=1 << 21, seed=0,
                 dev="cuda", add_bs=1 << 22, sample=None, batches=None, n_total=None):
        """Index ``store``'s keys, or, with ``store=None``, a training ``sample`` and an iterator of
        key ``batches`` (GPU tensors, in id order) that are never kept. With ``n_total`` keys known,
        every inverted list is reserved for its extrapolated final size once a tenth is added:
        appending to faiss's per-list vectors otherwise leaves ~1.44x their payload allocated, which
        at 4*10^9 keys (160 GiB of codes and ids) exceeds a node's memory."""
        import faiss
        t0 = time.time()
        self.store, self.refine, self.dev = store, refine, dev
        if store is not None:
            sample = _sample_keys(store, n_train, seed, dev)
            batches = (keys[s:s + add_bs].to(dev) for keys in _segments(store) for s in range(0, len(keys), add_bs))
            n_total = sum(len(k) for k in _segments(store))
        d = sample.shape[1]
        cent = kmeans(sample.float(), n_lists, seed=seed)
        quantizer = faiss.IndexFlatL2(d)
        quantizer.add(cent.cpu().numpy())
        self.index = faiss.IndexIVFPQ(quantizer, d, n_lists, m, 8)
        self.index.train(sample[:min(len(sample), 1 << 18)].float().cpu().numpy())
        del sample
        off, reserved = 0, not n_total
        for xb in batches:
            lists = assign(xb, cent).cpu().numpy()
            xb = np.ascontiguousarray(xb.float().cpu().numpy())
            ids = np.arange(off, off + len(xb), dtype=np.int64)
            self.index.add_core(len(xb), faiss.swig_ptr(xb), faiss.swig_ptr(ids), faiss.swig_ptr(lists))
            off += len(xb)
            if not reserved and off >= n_total / 10:
                self._reserve(n_total / off)
                reserved = True
        self.index.nprobe = nprobe
        self.list_sizes = np.array([self.index.invlists.list_size(i) for i in range(n_lists)])
        self.build_s = time.time() - t0
        self.code_bytes = int(self.index.ntotal) * (m + 8)

    def _reserve(self, scale, slack=1.06):
        """Grow each list's capacity to ``slack`` * ``scale`` * its current size: resizing up then
        back down keeps the capacity (std::vector never shrinks on resize)."""
        il = self.index.invlists
        for l in range(self.index.nlist):
            s = il.list_size(l)
            t = int(np.ceil(s * scale * slack)) + 16
            if t > s:
                il.resize(l, t)
                il.resize(l, s)

    def set_nprobe(self, nprobe):
        self.index.nprobe = nprobe

    def flops_per_query(self):
        """Coarse search, one residual distance table per probed list (256 codewords per
        sub-quantizer), one table lookup + add per sub-quantizer per scanned code, and the exact
        re-scoring of refined candidates."""
        d, nl, npr, m = self.index.d, self.index.nlist, self.index.nprobe, self.index.pq.M
        out = 2.0 * d * nl + npr * 2.0 * 256 * d + npr * self.list_sizes.mean() * m
        return out

    def flops_refine(self, k):
        return 2.0 * self.index.d * k * self.refine if self.refine > 1 else 0.0

    @torch.no_grad()
    def __call__(self, q, k):
        kk = k * self.refine if self.refine > 1 else k
        D, I = self.index.search(np.ascontiguousarray(q.float().cpu().numpy()), kk)
        D = torch.as_tensor(D, device=q.device)
        I = torch.as_tensor(I, device=q.device).long()
        missing = I < 0
        I = I.clamp(min=0)
        if self.refine > 1:
            D = self._exact(q, I).masked_fill(missing, float("inf"))
            D, o = D.topk(k, dim=1, largest=False)
            return D, I.gather(1, o)
        return D.masked_fill(missing, float("inf")), I

    def _exact(self, q, ids, chunk=16384):
        """Squared L2 from each query to its candidate keys, gathered from the store's segments."""
        if self.store is None:
            raise ValueError("exact re-scoring needs a store that keeps its keys")
        if len(q) > chunk:
            return torch.cat([self._exact(q[s:s + chunk], ids[s:s + chunk], chunk)
                              for s in range(0, len(q), chunk)])
        flat = ids.reshape(-1)
        keys = torch.empty(len(flat), q.shape[1], dtype=torch.float16, device=q.device)
        off = 0
        for seg in _segments(self.store):
            sel = (flat >= off) & (flat < off + len(seg))
            if sel.any():
                rows = (flat[sel] - off).to(seg.device)
                keys[sel] = seg[rows].to(q.device)
            off += len(seg)
        diff = keys.view(*ids.shape, -1).float() - q.float()[:, None]
        return (diff ** 2).sum(-1)


def store_window_batches(corpora, n_tokens, win_bs, seq=512):
    """Consecutive (seq + 1)-token windows (stride seq) over the first ``n_tokens`` of the
    concatenated corpora, as ``rt_evidence.store_windows`` per corpus, in batches of ``win_bs``."""
    left = int(n_tokens // seq)
    for c in corpora:
        nw = min(left, (len(c.tokens) - 1) // seq)
        for s in range(0, nw, win_bs):
            e = min(s + win_bs, nw)
            idx = np.arange(s, e)[:, None] * seq + np.arange(seq + 1)[None]
            yield c.tokens[idx].astype(np.int64)
        left -= nw
        if left <= 0:
            return


class StreamingPQStore:
    """Token-level kNN-LM store for corpora whose fp16 keys do not fit in memory. Keys (the same
    random projection as ``realtext.TokenStore`` with the same seed) are computed batch by batch,
    PQ-encoded into an IVF index and dropped; only codes, ids and next-token values are kept (values
    in CPU memory). ``search`` is the IVF-PQ index, so there is no exact search or re-scoring."""

    def __init__(self, model, corpora, n_tokens, n_lists=65536, m=32, nprobe=64, dim=128, seed=0,
                 n_train=1 << 21, win_bs=8192, dev="cuda"):
        from .realtext import _autocast, random_projection
        self.proj = random_projection(model.cfg.d_model, dim, seed).to(dev).half()
        seq = 512
        n_win = sum(min(int(n_tokens // seq), (len(c.tokens) - 1) // seq) for c in corpora)
        n_win = min(n_win, int(n_tokens // seq))
        from .tok import TOKEN_DTYPE
        # uint16 token ids stored as int16 (torch cannot index uint16); readers mask with 0xFFFF
        wide = TOKEN_DTYPE != np.uint16
        self.vals = torch.empty(n_win * seq, dtype=torch.int32 if wide else torch.int16)
        model.eval()

        @torch.no_grad()
        def keys_of(windows):
            out = []
            bs = 8 if getattr(model.cfg, "hf", False) else 32
            for s in range(0, len(windows), bs):
                xb = torch.as_tensor(windows[s:s + bs], device=dev)
                with _autocast(dev):
                    _, h = model(xb[:, :-1], return_hidden=True)
                out.append(h.reshape(-1, h.shape[-1]).half() @ self.proj)
            return torch.cat(out)

        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(n_win, min(n_win, max(1, n_train // seq)), replace=False))
        sample = keys_of(self._windows_at(corpora, n_tokens, pick, seq))

        def batches():
            off = 0
            for w in store_window_batches(corpora, n_tokens, win_bs, seq):
                v = w[:, 1:].reshape(-1)
                v = v.astype(np.int32) if wide else v.astype(np.uint16).view(np.int16)
                self.vals[off:off + len(w) * seq] = torch.from_numpy(v)
                off += len(w) * seq
                yield keys_of(w)

        self.search = IVFPQSearch(None, n_lists, m, nprobe, sample=sample, batches=batches(), seed=seed, dev=dev,
                                  n_total=n_win * seq)

    @staticmethod
    def _windows_at(corpora, n_tokens, window_ids, seq):
        """Windows by global index over the concatenated corpora (as ``store_window_batches``)."""
        out, base, left = [], 0, int(n_tokens // seq)
        for c in corpora:
            nw = min(left, (len(c.tokens) - 1) // seq)
            sel = window_ids[(window_ids >= base) & (window_ids < base + nw)] - base
            idx = sel[:, None] * seq + np.arange(seq + 1)[None]
            out.append(c.tokens[idx].astype(np.int64))
            base += nw
            left -= nw
        return np.concatenate(out)
