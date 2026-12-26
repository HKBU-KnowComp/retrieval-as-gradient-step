"""Real-text validation: FineWeb-Edu pretraining corpus = datastore, Wikipedia as an unseen domain.

Token layout reuses cfg.special_tokens with vocab = 50257: GPT-2 id t is stored as t + 1,
0 = BOS, 50258 = EOS, 50259 = SEP, 50260 = PAD.

    prepare   stream + tokenize corpora into data/rt/*.npz, build the 8-gram bitset of the train corpus
    train     train one arm on random 512-token windows of the corpus (block-causal retrieval as in CFG)
"""
import argparse
import contextlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .datastore import Corpus as _Corpus, ChunkIndex, NgramFeaturizer, retrieve_for_batch
from .disk_guard import check_disk
from .knnlm import l2_topk, sq_norms
from .model import GPT, GPTConfig
from .tok import DATA_DIR, SP, TOKEN_DTYPE, VOCAB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.path.join(ROOT, "data", DATA_DIR)
SEQ = 512


def Corpus(tokens, offsets, gid, vocab):
    c = _Corpus(tokens, offsets, gid, vocab)
    c.sp = SP
    return c

RT_SIZES = {"r20M": (6, 8, 64), "r40M": (8, 10, 64), "r85M": (12, 12, 64),  # non-embedding params
            "r150M": (16, 14, 64), "r300M": (24, 16, 64), "r1B": (36, 24, 64)}


def _stream_docs(name, cfg, n_tokens, skip_docs=0, text_key="text"):
    import tiktoken
    from datasets import load_dataset
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset(name, cfg, split="train", streaming=True)
    docs, total, buf = [], 0, []
    t0 = time.time()
    for i, ex in enumerate(ds):
        if i < skip_docs:
            continue
        buf.append(ex[text_key])
        if len(buf) == 2048:
            for ids in enc.encode_ordinary_batch(buf, num_threads=16):
                docs.append(np.asarray(ids, dtype=np.uint16) + 1)
                total += len(ids) + 2
            buf = []
            print(f"{name}: {total / 1e6:.1f}M tokens {time.time() - t0:.0f}s", flush=True)
            if total >= n_tokens:
                break
    return docs, i + 1


def _to_corpus(docs):
    seqs = [np.concatenate([[SP["bos"]], d, [SP["eos"]]]).astype(TOKEN_DTYPE) for d in docs]
    lens = [len(s) for s in seqs]
    return Corpus(np.concatenate(seqs), np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
                  np.zeros(len(seqs), np.int32), VOCAB)


def save_corpus(c, path):
    np.savez(path, tokens=c.tokens, offsets=c.offsets)


def _mmap_npz_member(path, name):
    """Read-only memmap of an uncompressed .npz member (``np.savez``), or None if compressed."""
    import struct
    import zipfile
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name + ".npy")
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        n_name, n_extra = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(info.header_offset + 30 + n_name + n_extra)
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset, order="F" if fortran else "C")


def load_corpus(path, mmap_bytes=1 << 30):
    """Token arrays above ``mmap_bytes`` are memory-mapped (read-only) rather than loaded."""
    z = np.load(path)
    tokens = None
    if os.path.getsize(path) > mmap_bytes:
        tokens = _mmap_npz_member(path, "tokens")
    if tokens is None:
        tokens = z["tokens"]
    return Corpus(tokens, z["offsets"], np.zeros(len(z["offsets"]) - 1, np.int32), VOCAB)


def ngram_hash(tokens, n=8):
    t = tokens.astype(np.uint64)
    h = np.zeros(len(t) - n + 1, dtype=np.uint64)
    for j in range(n):
        h = h * np.uint64(1000003) + t[j:len(t) - n + 1 + j]
    return h


BITS = 34


def build_bitset(c):
    bits = np.zeros(1 << (BITS - 3), dtype=np.uint8)
    step = 50_000_000
    for s in range(0, len(c.tokens), step):
        h = ngram_hash(c.tokens[s:s + step + 7]) & np.uint64((1 << BITS) - 1)
        np.bitwise_or.at(bits, (h >> np.uint64(3)).astype(np.int64), (1 << (h & np.uint64(7))).astype(np.uint8))
    return bits


def prepare(train_tokens=400_000_000):
    os.makedirs(RT, exist_ok=True)
    check_disk(3 * 1024 ** 3)
    if not os.path.exists(os.path.join(RT, "fineweb_train.npz")):
        docs, n_seen = _stream_docs("HuggingFaceFW/fineweb-edu", "sample-10BT", train_tokens + 4_000_000)
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(docs))
        val_n = 4000
        save_corpus(_to_corpus([docs[i] for i in perm[val_n:]]), os.path.join(RT, "fineweb_train.npz"))
        save_corpus(_to_corpus([docs[i] for i in perm[:val_n]]), os.path.join(RT, "fineweb_val.npz"))
    if not os.path.exists(os.path.join(RT, "wiki_store.npz")):
        docs, _ = _stream_docs("wikimedia/wikipedia", "20231101.en", 24_000_000)
        rng = np.random.default_rng(1)
        perm = rng.permutation(len(docs))
        save_corpus(_to_corpus([docs[i] for i in perm[3000:]]), os.path.join(RT, "wiki_store.npz"))
        save_corpus(_to_corpus([docs[i] for i in perm[:3000]]), os.path.join(RT, "wiki_val.npz"))
    if not os.path.exists(os.path.join(RT, "train_8gram_bits.npy")):
        np.save(os.path.join(RT, "train_8gram_bits.npy"), build_bitset(load_corpus(os.path.join(RT, "fineweb_train.npz"))))
    print("prepared")


def prepare_code(store_tokens=24_000_000, val_docs=3000):
    """Python source files (codeparrot-clean-valid) as a third domain: a kNN / document store and
    disjoint validation files, split like the Wikipedia store and validation set."""
    if os.path.exists(os.path.join(RT, "code_val.npz")):
        return
    check_disk(int(4 * store_tokens))
    docs, _ = _stream_docs("codeparrot/codeparrot-clean-valid", None, store_tokens, text_key="content")
    perm = np.random.default_rng(2).permutation(len(docs))
    save_corpus(_to_corpus([docs[i] for i in perm[val_docs:]]), os.path.join(RT, "code_store.npz"))
    save_corpus(_to_corpus([docs[i] for i in perm[:val_docs]]), os.path.join(RT, "code_val.npz"))
    print("prepared code")


def _concat_corpora(a, b):
    return Corpus(np.concatenate([a.tokens, b.tokens]),
                  np.concatenate([a.offsets, b.offsets[1:] + len(a.tokens)]).astype(np.int64),
                  np.zeros(a.n_docs + b.n_docs, np.int32), VOCAB)


def prepare_scale(train_tokens=2e9, extra_tokens=2e9, tag="2B"):
    """``fineweb_train_{tag}.npz``: the prepare() training corpus extended to ``train_tokens`` with the
    next FineWeb-Edu documents (so every 400M-token store and model stays a prefix of it), and
    ``fineweb_extra_{tag}.npz``: ``extra_tokens`` of later documents that no model trains on, for
    stores larger than the training set. Validation stays prepare()'s ``fineweb_val.npz``."""
    out_train = os.path.join(RT, f"fineweb_train_{tag}.npz")
    out_extra = os.path.join(RT, f"fineweb_extra_{tag}.npz")
    bits = os.path.join(RT, f"train_{tag}_8gram_bits.npy")
    if not os.path.exists(out_train):
        check_disk(int(2.5 * (train_tokens + extra_tokens)))
        base = load_corpus(os.path.join(RT, "fineweb_train.npz"))
        # prepare() kept every streamed document: its training docs plus 4,000 validation docs
        n_seen = base.n_docs + 4000
        need = train_tokens - len(base.tokens)
        docs, _ = _stream_docs("HuggingFaceFW/fineweb-edu", "sample-10BT", need + extra_tokens, skip_docs=n_seen)
        cum = np.cumsum([len(d) + 2 for d in docs])
        split = int(np.searchsorted(cum, need)) + 1
        save_corpus(_to_corpus(docs[split:]), out_extra)
        grown = _concat_corpora(base, _to_corpus(docs[:split]))
        del docs, base
        save_corpus(grown, out_train)
        del grown
    if not os.path.exists(bits):
        np.save(bits, build_bitset(load_corpus(out_train)))
    print("prepared", out_train, out_extra)


def bits_path(train_file):
    stem = os.path.basename(train_file).replace(".npz", "")
    return os.path.join(RT, "train_8gram_bits.npy" if stem == "fineweb_train"
                        else f"train_{stem.split('_', 2)[-1]}_8gram_bits.npy")


# ---------------------------------------------------------------------- windows
def sample_windows(c, n, rng, T=SEQ + 1):
    starts = rng.integers(0, len(c.tokens) - T, n)
    x = np.stack([c.tokens[s:s + T] for s in starts]).astype(np.int64)
    return x, starts


def document_window_sampler(c, T=SEQ + 1):
    """Cumulative counts for uniformly sampling windows that do not cross document boundaries."""
    counts = np.maximum(np.diff(c.offsets) - T + 1, 0).astype(np.int64)
    return np.cumsum(counts)


def sample_document_windows(c, n, rng, T=SEQ + 1, cumulative=None):
    cumulative = document_window_sampler(c, T) if cumulative is None else cumulative
    if not len(cumulative) or cumulative[-1] == 0:
        raise ValueError(f"corpus has no document with at least {T} tokens")
    pick = rng.integers(0, cumulative[-1], n)
    docs = np.searchsorted(cumulative, pick, side="right")
    prev = np.where(docs > 0, cumulative[docs - 1], 0)
    starts = c.offsets[docs] + pick - prev
    x = np.stack([c.tokens[s:s + T] for s in starts]).astype(np.int64)
    return x, starts


def block_docs(c, starts, T, chunk):
    """Document id of the first target token of every block (for per-block L2 filtering)."""
    nb = (T - 1 + chunk - 1) // chunk
    pos = starts[:, None] + np.arange(nb)[None] * chunk
    return np.searchsorted(c.offsets, pos, side="right") - 1


def eval_windows(c, n, seed):
    """Non-overlapping 513-token windows from the start of distinct documents."""
    rng = np.random.default_rng(seed)
    long_docs = np.nonzero(np.diff(c.offsets) >= SEQ + 1)[0]
    pick = rng.choice(long_docs, min(n, len(long_docs)), replace=False)
    starts = c.offsets[pick]
    return np.stack([c.tokens[s:s + SEQ + 1] for s in starts]).astype(np.int64), starts


def source_docs(c, starts):
    """Document containing each flat corpus offset."""
    return np.searchsorted(c.offsets, np.asarray(starts), side="right") - 1


class DocIndex:
    """Bounded-memory n-gram index over document-contained windows.

    Keys stay resident, but key construction and exact matmul search are sharded so neither creates
    an O(n_windows * batch) temporary. Corpus tokens remain on the host and only selected evidence is
    transferred to the model device. Query expansion averages the query key with its first-stage hits.
    """

    def __init__(self, corpus, key_len=SEQ, stride=SEQ, value_len=256, dim=256, device="cuda",
                 build_bs=8192, search_chunk=65536, max_key_bytes=4 * 1024 ** 3):
        self.c = corpus
        self.key_len, self.stride, self.value_len = key_len, stride, value_len
        self.device, self.search_chunk = torch.device(device), search_chunk
        self.pad = corpus.sp["pad"]
        self.feat = NgramFeaturizer(dim=dim, ns=(2, 3, 4), pad_id=self.pad)

        lengths = np.diff(corpus.offsets).astype(np.int64)
        min_tail = max(1, key_len // 4)
        counts = np.where(lengths >= min_tail, (lengths - min_tail) // stride + 1, 1)
        self.n = int(counts.sum())
        self.start = np.empty(self.n, np.int64)
        self.cdoc = np.empty(self.n, np.int32)
        self.doc_end = np.empty(self.n, np.int64)
        out = 0
        for d in range(corpus.n_docs):
            lo, hi = int(corpus.offsets[d]), int(corpus.offsets[d + 1])
            # Include every document, and keep each key/value wholly inside that document via padding.
            n = int(counts[d])
            self.start[out:out + n] = lo + np.arange(n, dtype=np.int64) * stride
            self.cdoc[out:out + n] = d
            self.doc_end[out:out + n] = hi
            out += n
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        key_bytes = self.n * dim * torch.empty((), dtype=dtype).element_size()
        metadata_bytes = self.start.nbytes + self.cdoc.nbytes + self.doc_end.nbytes
        if key_bytes + metadata_bytes > max_key_bytes:
            raise MemoryError(f"DocIndex needs {(key_bytes + metadata_bytes) / 1024 ** 3:.2f} GiB "
                              f"(limit {max_key_bytes / 1024 ** 3:.2f} GiB)")
        self.keys = torch.empty((self.n, dim), dtype=dtype, device=self.device)
        for s in range(0, self.n, build_bs):
            win = torch.as_tensor(self._windows(np.arange(s, min(s + build_bs, self.n)), key_len),
                                  dtype=torch.long, device=self.device)
            self.keys[s:s + len(win)] = self.feat(win).to(dtype)

    def _windows(self, cid, length):
        cid = np.asarray(cid, dtype=np.int64)
        if not len(cid):
            return np.empty((0, length), np.int64)
        ok = cid >= 0
        safe = np.maximum(cid, 0)
        pos = self.start[safe, None] + np.arange(length, dtype=np.int64)[None]
        tok = self.c.tokens[np.minimum(pos, len(self.c.tokens) - 1)].astype(np.int64)
        valid = ok[:, None] & (pos < self.doc_end[safe, None])
        return np.where(valid, tok, self.pad)

    def key_bytes(self):
        return (self.keys.numel() * self.keys.element_size() + self.start.nbytes +
                self.cdoc.nbytes + self.doc_end.nbytes)

    def release(self):
        self.keys = None

    @torch.no_grad()
    def _topk(self, q, k, q_doc=None, level="L2"):
        if level not in ("L0", "L2"):
            raise ValueError("DocIndex supports L0 and L2")
        if self.n == 0 or k <= 0:
            return (torch.full((len(q), max(k, 0)), -1, dtype=torch.long, device=self.device),
                    torch.full((len(q), max(k, 0)), -torch.inf, device=self.device))
        want = min(k, self.n)
        best_s = torch.full((len(q), 0), -torch.inf, device=self.device)
        best_i = torch.empty((len(q), 0), dtype=torch.long, device=self.device)
        q_doc = None if q_doc is None else torch.as_tensor(q_doc, dtype=torch.long, device=self.device)
        for s in range(0, self.n, self.search_chunk):
            e = min(s + self.search_chunk, self.n)
            score = q @ self.keys[s:e].T
            if level == "L2" and q_doc is not None:
                docs = torch.as_tensor(self.cdoc[s:e], device=self.device)
                score.masked_fill_(docs[None] == q_doc[:, None], -torch.inf)
            take = min(want, e - s)
            val, idx = score.float().topk(take, dim=1)
            idx += s
            val, order = torch.cat([best_s, val], 1).topk(min(want, best_s.shape[1] + take), dim=1)
            idx = torch.cat([best_i, idx], 1).gather(1, order)
            best_s, best_i = val, idx
        valid = torch.isfinite(best_s)
        best_i = torch.where(valid, best_i, torch.full_like(best_i, -1))
        if want < k:
            best_i = F.pad(best_i, (0, k - want), value=-1)
            best_s = F.pad(best_s, (0, k - want), value=-torch.inf)
        return best_i, best_s

    @torch.no_grad()
    def search(self, qwin, k, level="L2", q_doc=None, expansion=4):
        q = self.feat(qwin).to(self.keys.dtype)
        if expansion:
            first, _ = self._topk(q, expansion, q_doc, level)
            valid = first >= 0
            ev = self.keys[first.clamp(min=0)] * valid[..., None]
            q = F.normalize((q + ev.sum(1)) / (1 + valid.sum(1, keepdim=True)), dim=1)
        return self._topk(q, k, q_doc, level)[0]

    @torch.no_grad()
    def retrieve(self, x, k=4, level="L2", q_doc=None, prefix=64, expansion=4):
        """Retrieve one evidence set for each query using only its observed prefix."""
        qwin = x[:, :min(prefix, x.shape[1])]
        cid = self.search(qwin, k, level=level, q_doc=q_doc, expansion=expansion)
        win = self._windows(cid.detach().cpu().numpy().reshape(-1), self.value_len)
        neigh = torch.as_tensor(win, dtype=torch.long, device=x.device).view(len(x), 1, k, self.value_len)
        return neigh, cid[:, None]


def rerank_candidates(candidate_ids, reader_scores, E):
    """Select the top E of each candidate row using stable reader-likelihood ordering."""
    candidate_ids = np.asarray(candidate_ids)
    reader_scores = np.asarray(reader_scores)
    if candidate_ids.ndim != 2 or candidate_ids.shape != reader_scores.shape:
        raise ValueError("candidate ids and reader scores must be same-shaped matrices")
    if not 1 <= E <= candidate_ids.shape[1]:
        raise ValueError("E must be between 1 and the candidate count")
    scores = np.where(candidate_ids >= 0, reader_scores, -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :E]
    return np.take_along_axis(candidate_ids, order, axis=1)


def paired_nll_gate(baseline, reranked, threshold=0.05, n_boot=10000, seed=0, confidence=0.95):
    """Paired per-window baseline-minus-reranked NLL with a percentile bootstrap CI."""
    baseline = np.asarray(baseline, dtype=np.float64)
    reranked = np.asarray(reranked, dtype=np.float64)
    if baseline.ndim != 1 or baseline.shape != reranked.shape:
        raise ValueError("baseline and reranked NLL must be same-shaped vectors")
    keep = np.isfinite(baseline) & np.isfinite(reranked)
    diff = baseline[keep] - reranked[keep]
    if not len(diff):
        raise ValueError("no finite paired NLL values")
    if n_boot < 1 or not 0 < confidence < 1:
        raise ValueError("n_boot must be positive and confidence must be between 0 and 1")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, np.float64)
    # Bound bootstrap memory even for large evaluation sets.
    batch = max(1, min(n_boot, max(1, 1_000_000 // len(diff))))
    for s in range(0, n_boot, batch):
        e = min(s + batch, n_boot)
        pick = rng.integers(0, len(diff), size=(e - s, len(diff)))
        means[s:e] = diff[pick].mean(1)
    alpha = (1.0 - confidence) / 2
    improvement = float(diff.mean())
    return {
        "n_windows": int(len(diff)),
        "baseline_nll": float(baseline[keep].mean()),
        "reranked_nll": float(reranked[keep].mean()),
        "improvement": improvement,
        "ci_low": float(np.quantile(means, alpha)),
        "ci_high": float(np.quantile(means, 1.0 - alpha)),
        "confidence": float(confidence),
        "threshold": float(threshold),
        "pass": bool(improvement >= threshold),
    }


def store_swap_gate(stores, threshold=0.05, n_boot=10000, seed=0, confidence=0.95):
    """Whether replacing the FineWeb store by Wikipedia improves Wikipedia NLL."""
    try:
        fineweb = stores["fineweb"]["per_window_nll"]["reranked"]
        wikipedia = stores["wikipedia"]["per_window_nll"]["reranked"]
    except KeyError as exc:
        raise ValueError(f"missing completed store-swap result: {exc}") from exc
    gate = paired_nll_gate(
        fineweb, wikipedia, threshold=threshold, n_boot=n_boot,
        seed=seed, confidence=confidence,
    )
    gate["fineweb_store_nll"] = gate.pop("baseline_nll")
    gate["wikipedia_store_nll"] = gate.pop("reranked_nll")
    gate["criterion"] = (
        f"Wikipedia validation NLL improvement after replacing the FineWeb "
        f"store by Wikipedia >= {threshold}"
    )
    return gate


def _autocast(device):
    if os.environ.get("NPSCALE_NO_AMP") == "1":
        return contextlib.nullcontext()
    device = torch.device(device)
    return (torch.autocast("cuda", dtype=torch.float16)
            if device.type == "cuda" else contextlib.nullcontext())


@torch.no_grad()
def prefix_candidates(index, windows, R, prefix, candidate_bs=16, q_doc=None, expansion=4):
    """Retrieve candidates using exactly windows[:, :prefix], optionally excluding source documents."""
    windows = np.asarray(windows)
    if windows.ndim != 2 or not 1 <= prefix <= windows.shape[1]:
        raise ValueError("windows must be a matrix and prefix must fit within it")
    if R < 1 or candidate_bs < 1:
        raise ValueError("R and candidate_bs must be positive")
    q_doc = None if q_doc is None else np.asarray(q_doc)
    if q_doc is not None and q_doc.shape != (len(windows),):
        raise ValueError("q_doc must have one source document per window")
    rows = []
    for s in range(0, len(windows), candidate_bs):
        e = min(s + candidate_bs, len(windows))
        q = torch.as_tensor(windows[s:e, :prefix], dtype=torch.long, device=index.device)
        source = None if q_doc is None else q_doc[s:e]
        level = "L0" if source is None else "L2"
        ids = index.search(q, R, level=level, q_doc=source, expansion=expansion)
        rows.append(ids.detach().cpu().numpy())
    return np.concatenate(rows) if rows else np.empty((0, R), np.int64)


@torch.no_grad()
def reader_prefix_scores(model, windows, candidate_ids, index, prefix, reader_bs=4, device=None):
    """Score each candidate with log p(physically-truncated query prefix | one candidate)."""
    windows = np.asarray(windows)
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    if windows.ndim != 2 or candidate_ids.ndim != 2 or len(windows) != len(candidate_ids):
        raise ValueError("windows and candidate ids must be aligned matrices")
    if not 2 <= prefix <= windows.shape[1]:
        raise ValueError("prefix must contain at least two tokens and fit within each window")
    if reader_bs < 1:
        raise ValueError("reader_bs must be positive")
    device = torch.device(device) if device is not None else next(model.parameters()).device
    n, R = candidate_ids.shape
    qflat = np.repeat(np.arange(n), R)
    cflat = candidate_ids.reshape(-1)
    scores = np.full(len(cflat), -np.inf, np.float64)
    valid = np.nonzero(cflat >= 0)[0]
    model.eval()
    for s in range(0, len(valid), reader_bs):
        take = valid[s:s + reader_bs]
        # Materialize only the observed prefix: suffix tokens never enter the teacher call.
        query = torch.as_tensor(windows[qflat[take], :prefix], dtype=torch.long, device=device)
        evidence = index._windows(cflat[take], index.value_len)
        neigh = torch.as_tensor(evidence, dtype=torch.long, device=device)[:, None, None, :]
        with _autocast(device):
            logits = model(query[:, :-1], neighbors=neigh)
        lp = -F.cross_entropy(logits.float().transpose(1, 2), query[:, 1:], reduction="none")
        scores[take] = lp.sum(1).cpu().numpy()
    return scores.reshape(n, R)


@torch.no_grad()
def reader_window_nll(model, windows, evidence_ids, index, prefix, reader_bs=4, device=None):
    """Per-window NLL for target tokens strictly after the retrieval prefix."""
    windows = np.asarray(windows)
    evidence_ids = np.asarray(evidence_ids, dtype=np.int64)
    if windows.ndim != 2 or evidence_ids.ndim != 2 or len(windows) != len(evidence_ids):
        raise ValueError("windows and evidence ids must be aligned matrices")
    if not 1 <= prefix < windows.shape[1]:
        raise ValueError("prefix must leave at least one target token")
    if reader_bs < 1:
        raise ValueError("reader_bs must be positive")
    device = torch.device(device) if device is not None else next(model.parameters()).device
    out = np.empty(len(windows), np.float64)
    model.eval()
    E = evidence_ids.shape[1]
    for s in range(0, len(windows), reader_bs):
        e = min(s + reader_bs, len(windows))
        ids = evidence_ids[s:e]
        evidence = index._windows(ids.reshape(-1), index.value_len)
        neigh = torch.as_tensor(evidence, dtype=torch.long, device=device).view(e - s, 1, E, index.value_len)
        query = torch.as_tensor(windows[s:e], dtype=torch.long, device=device)
        with _autocast(device):
            logits = model(query[:, :-1], neighbors=neigh)
        nll = F.cross_entropy(logits.float().transpose(1, 2), query[:, 1:], reduction="none")
        # nll[:, prefix - 1] predicts query[:, prefix], the first token not seen by retrieval.
        out[s:e] = nll[:, prefix - 1:].mean(1).cpu().numpy()
    return out


def build_model(size, arm, set_mode="set", chunk=64):
    L, H, Dh = RT_SIZES[size]
    if arm == "setx":
        cca_layers, set_mode = list(range(L)), "deep"
    else:
        cca_layers = sorted({L // 2, L - 1}) if arm == "cca" else []
    cfg = GPTConfig(vocab_size=SP["n_tokens"], n_layer=L, n_head=H, d_head=Dh, block_size=SEQ + 256, pos="rope",
                    cca_layers=cca_layers, n_enc_layer=1, chunk=chunk,
                    set_mode=set_mode, pad_id=SP["pad"])
    return GPT(cfg)


@torch.no_grad()
def window_nll(model, x, index=None, k=4, level="L0", q_doc=None, starts=None, bits=None, bs=16, dev="cuda",
               retrieval_prefix=64, expansion=4, score_start=0):
    """Mean NLL over all target tokens; with `bits`, also split by whether the 8-gram ending at the
    target occurs in the training corpus (memorizable) or not (novel). `score_start` excludes a
    retrieval prefix from scoring when document retrieval used that prefix."""
    model.eval()
    tot = {"all": [0.0, 0], "seen8": [0.0, 0], "novel8": [0.0, 0]}
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s:s + bs], device=dev)
        neigh = None
        if index is not None and model.cfg.cca_layers:
            qd = None if q_doc is None else torch.as_tensor(q_doc[s:s + bs], device=dev)
            if isinstance(index, DocIndex):
                neigh, _ = index.retrieve(xb[:, :-1], k, level, q_doc=qd, prefix=retrieval_prefix,
                                          expansion=expansion)
            else:
                qo = None if starts is None else torch.as_tensor(starts[s:s + bs], device=dev)
                neigh, _ = retrieve_for_batch(index, xb[:, :-1], k, level, model.cfg.chunk, q_doc=qd, q_off=qo)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(xb[:, :-1], neighbors=neigh)
        nll = F.cross_entropy(lg.float().transpose(1, 2), xb[:, 1:], reduction="none")
        active = torch.arange(nll.shape[1], device=dev) >= max(score_start - 1, 0)
        tot["all"][0] += nll[:, active].sum().item()
        tot["all"][1] += nll[:, active].numel()
        if bits is not None:
            for b in range(len(xb)):
                row = x[s + b]
                h = ngram_hash(row) & np.uint64((1 << BITS) - 1)
                seen = (bits[(h >> np.uint64(3)).astype(np.int64)] >> (h & np.uint64(7)).astype(np.uint8)) & 1
                m = torch.zeros(SEQ, dtype=torch.bool, device=dev)
                m[7 - 1:] = torch.as_tensor(seen.astype(bool), device=dev)[:SEQ - 6]
                m &= active
                v = nll[b]
                tot["seen8"][0] += v[m].sum().item(); tot["seen8"][1] += int(m.sum())
                m2 = active & ~m
                m2[:6] = False
                tot["novel8"][0] += v[m2].sum().item(); tot["novel8"][1] += int(m2.sum())
    out = {k: v[0] / max(v[1], 1) for k, v in tot.items() if v[1]}
    if bits is not None:
        out["frac_seen8"] = tot["seen8"][1] / max(tot["all"][1], 1)
    return out


def train(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--arm", default="param", choices=["param", "cca", "setx"])
    p.add_argument("--size", default="r20M", choices=list(RT_SIZES))
    p.add_argument("--tokens", type=float, default=4e8)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--leak", default="L2")
    p.add_argument("--set_mode", default="set")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--kmin", type=int, default=1)
    p.add_argument("--ndrop", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--value_len", type=int, default=128)
    p.add_argument("--E", type=int, default=4, help="setx evidence windows per query")
    p.add_argument("--evidence_len", type=int, default=256)
    p.add_argument("--retrieval_prefix", type=int, default=64)
    p.add_argument("--expansion", type=int, default=4, help="first-stage hits averaged into the query key")
    p.add_argument("--index_dim", type=int, default=256)
    p.add_argument("--index_max_gb", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_file", default="fineweb_train.npz", help="corpus under data/rt")
    p.add_argument("--micro_bs", type=int, default=0,
                   help="per-GPU micro-batch (gradient accumulation); 0 = bs / world size")
    p.add_argument("--seq", type=int, default=SEQ, help="training sequence length (param arm only)")
    p.add_argument("--init", default="", help="continue from this run's model_fp16.pt (param arm only)")
    a = p.parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1 and a.arm != "param":
        raise ValueError("multi-GPU training is only implemented for the param arm")
    micro = a.micro_bs or a.bs // world
    if a.bs % (world * micro):
        raise ValueError("--bs must be a multiple of world size * --micro_bs")
    accum = a.bs // (world * micro)
    if accum > 1 and a.arm != "param":
        raise ValueError("gradient accumulation is only implemented for the param arm")
    if a.arm == "setx" and a.size != "r20M":
        raise ValueError("the real-text setx arm is currently scoped to r20M")
    if a.evidence_len > 256:
        raise ValueError("--evidence_len is capped at 256")
    if not 1 <= a.retrieval_prefix <= SEQ:
        raise ValueError("--retrieval_prefix must be between 1 and 512")
    if a.E < 1:
        raise ValueError("--E must be positive")
    if (a.seq != SEQ or a.init) and a.arm != "param":
        raise ValueError("--seq and --init are only implemented for the param arm")
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "results.json")):
        return
    check_disk(1024 ** 3)
    dev = "cuda"
    if world > 1:
        import torch.distributed as dist
        dev = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(dev)
        dist.init_process_group("nccl")
    torch.manual_seed(a.seed)
    # rank 0 of a multi-GPU run draws its own stream; a single-GPU run keeps the seed-only stream
    rng = np.random.default_rng(a.seed if world == 1 else [a.seed, rank])
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    corpus = load_corpus(os.path.join(RT, a.train_file))
    model = build_model(a.size, a.arm, a.set_mode, a.chunk).to(dev)
    if a.init:
        st = torch.load(os.path.join(ROOT, "runs", a.init, "model_fp16.pt"), map_location=dev)
        model.load_state_dict({k: v.float() for k, v in st["model"].items()})
    doc_sampler = document_window_sampler(corpus) if a.arm == "setx" else None
    index = None
    if a.arm == "cca":
        index = ChunkIndex(corpus, key_len=a.chunk, stride=a.chunk // 2, value_len=a.value_len,
                           featurizer=NgramFeaturizer(dim=256, ns=(2, 3, 4), pad_id=SP["pad"]), device=dev,
                           build_dups=False)
    elif a.arm == "setx":
        index = DocIndex(corpus, value_len=a.evidence_len, dim=a.index_dim, device=dev,
                         max_key_bytes=int(a.index_max_gb * 1024 ** 3))
    steps = int(a.tokens / (a.bs * a.seq))
    n_params = sum(p_.numel() for p_ in model.parameters())
    n_nonemb = n_params - model.wte.weight.numel()
    cfg_path = os.path.join(out, "config.json")
    ck = os.path.join(out, "latest.pt")
    cfg_dump = dict(vars(a), steps=steps, n_params=n_params, n_nonemb=n_nonemb, model=model.cfg.to_dict(),
                    spec="realtext", n_docs=corpus.n_docs, pos="rope", mode="sim",
                    index_bytes=int(index.key_bytes()) if index else 0)
    if os.path.exists(ck) and os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        # Older param/cca configs predate the setx-only flags; compare every argument they did record.
        changed = [key for key, value in vars(a).items() if key in old and old[key] != value]
        if changed:
            raise ValueError(f"restart arguments differ from config.json: {', '.join(changed)}")
    else:
        json.dump(cfg_dump, open(cfg_path, "w"), indent=1)
    decay = [q for n_, q in model.named_parameters() if q.dim() >= 2 and "wte" not in n_]
    no_decay = [q for n_, q in model.named_parameters() if not (q.dim() >= 2 and "wte" not in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")
    step0 = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step0 = st["step"]
        if world > 1:
            # only rank 0's stream is checkpointed; every rank restarts a fresh per-step stream
            rng = np.random.default_rng([a.seed, rank, step0])
        elif "rng_state" in st:
            rng.bit_generator.state = st["rng_state"]
        else:
            rng = np.random.default_rng([a.seed, step0])
        if "gen_state" in st:
            gen.set_state(st["gen_state"])
    fwd = model
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel
        fwd = DistributedDataParallel(model, device_ids=[torch.device(dev).index])
    from .train import augment
    log = open(os.path.join(out, "metrics.jsonl"), "a") if rank == 0 else None
    t0 = time.time()
    warm = 500
    for step in range(step0, steps):
        model.train()
        lr_t = a.lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr_t
        if isinstance(index, DocIndex):
            x, starts = sample_document_windows(corpus, a.bs, rng, cumulative=doc_sampler)
        else:
            x, starts = sample_windows(corpus, a.bs // world, rng, T=a.seq + 1)
        opt.zero_grad(set_to_none=True)
        for j in range(accum):
            xb = torch.as_tensor(x[j * micro:(j + 1) * micro], device=dev)
            neigh = None
            if isinstance(index, DocIndex):
                qd = source_docs(corpus, starts)
                neigh, _ = index.retrieve(xb[:, :-1], a.E, a.leak, q_doc=qd, prefix=a.retrieval_prefix,
                                          expansion=a.expansion)
            elif index is not None:
                qd = torch.as_tensor(block_docs(corpus, starts, SEQ + 1, a.chunk), device=dev)
                neigh, _ = retrieve_for_batch(index, xb[:, :-1], a.k, a.leak, a.chunk, q_doc=qd,
                                              q_off=torch.as_tensor(starts, device=dev))
                neigh = augment(neigh, rng, a.kmin, a.ndrop, a.noise, index, gen)
            sync = contextlib.nullcontext() if world == 1 or j == accum - 1 else fwd.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = fwd(xb[:, :-1], neighbors=neigh)
                    if isinstance(index, DocIndex):
                        # Retrieval sees this prefix, so only later targets are leak-free training examples.
                        loss = F.cross_entropy(lg[:, a.retrieval_prefix - 1:].float().reshape(-1, lg.shape[-1]),
                                               xb[:, a.retrieval_prefix:].reshape(-1))
                    else:
                        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
                scaler.scale(loss / accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % 100 == 0 and rank == 0:
            rec = {"step": step + 1, "loss": loss.item(), "lr": lr_t, "tok_per_s": (step + 1 - step0) * a.bs * a.seq / (time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            if (step + 1) % 2000 == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "step": step + 1, "rng_state": rng.bit_generator.state,
                            "gen_state": gen.get_state()}, ck)
                print(rec, flush=True)
    if world > 1:
        dist.barrier()
        if rank != 0:
            dist.destroy_process_group()
            return
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()}, "cfg": model.cfg.to_dict()},
               os.path.join(out, "model_fp16.pt"))
    res = {"train_time_s": time.time() - t0, "n_params": n_params, "n_nonemb": n_nonemb, "steps": steps}
    res.update(evaluate_rt(model, corpus, index, a.E if isinstance(index, DocIndex) else a.k, dev,
                           retrieval_prefix=a.retrieval_prefix, expansion=a.expansion,
                           index_max_bytes=int(a.index_max_gb * 1024 ** 3), train_file=a.train_file))
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    print(json.dumps(res))
    if world > 1:
        dist.destroy_process_group()


def evaluate_rt(model, corpus, index, k, dev, retrieval_prefix=64, expansion=4,
                index_max_bytes=4 * 1024 ** 3, train_file="fineweb_train.npz"):
    from .benchmarks import run_benchmarks
    res = {}
    is_doc = isinstance(index, DocIndex)
    score_start = retrieval_prefix if is_doc else 0
    bits = np.load(bits_path(train_file))
    val = load_corpus(os.path.join(RT, "fineweb_val.npz"))
    xv, _ = eval_windows(val, 1000, 0)
    r = window_nll(model, xv, index=index, k=k, bits=bits, dev=dev, retrieval_prefix=retrieval_prefix,
                   expansion=expansion, score_start=score_start)
    res.update({f"fw_{kk}": v for kk, v in r.items()})
    if index is not None:
        r0 = window_nll(model, xv, index=None, bits=bits, dev=dev, score_start=score_start)
        res.update({f"fw_noretr_{kk}": v for kk, v in r0.items()})
    wv = load_corpus(os.path.join(RT, "wiki_val.npz"))
    xw, _ = eval_windows(wv, 1000, 0)
    res["wiki_nll"] = window_nll(model, xw, index=index, k=k, dev=dev,
                                  retrieval_prefix=retrieval_prefix, expansion=expansion,
                                  score_start=score_start)["all"]
    if index is not None:
        res["wiki_nll_noretr"] = window_nll(model, xw, index=None, dev=dev,
                                             score_start=score_start)["all"]
    # memorization: windows from the training corpus, retrieval with the source document allowed / excluded
    rng = np.random.default_rng(3)
    if is_doc:
        xt, st = sample_document_windows(corpus, 500, rng)
    else:
        xt, st = sample_windows(corpus, 500, rng)
    if index is not None:
        qd = source_docs(corpus, st) if is_doc else block_docs(corpus, st, SEQ + 1, model.cfg.chunk)
        for lvl in ("L0", "L2"):
            res[f"train_nll_{lvl}"] = window_nll(
                model, xt, index=index, k=k, level=lvl, q_doc=qd, starts=st, dev=dev,
                retrieval_prefix=retrieval_prefix, expansion=expansion, score_start=score_start)["all"]
    else:
        res["train_nll"] = window_nll(model, xt, dev=dev)["all"]
    # The benchmark helper implements block-causal ChunkIndex retrieval. For document retrieval,
    # report the no-retrieval benchmark rather than silently applying the incompatible protocol.
    res.update(run_benchmarks(model, None if is_doc else index, k, dev))
    if is_doc:
        res["benchmark_retrieval"] = False
        res["retrieval_score_start"] = score_start
    if index is not None:
        wiki_store = load_corpus(os.path.join(RT, "wiki_store.npz"))
        if is_doc:
            # A true store swap: replace FineWeb by Wikipedia, without retraining the reader.
            cfg = (index.key_len, index.stride, index.value_len, index.feat.dim, index.search_chunk)
            index.release()
            torch.cuda.empty_cache()
            idx2 = DocIndex(wiki_store, key_len=cfg[0], stride=cfg[1], value_len=cfg[2], dim=cfg[3],
                            device=dev, search_chunk=cfg[4], max_key_bytes=index_max_bytes)
            res["wiki_store_index_bytes"] = int(idx2.key_bytes())
            res["wiki_nll_swapped_store"] = window_nll(
                model, xw, index=idx2, k=k, dev=dev, retrieval_prefix=retrieval_prefix,
                expansion=expansion, score_start=score_start)["all"]
        else:
            # Preserve the v1 ChunkIndex protocol (FineWeb plus the unseen domain).
            kl, st, vl, feat = index.key_len, index.stride, index.value_len, index.feat
            index.keys = index.tok = None
            torch.cuda.empty_cache()
            idx2 = ChunkIndex(corpus.concat(wiki_store), key_len=kl, stride=st, value_len=vl,
                              featurizer=feat, device=dev, build_dups=False)
            res["wiki_nll_swapped_store"] = window_nll(model, xw, index=idx2, k=k, dev=dev)["all"]
    return res


def evaluate_main(argv):
    """Write results.json for a finished parametric run from its saved weights, for runs whose
    end-of-training evaluation did not complete."""
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    a = p.parse_args(argv)
    out = os.path.join(ROOT, "runs", a.name)
    cfg = json.load(open(os.path.join(out, "config.json")))
    model = load_rt_model(a.name)
    res = {k: cfg[k] for k in ("n_params", "n_nonemb", "steps")}
    res.update(evaluate_rt(model, load_corpus(os.path.join(RT, cfg["train_file"])), None, cfg.get("k", 0),
                           "cuda", train_file=cfg["train_file"]))
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    ck = os.path.join(out, "latest.pt")
    if os.path.exists(ck):
        os.remove(ck)
    print(json.dumps(res))


def load_rt_model(name, dev="cuda"):
    cfg_path = os.path.join(ROOT, "runs", name, "config.json")
    hf_cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    if "hf" in hf_cfg:
        from .hf import load_hf
        local = os.path.join(ROOT, "runs", name, "hf")
        dtype = getattr(torch, hf_cfg.get("dtype", "float32"))
        return load_hf(local if os.path.isdir(local) else hf_cfg["hf"], dev, dtype,
                       split2=bool(hf_cfg.get("split2", False))).eval()
    st = torch.load(os.path.join(ROOT, "runs", name, "model_fp16.pt"), map_location=dev)
    model = GPT(GPTConfig(**st["cfg"])).to(dev)
    model.load_state_dict({k: v.float() for k, v in st["model"].items()})
    return model.eval()


def _atomic_gate_part(obj, out):
    """Atomically update the resumable part file without creating the completion marker."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    part = out + ".part"
    tmp = part + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, part)


def teacher_gate_main(argv=None):
    """Expensive real-text reader-likelihood reranking feasibility gate."""
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_setx_r20M")
    p.add_argument("--n_eval", type=int, default=256)
    p.add_argument("--R", type=int, default=64)
    p.add_argument("--E", type=int, default=4)
    p.add_argument("--retrieval_prefix", type=int, default=64)
    p.add_argument("--expansion", type=int, default=4)
    p.add_argument("--candidate_bs", type=int, default=16)
    p.add_argument("--reader_bs", type=int, default=4)
    p.add_argument("--index_build_bs", type=int, default=8192)
    p.add_argument("--index_search_chunk", type=int, default=65536)
    p.add_argument("--index_max_gb", type=float, default=4.0)
    p.add_argument("--bootstrap_samples", type=int, default=10000)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if not 1 <= a.E <= a.R:
        p.error("E must be positive and no larger than R")
    if not 2 <= a.retrieval_prefix <= SEQ:
        p.error("retrieval_prefix must be between 2 and 512")
    if min(a.n_eval, a.candidate_bs, a.reader_bs, a.bootstrap_samples) < 1:
        p.error("evaluation and microbatch sizes must be positive")
    if a.index_max_gb <= 0:
        p.error("index_max_gb must be positive")

    run_dir = os.path.join(ROOT, "runs", a.run)
    checkpoint = os.path.join(run_dir, "model_fp16.pt")
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"completed checkpoint not found: {checkpoint}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"run config not found: {config_path}")
    with open(config_path) as f:
        run_cfg = json.load(f)
    if run_cfg.get("arm") != "setx" or run_cfg.get("size") != "r20M":
        raise ValueError("the teacher gate requires a completed setx r20M run")
    out = a.out or os.path.join(run_dir, "teacher_gate.json")
    if os.path.exists(out) and not a.overwrite:
        print("already done", out)
        return

    cfg = {
        "run": a.run, "n_eval": a.n_eval, "R": a.R, "E": a.E,
        "retrieval_prefix": a.retrieval_prefix, "expansion": a.expansion,
        "candidate_bs": a.candidate_bs, "reader_bs": a.reader_bs,
        "index_build_bs": a.index_build_bs, "index_search_chunk": a.index_search_chunk,
        "index_max_gb": a.index_max_gb, "bootstrap_samples": a.bootstrap_samples,
        "confidence": a.confidence, "threshold": a.threshold, "seed": a.seed,
        "device": a.device,
    }
    part = out + ".part"
    if os.path.exists(part) and not a.overwrite:
        with open(part) as f:
            res = json.load(f)
        if res.get("config") != cfg:
            raise ValueError(f"{part} has a different config; use --overwrite or another --out")
    else:
        res = {"config": cfg, "stores": {}}

    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    model = load_rt_model(a.run, device)
    if model.cfg.set_mode != "deep" or not model.cfg.cca_layers:
        raise ValueError("the teacher gate requires the deep setx reader")
    wiki_val = load_corpus(os.path.join(RT, "wiki_val.npz"))
    windows, starts = eval_windows(wiki_val, a.n_eval, a.seed)
    expected_starts = starts.astype(np.int64).tolist()
    if "window_starts" in res and res["window_starts"] != expected_starts:
        raise ValueError(f"{part} has different evaluation windows")
    res["window_starts"] = expected_starts
    res["n_windows"] = len(windows)
    _atomic_gate_part(res, out)

    evidence_len = int(run_cfg.get("evidence_len", 256))
    index_dim = int(run_cfg.get("index_dim", 256))
    max_bytes = int(a.index_max_gb * 1024 ** 3)
    stores = [
        ("fineweb", os.path.join(RT, "fineweb_train.npz")),
        ("wikipedia", os.path.join(RT, "wiki_store.npz")),
    ]
    for store_name, store_path in stores:
        row = res["stores"].setdefault(store_name, {
            "store_path": os.path.relpath(store_path, ROOT),
            # prepare() makes Wikipedia validation and store disjoint; FineWeb is a different corpus.
            "source_document_exclusion": False,
        })
        corpus = load_corpus(store_path)
        index = DocIndex(
            corpus, value_len=evidence_len, dim=index_dim, device=device,
            build_bs=a.index_build_bs, search_chunk=a.index_search_chunk,
            max_key_bytes=max_bytes,
        )
        row["index_windows"] = index.n
        row["index_bytes"] = int(index.key_bytes())

        candidates = np.asarray(row.get("candidate_ids", []), dtype=np.int64)
        if candidates.shape != (len(windows), a.R):
            candidates = prefix_candidates(
                index, windows, a.R, a.retrieval_prefix, a.candidate_bs,
                q_doc=None, expansion=a.expansion,
            )
            row["candidate_ids"] = candidates.tolist()
            _atomic_gate_part(res, out)

        scores = np.asarray(row.get("reader_scores", []), dtype=np.float64)
        reranked = np.asarray(row.get("reranked_ids", []), dtype=np.int64)
        if scores.shape != candidates.shape or reranked.shape != (len(windows), a.E):
            scores = reader_prefix_scores(
                model, windows, candidates, index, a.retrieval_prefix,
                a.reader_bs, device,
            )
            reranked = rerank_candidates(candidates, scores, a.E)
            row["reader_scores"] = scores.tolist()
            row["reranked_ids"] = reranked.tolist()
            _atomic_gate_part(res, out)

        baseline = candidates[:, :a.E]
        nll = row.setdefault("per_window_nll", {})
        base_nll = np.asarray(nll.get("ngram", []), dtype=np.float64)
        if base_nll.shape != (len(windows),):
            base_nll = reader_window_nll(
                model, windows, baseline, index, a.retrieval_prefix,
                a.reader_bs, device,
            )
            nll["ngram"] = base_nll.tolist()
            _atomic_gate_part(res, out)
        rerank_nll = np.asarray(nll.get("reranked", []), dtype=np.float64)
        if rerank_nll.shape != (len(windows),):
            rerank_nll = reader_window_nll(
                model, windows, reranked, index, a.retrieval_prefix,
                a.reader_bs, device,
            )
            nll["reranked"] = rerank_nll.tolist()
            _atomic_gate_part(res, out)
        row["reranking_gain"] = paired_nll_gate(
            base_nll, rerank_nll, threshold=a.threshold,
            n_boot=a.bootstrap_samples, seed=a.seed, confidence=a.confidence,
        )
        _atomic_gate_part(res, out)
        index.release()
        del index, corpus
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(store_name, json.dumps(row["reranking_gain"]), flush=True)

    res["gate"] = store_swap_gate(
        res["stores"], threshold=a.threshold, n_boot=a.bootstrap_samples,
        seed=a.seed, confidence=a.confidence,
    )
    res["status"] = "complete"
    _atomic_gate_part(res, out)
    os.replace(out + ".part", out)
    print(json.dumps(res["gate"]), flush=True)


def random_projection(d, dim, seed=0):
    """Scaled orthonormal (d, dim) projection of hidden states to kNN keys."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, dim, generator=g))
    return q * (d / dim) ** 0.5


class TokenStore:
    """Token-level kNN-LM datastore (keys = final hidden states, randomly projected to `dim`)."""

    def __init__(self, model, windows, dim=128, dev="cuda", seed=0, host=False, host_seg=1 << 24):
        """``host=True`` keeps keys in CPU memory and streams them to the GPU in ``host_seg``-key
        segments at search time, for stores larger than GPU memory; search should then receive
        many queries per call."""
        d = model.cfg.d_model
        self.proj = random_projection(d, dim, seed).to(dev).half()
        self.dev, self.host, self.host_seg = dev, host, host_seg
        per = windows.shape[1] - 1
        n = len(windows) * per
        self.keys = torch.empty(n, dim, dtype=torch.float16, device="cpu" if host else dev)
        self.vals = torch.empty(n, dtype=torch.int32, device=dev)
        knorm = torch.empty(n, dtype=torch.float32, device="cpu" if host else dev)
        # 150k-token vocabularies (pretrained HF models) make 32-window logits ~5GB
        bs = 8 if getattr(model.cfg, "hf", False) else 32
        with torch.no_grad():
            for s in range(0, len(windows), bs):
                xb = torch.as_tensor(windows[s:s + bs], device=dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    _, h = model(xb[:, :-1], return_hidden=True)
                a, e = s * per, (s + len(xb)) * per
                kb = h.reshape(-1, d).half() @ self.proj
                self.keys[a:e] = kb.to(self.keys.device)
                knorm[a:e] = (kb.float() ** 2).sum(1).to(knorm.device)
                self.vals[a:e] = xb[:, 1:].reshape(-1).int()
        self.segs = [(self.keys, knorm)]

    def add(self, other):
        """Append another store's keys as a separate segment (concatenating would double peak GPU memory)."""
        self.segs += other.segs
        self.vals = torch.cat([self.vals, other.vals])

    def _device_segments(self):
        for keys, knorm in self.segs:
            if keys.device.type == "cuda":
                yield keys, knorm
                continue
            for s in range(0, len(keys), self.host_seg):
                yield (keys[s:s + self.host_seg].to(self.dev, non_blocking=True),
                       knorm[s:s + self.host_seg].to(self.dev, non_blocking=True))

    @torch.no_grad()
    def search(self, h, k):
        return self.search_projected(h.half() @ self.proj, k)

    @torch.no_grad()
    def search_projected(self, q, k):
        best_d = best_i = None
        off = 0
        for keys, knorm in self._device_segments():
            dist, idx = l2_topk(q, keys, knorm, k)
            idx = idx + off
            off += len(keys)
            if best_d is None:
                best_d, best_i = dist, idx
            else:
                cd, ci = torch.cat([best_d, dist], 1), torch.cat([best_i, idx], 1)
                best_d, o = cd.topk(k, dim=1, largest=False)
                best_i = ci.gather(1, o)
        return best_d, best_i


@torch.no_grad()
def knn_window_eval(model, store, x, k=32, temps=(0.3, 1.0, 3.0), lams=(0.0, 0.1, 0.25, 0.5), bits=None,
                    dev="cuda"):
    """NLL of (1-lam) p_LM + lam p_kNN on target tokens; temps are multiples of the median top-1 distance.
    Returns {(temp, lam): {slice: nll}} with slices all / seen8 / novel8 (8-gram in the kNN store or not)."""
    acc = {}
    scale = None
    for s in range(0, len(x), 8):
        xb = torch.as_tensor(x[s:s + 8], device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg, h = model(xb[:, :-1], return_hidden=True)
        y = xb[:, 1:].reshape(-1)
        pl = F.log_softmax(lg.float().reshape(-1, lg.shape[-1]), -1).gather(1, y[:, None]).squeeze(1)
        dist, idx = store.search(h.reshape(-1, h.shape[-1]), k)
        if scale is None:
            scale = dist[:, 0].median().clamp(min=1e-3).item()
        hit = (store.vals[idx] == y[:, None].int()).float()
        masks = {"all": torch.ones_like(y, dtype=torch.bool)}
        if bits is not None:
            seen = []
            for b in range(len(xb)):
                hh = ngram_hash(x[s + b]) & np.uint64((1 << BITS) - 1)
                sv = (bits[(hh >> np.uint64(3)).astype(np.int64)] >> (hh & np.uint64(7)).astype(np.uint8)) & 1
                m = np.zeros(SEQ, bool)
                m[6:] = sv[:SEQ - 6].astype(bool)
                nm = ~m
                nm[:6] = False
                seen.append((m, nm))
            masks["seen8"] = torch.as_tensor(np.concatenate([a for a, _ in seen]), device=dev)
            masks["novel8"] = torch.as_tensor(np.concatenate([b for _, b in seen]), device=dev)
        for t in temps:
            w = F.softmax(-dist / (t * scale), 1)
            pk = (w * hit).sum(1)
            for lam in lams:
                lp = torch.log((1 - lam) * pl.exp() + lam * pk + 1e-30)
                for name, m in masks.items():
                    a = acc.setdefault((t, lam, name), [0.0, 0])
                    a[0] -= lp[m].sum().item(); a[1] += int(m.sum())
    out = {}
    for (t, lam, name), (v, n) in acc.items():
        out.setdefault(f"t{t}_l{lam}", {})[name] = v / max(n, 1)
    return out


def knn_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--n_eval", type=int, default=300)
    a = p.parse_args(argv)
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    corpus = load_corpus(os.path.join(RT, "fineweb_train.npz"))
    nw = int(a.store_tokens / SEQ)
    T = SEQ + 1
    sw = np.stack([corpus.tokens[i * SEQ:i * SEQ + T] for i in range(nw)]).astype(np.int64)
    store = TokenStore(model, sw, dev=dev)
    sub = Corpus(corpus.tokens[:nw * SEQ + 1], np.array([0, nw * SEQ + 1]), np.zeros(1, np.int32), VOCAB)
    bits = build_bitset(sub)
    res = {"store_tokens": int(len(store.vals)), "store_bytes": int(store.keys.numel() * 2 + store.vals.numel() * 4)}
    val = load_corpus(os.path.join(RT, "fineweb_val.npz"))
    xv, _ = eval_windows(val, a.n_eval, 0)
    res["fw_val"] = knn_window_eval(model, store, xv, bits=bits, dev=dev)
    rng = np.random.default_rng(5)
    pick = rng.choice(nw, a.n_eval, replace=False)
    res["in_store"] = knn_window_eval(model, store, sw[pick], dev=dev)
    wv = load_corpus(os.path.join(RT, "wiki_val.npz"))
    xw, _ = eval_windows(wv, a.n_eval, 0)
    res["wiki_val"] = knn_window_eval(model, store, xw, dev=dev)
    ws = load_corpus(os.path.join(RT, "wiki_store.npz"))
    nww = min(int(a.store_tokens / SEQ), (len(ws.tokens) - 1) // SEQ)
    wsw = np.stack([ws.tokens[i * SEQ:i * SEQ + T] for i in range(nww)]).astype(np.int64)
    store.add(TokenStore(model, wsw, dev=dev))
    res["wiki_val_swapped_store"] = knn_window_eval(model, store, xw, dev=dev)
    json.dump(res, open(os.path.join(ROOT, "runs", a.run, "knn_rt.json"), "w"), indent=1)
    print(json.dumps(res)[:2000])


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "prepare_code":
        prepare_code()
    elif sys.argv[1] == "prepare_scale":
        ap = argparse.ArgumentParser()
        ap.add_argument("--train_tokens", type=float, default=2e9)
        ap.add_argument("--extra_tokens", type=float, default=2e9)
        ap.add_argument("--tag", default="2B")
        pa = ap.parse_args(sys.argv[2:])
        prepare_scale(pa.train_tokens, pa.extra_tokens, pa.tag)
    elif sys.argv[1] == "knn":
        knn_main(sys.argv[2:])
    elif sys.argv[1] == "evaluate":
        evaluate_main(sys.argv[2:])
    elif sys.argv[1] in ("teacher-gate", "gate"):
        teacher_gate_main(sys.argv[2:])
    else:
        train(sys.argv[2:])
    sys.stdout.flush()
    os._exit(0)  # skip interpreter teardown: the datasets/pyarrow threads abort at finalization
