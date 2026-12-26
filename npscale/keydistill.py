"""Distill reader-likelihood document rankings into cheap asymmetric keys.

The frozen teacher ranks an n-gram candidate set by log p(query[:P] | document).
The student sees only hashed n-gram features and maps query prefixes and complete
documents to separate 128-dimensional unit vectors.  Teacher queries are
physically truncated before reader inputs are built; masking a full query is not
used as a substitute.

The command is resumable at both teacher-label and student-training boundaries.
Use ``--smoke`` to reduce dataset, candidate, and optimization sizes.
"""
import argparse
import contextlib
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .datastore import Corpus, NgramFeaturizer
from .diagnose import load_run
from .docretrieval import KeyNet
from .evidence import build_inputs, eval_sets, get_pool, micro_batches
from .rerank import atomic_dump_partial, score_segment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def listwise_kl_loss(student_scores, teacher_scores, temperature=1.0):
    """KL(teacher || student), with standard T^2 gradient rescaling."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_scores.shape != teacher_scores.shape or student_scores.ndim != 2:
        raise ValueError("student and teacher scores must be same-shaped matrices")
    t = float(temperature)
    target = F.softmax(teacher_scores.float() / t, dim=1)
    return F.kl_div(F.log_softmax(student_scores.float() / t, dim=1),
                    target, reduction="batchmean") * t * t


def top_pairwise_loss(student_scores, teacher_scores, top=4, temperature=1.0):
    """Logistic ranking loss over every teacher-ordered pair in its top-k."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    k = min(int(top), teacher_scores.shape[1])
    if k < 2:
        return student_scores.sum() * 0.0
    order = teacher_scores.float().argsort(dim=1, descending=True, stable=True)[:, :k]
    ranked = student_scores.float().gather(1, order)
    teacher_ranked = teacher_scores.float().gather(1, order)
    i, j = torch.triu_indices(k, k, offset=1, device=ranked.device)
    strict = teacher_ranked[:, i] > teacher_ranked[:, j]
    losses = F.softplus(-(ranked[:, i] - ranked[:, j]) / float(temperature))
    return losses[strict].mean() if bool(strict.any()) else student_scores.sum() * 0.0


def distillation_loss(student_scores, teacher_scores, temperature=1.0, top=4,
                      pairwise_weight=1.0, return_parts=False):
    """Listwise KL plus a top-k pairwise ordering term."""
    lw = listwise_kl_loss(student_scores, teacher_scores, temperature)
    pw = top_pairwise_loss(student_scores, teacher_scores, top, temperature)
    total = lw + float(pairwise_weight) * pw
    return (total, {"listwise": lw, "pairwise": pw}) if return_parts else total


def topk_overlap(student_scores, teacher_scores, k=4):
    """Mean set overlap fraction between two same-candidate rankings."""
    if student_scores.shape != teacher_scores.shape:
        raise ValueError("score matrices must have equal shape")
    k = min(int(k), student_scores.shape[1])
    if k < 1:
        return float("nan")
    s = student_scores.topk(k, dim=1).indices
    t = teacher_scores.topk(k, dim=1).indices
    return float((s[:, :, None] == t[:, None, :]).any(2).float().mean().item())


def truncate_query_corpus(corpus, ids, P):
    """Copy selected documents with at most P tokens; no later token is retained."""
    if P < 2:
        raise ValueError("P must be at least 2")
    ids = np.asarray(ids, dtype=np.int64)
    docs = [np.asarray(corpus.doc(int(i))[:P]).copy() for i in ids]
    lengths = np.asarray([len(d) for d in docs], dtype=np.int64)
    tokens = np.concatenate(docs) if docs else np.zeros(0, dtype=corpus.tokens.dtype)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return Corpus(tokens, offsets, corpus.gid[ids].copy(), corpus.vocab,
                  grammars=corpus.grammars)


def build_candidate_sets(top_candidates, n_docs, source_ids=None, n_top=None,
                         n_random=0, inbatch_ids=None, n_inbatch=0, seed=0):
    """Deduplicate candidates and exclude each query's source document.

    In-batch negatives are drawn from other rows' ``inbatch_ids``. Random
    negatives fill any shortfall, so the returned matrix always has fixed width.
    """
    top_candidates = np.asarray(top_candidates, dtype=np.int64)
    if top_candidates.ndim != 2 or n_docs < 1:
        raise ValueError("top_candidates must be 2-D and n_docs positive")
    n, width = top_candidates.shape
    n_top = width if n_top is None else int(n_top)
    if min(n_top, n_random, n_inbatch) < 0:
        raise ValueError("candidate counts must be non-negative")
    source = np.full(n, -1, np.int64) if source_ids is None else np.asarray(source_ids, dtype=np.int64)
    inbatch = source if inbatch_ids is None else np.asarray(inbatch_ids, dtype=np.int64)
    if len(source) != n or len(inbatch) != n:
        raise ValueError("source_ids/inbatch_ids must have one id per row")
    want = n_top + int(n_random) + int(n_inbatch)
    if want > n_docs - int(np.any((source >= 0) & (source < n_docs))):
        raise ValueError("not enough documents after source exclusion")
    rng = np.random.default_rng(seed)
    out = np.empty((n, want), np.int64)
    for r in range(n):
        used = {int(source[r])}
        row = []
        for x in top_candidates[r]:
            x = int(x)
            if 0 <= x < n_docs and x not in used:
                row.append(x)
                used.add(x)
                if len(row) == n_top:
                    break
        other = [int(x) for j, x in enumerate(inbatch) if j != r and 0 <= x < n_docs and int(x) not in used]
        rng.shuffle(other)
        for x in other[:n_inbatch]:
            row.append(x)
            used.add(x)
        target_before_random = n_top + n_inbatch
        while len(row) < target_before_random:
            x = int(rng.integers(n_docs))
            if x in used:
                continue
            row.append(x)
            used.add(x)
        for _ in range(n_random):
            x = int(rng.integers(n_docs))
            while x in used:
                x = int(rng.integers(n_docs))
            row.append(x)
            used.add(x)
        out[r] = row
    return out


@torch.no_grad()
def direct_search(query_keys, document_keys, k=4, exclude=None, query_bs=256,
                  document_bs=65536):
    """Exact inner-product search without materializing the full score matrix."""
    if query_keys.ndim != 2 or document_keys.ndim != 2 or query_keys.shape[1] != document_keys.shape[1]:
        raise ValueError("query/document keys must be compatible matrices")
    nq, nd = len(query_keys), len(document_keys)
    ex = None if exclude is None else torch.as_tensor(exclude, device=query_keys.device).long()
    if ex is not None and len(ex) != nq:
        raise ValueError("exclude must have one document id per query")
    has_valid_exclusion = ex is not None and bool(((ex >= 0) & (ex < nd)).any())
    available = nd - int(has_valid_exclusion)
    if not 0 < k <= available:
        raise ValueError("k exceeds searchable document count")
    if nq == 0:
        return torch.empty((0, k), dtype=torch.long, device=query_keys.device)
    rows = []
    for qs in range(0, nq, query_bs):
        q = query_keys[qs:qs + query_bs].float()
        best_score = torch.full((len(q), k), -torch.inf, device=q.device)
        best_id = torch.full((len(q), k), -1, dtype=torch.long, device=q.device)
        for ds in range(0, nd, document_bs):
            de = min(ds + document_bs, nd)
            score = q @ document_keys[ds:de].float().T
            if ex is not None:
                local = ex[qs:qs + len(q)] - ds
                valid = (local >= 0) & (local < de - ds)
                score[torch.arange(len(q), device=q.device)[valid], local[valid]] = -torch.inf
            ids = torch.arange(ds, de, device=q.device).expand(len(q), -1)
            score = torch.cat([best_score, score], dim=1)
            ids = torch.cat([best_id, ids], dim=1)
            best_score, order = score.topk(k, dim=1)
            best_id = ids.gather(1, order)
        rows.append(best_id)
    return torch.cat(rows)


def search_flops(n_documents, dim=128):
    """Multiply-add FLOPs for one exact query against the full store."""
    return int(2 * int(n_documents) * int(dim))


def index_bytes(n_documents, dim=128, element_bytes=2):
    return int(n_documents) * int(dim) * int(element_bytes)


def _autocast(device):
    return (torch.autocast("cuda", dtype=torch.float16)
            if torch.device(device).type == "cuda" else contextlib.nullcontext())


def _padded(corpus, ids, P, device):
    docs = [corpus.doc(int(i))[:P] if P is not None else corpus.doc(int(i)) for i in ids]
    if not docs:
        return torch.empty((0, 0), dtype=torch.long, device=device)
    T = max(map(len, docs))
    x = np.full((len(docs), T), corpus.sp["pad"], np.int64)
    for b, doc in enumerate(docs):
        x[b, :len(doc)] = doc
    return torch.as_tensor(x, device=device)


@torch.no_grad()
def ngram_features(corpus, ids, featurizer, P=None, bs=4096, device="cuda"):
    out = []
    ids = np.asarray(ids, dtype=np.int64)
    for s in range(0, len(ids), bs):
        out.append(featurizer(_padded(corpus, ids[s:s + bs], P, device)).half())
    return torch.cat(out) if out else torch.empty((0, featurizer.dim), dtype=torch.float16, device=device)


@torch.no_grad()
def teacher_prefix_scores(model, arm, queries, query_ids, candidates, store, P,
                          tok_budget, device="cuda"):
    """Reader scores after physically replacing each query by query[:P]."""
    query_ids = np.asarray(query_ids, dtype=np.int64)
    candidates = np.asarray(candidates, dtype=np.int64)
    if candidates.shape[0] != len(query_ids):
        raise ValueError("candidate rows must match query ids")
    truncated = truncate_query_corpus(queries, query_ids, P)
    local_ids = np.arange(len(query_ids))
    n, R = candidates.shape
    qflat = np.repeat(local_ids, R)
    cflat = candidates.reshape(-1)
    score = np.empty(len(qflat), np.float64)
    model.eval()
    for s, e in micro_batches(len(qflat), 1, tok_budget * 2):
        ev = [np.asarray([j], dtype=np.int64) for j in cflat[s:e]]
        x, tm, neigh = build_inputs(arm, truncated, qflat[s:e], ev, store, device)
        with _autocast(device):
            logits = model(x[:, :-1], neighbors=neigh)
        lp = -F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        score[s:e] = (lp * tm).sum(1).cpu().numpy()
    return score.reshape(n, R)


def _atomic_save_npz(path, **arrays):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _run_identity(name):
    """Content identity used to reject labels from a replaced teacher run."""
    digest = hashlib.sha256()
    for filename in ("config.json", "model_fp16.pt"):
        path = os.path.join(ROOT, "runs", name, filename)
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def save_label_cache(path, metadata, query_ids, prefixes, candidates, scores):
    _atomic_save_npz(path, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                     query_ids=np.asarray(query_ids), prefixes=np.asarray(prefixes),
                     candidates=np.asarray(candidates), scores=np.asarray(scores))


def load_label_cache(path, metadata):
    """Load only an exactly matching, structurally complete teacher cache."""
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as z:
        got = json.loads(str(z["metadata"].item()))
        if got != metadata:
            raise ValueError(f"{path} has incompatible teacher-label metadata")
        out = {name: z[name].copy() for name in ("query_ids", "prefixes", "candidates", "scores")}
    if out["candidates"].shape != out["scores"].shape:
        raise ValueError(f"{path} has inconsistent candidate/score shapes")
    if out["candidates"].shape[:2] != (len(out["prefixes"]), len(out["query_ids"])):
        raise ValueError(f"{path} has inconsistent prefix/query axes")
    return out


class StudentKeys(torch.nn.Module):
    """Asymmetric keys whose inner product is an unbounded ranking score.

    Teacher scores span tens of nats, so a bare cosine cannot express them; the
    learnable scale removes that ceiling. With ``residual`` the raw n-gram
    features are appended to the index so the student starts from n-gram cosine.
    """

    def __init__(self, d_in, dim=128, residual=False, init_scale=20.0, init_ngram=10.0):
        super().__init__()
        self.net = KeyNet(d_in, dim)
        self.residual = bool(residual)
        self.log_scale = torch.nn.Parameter(torch.tensor(float(np.log(init_scale))))
        self.ngram_weight = torch.nn.Parameter(torch.tensor(float(init_ngram)))
        self.index_dim = dim + (d_in if self.residual else 0)

    def keys(self, features, side):
        e = self.net.enc(features, side)
        if side == "q":
            e = e * self.log_scale.exp()
        if self.residual:
            raw = features.float()
            e = torch.cat([e, raw * self.ngram_weight if side == "q" else raw], 1)
        return e

    def score(self, query_features, document_features):
        """Scores for ``[B, D]`` queries against ``[B, C, D]`` candidate features."""
        b, c, d = document_features.shape
        k = self.keys(document_features.reshape(b * c, d), "k").view(b, c, -1)
        return torch.einsum("bd,bcd->bc", self.keys(query_features, "q"), k)


def grammar_infonce_loss(student, query_features, document_features, temperature=1.0):
    """In-batch InfoNCE: row i's query prefix matches row i's same-grammar document."""
    q = student.keys(query_features, "q")
    k = student.keys(document_features, "k")
    return F.cross_entropy(q @ k.T / float(temperature), torch.arange(len(q), device=q.device))


def sample_grammar_pairs(gid, n, prefixes, rng):
    """Pick ``n`` distinct grammars and two distinct documents from each."""
    gid = np.asarray(gid)
    order = np.argsort(gid, kind="stable")
    counts = np.bincount(gid)
    start = np.concatenate([[0], np.cumsum(counts)])
    eligible = np.nonzero(counts >= 2)[0]
    gs = rng.choice(eligible, min(n, len(eligible)), replace=False)
    a = np.empty(len(gs), np.int64)
    b = np.empty(len(gs), np.int64)
    for j, g in enumerate(gs):
        a[j], b[j] = rng.choice(order[start[g]:start[g + 1]], 2, replace=False)
    return a, b, rng.integers(len(prefixes), size=len(gs))


def _encode(net, features, side, bs=65536):
    return torch.cat([net.keys(features[s:s + bs], side)
                      for s in range(0, len(features), bs)])


def train_student(net, query_features, document_features, candidates, teacher_scores,
                  steps, batch_size, lr, temperature, pairwise_weight, seed=0,
                  checkpoint=None, checkpoint_meta=None, infonce=None):
    """Train rows sampled uniformly from all requested prefixes.

    ``infonce`` optionally adds a grammar-contrastive term: a dict with
    ``weight``, ``batch``, ``gid``, ``prefix_features`` (``[n_P, n_docs, D]``
    query features of every pool document) and ``temperature``.
    """
    qf = query_features.reshape(-1, query_features.shape[-1])
    cand = torch.as_tensor(candidates.reshape(-1, candidates.shape[-1]), device=qf.device)
    teach = torch.as_tensor(teacher_scores.reshape(-1, teacher_scores.shape[-1]), device=qf.device)
    valid = torch.isfinite(teach).all(1)
    rows = torch.nonzero(valid, as_tuple=False).flatten()
    if not len(rows):
        raise ValueError("teacher cache has no complete rows")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    step0 = 0
    last = {}
    if checkpoint and os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location=qf.device, weights_only=False)
        if state.get("metadata") != checkpoint_meta:
            raise ValueError(f"{checkpoint} has incompatible training metadata")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step0 = int(state["step"])
        last = state.get("last", {})
    g = torch.Generator(device=qf.device).manual_seed(seed + step0)
    pair_rng = np.random.default_rng(seed + 7 * step0 + 1)
    net.train()
    for step in range(step0, steps):
        take = rows[torch.randint(len(rows), (min(batch_size, len(rows)),), generator=g, device=qf.device)]
        flat = cand[take].reshape(-1)
        student = net.score(qf[take], document_features[flat].view(len(take), cand.shape[1], -1))
        loss, parts = distillation_loss(student, teach[take], temperature, 4,
                                        pairwise_weight, return_parts=True)
        if infonce and infonce["weight"] > 0:
            a, b, pi = sample_grammar_pairs(infonce["gid"], infonce["batch"],
                                            range(len(infonce["prefix_features"])), pair_rng)
            pf = infonce["prefix_features"]
            qa = pf[torch.as_tensor(pi, device=qf.device), torch.as_tensor(a, device=qf.device)]
            nce = grammar_infonce_loss(net, qa, document_features[torch.as_tensor(b, device=qf.device)],
                                       infonce["temperature"])
            loss = loss + infonce["weight"] * nce
            parts["infonce"] = nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        last = {"step": step + 1, "loss": float(loss.item()),
                **{name: float(v.item()) for name, v in parts.items()},
                "logit_scale": float(net.log_scale.exp().item())}
        if checkpoint and ((step + 1) % 100 == 0 or step + 1 == steps):
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint)), exist_ok=True)
            tmp = checkpoint + f".tmp{os.getpid()}"
            torch.save({"metadata": checkpoint_meta, "step": step + 1,
                        "model": net.state_dict(), "optimizer": opt.state_dict(),
                        "last": last}, tmp)
            os.replace(tmp, checkpoint)
    return last


def _available_run(name):
    return bool(name) and os.path.exists(os.path.join(ROOT, "runs", name, "model_fp16.pt"))


def _precision(ids, labels, truth):
    return float((labels[np.asarray(ids)] == truth[:, None]).mean())


def _gate(value, threshold, op="ge"):
    if value is None or not np.isfinite(value):
        return {"value": value, "threshold": threshold, "passed": None}
    passed = value >= threshold if op == "ge" else value <= threshold
    return {"value": float(value), "threshold": threshold, "passed": bool(passed)}


def _parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="ev_setx_E1_1.3M")
    p.add_argument("--readers", nargs="*", default=["ev_setx_E4_1.3M", "ev_setx_ret_E4_1.3M"],
                   help="available checkpoints used for refreshed leak-free NLL; empty skips it")
    p.add_argument("--P", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--pairwise_weight", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--residual", action=argparse.BooleanOptionalAction, default=True,
                   help="append raw n-gram features to the learned 128-d keys")
    p.add_argument("--infonce_weight", type=float, default=0.5)
    p.add_argument("--infonce_batch", type=int, default=512)
    p.add_argument("--infonce_temperature", type=float, default=1.0)
    p.add_argument("--n_train_queries", type=int, default=4096)
    p.add_argument("--n_eval_queries", type=int, default=128)
    p.add_argument("--n_candidates", type=int, default=32)
    p.add_argument("--random_negatives", type=int, default=8)
    p.add_argument("--inbatch_negatives", type=int, default=8)
    p.add_argument("--n_distract", type=int, nargs="+", default=[0, 65536, 524288])
    p.add_argument("--K", type=int, default=16384)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--pool_seed", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--feature_bs", type=int, default=4096)
    p.add_argument("--label_query_bs", type=int, default=8)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device")
    p.add_argument("--cache", default=os.path.join(ROOT, "runs", "keydistill_teacher.npz"))
    p.add_argument("--checkpoint", default=os.path.join(ROOT, "runs", "keydistill_latest.pt"))
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "keydistill.json"))
    p.add_argument("--smoke", action="store_true",
                   help="8 train/eval queries, 4+2 candidates, 2 steps, and no distractors/readers")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if a.smoke:
        a.n_train_queries, a.n_eval_queries, a.n_candidates = 8, 8, 4
        a.random_negatives, a.inbatch_negatives, a.steps = 2, 2, 2
        a.n_distract, a.readers, a.label_query_bs = [0], [], 2
        a.infonce_batch = min(a.infonce_batch, 8)
        a.K, a.M = min(a.K, 128), min(a.M, 8)
    if a.P != sorted(set(a.P)) or min(a.P) < 2:
        p.error("P must be unique, increasing, and >= 2")
    if a.dim != 128:
        p.error("the experiment contract requires --dim 128")
    if a.temperature <= 0 or min(a.n_candidates, a.steps, a.batch_size) < 1:
        p.error("temperature and size settings must be positive")
    if max(a.n_distract) > a.K * a.M:
        p.error("n_distract cannot exceed K*M")
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    return a


def main(argv=None):
    a = _parse(argv)
    if os.path.exists(a.out) and not a.overwrite:
        print("already done", a.out)
        return
    if not _available_run(a.teacher):
        raise FileNotFoundError(f"teacher checkpoint not found: runs/{a.teacher}/model_fp16.pt")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device(a.device)
    pool = get_pool(a.K, a.M, a.pool_seed)
    ngram = NgramFeaturizer(pad_id=pool.sp["pad"])
    all_ids = np.arange(pool.n_docs)
    document_features = ngram_features(pool, all_ids, ngram, bs=a.feature_bs, device=device)

    eligible = all_ids[pool.lengths() > max(a.P)]
    nq = min(a.n_train_queries, len(eligible))
    if nq < 1:
        raise ValueError("no training document is longer than the largest prefix")
    query_ids = np.sort(rng.choice(eligible, nq, replace=False))
    query_features, candidates = [], []
    for pi, P in enumerate(a.P):
        qf = ngram_features(pool, query_ids, ngram, P=P, bs=a.feature_bs, device=device)
        first = direct_search(qf, document_features, a.n_candidates + 1,
                              exclude=query_ids).cpu().numpy()
        cand = build_candidate_sets(first, pool.n_docs, query_ids, a.n_candidates,
                                    a.random_negatives, query_ids, a.inbatch_negatives,
                                    seed=a.seed + 1009 * P)
        query_features.append(qf)
        candidates.append(cand)
    query_features = torch.stack(query_features)
    candidates = np.stack(candidates)

    cache_meta = {
        "version": 1, "teacher": a.teacher, "teacher_identity": _run_identity(a.teacher),
        "P": a.P, "K": a.K, "M": a.M,
        "pool_seed": a.pool_seed, "seed": a.seed, "n_train_queries": nq,
        "n_candidates": a.n_candidates, "random_negatives": a.random_negatives,
        "inbatch_negatives": a.inbatch_negatives,
    }
    cached = None if a.overwrite else load_label_cache(a.cache, cache_meta)
    if cached is not None:
        if not np.array_equal(cached["query_ids"], query_ids) or not np.array_equal(cached["candidates"], candidates):
            raise ValueError("teacher cache ids do not match deterministic candidate construction")
        teacher_scores = cached["scores"]
    else:
        teacher_scores = np.full(candidates.shape, np.nan, np.float32)
    teacher, teacher_cfg = load_run(a.teacher, str(device))
    for pi, P in enumerate(a.P):
        missing = np.nonzero(~np.isfinite(teacher_scores[pi]).all(1))[0]
        for s in range(0, len(missing), a.label_query_bs):
            rows = missing[s:s + a.label_query_bs]
            teacher_scores[pi, rows] = teacher_prefix_scores(
                teacher, teacher_cfg["arm"], pool, query_ids[rows], candidates[pi, rows],
                pool, P, teacher_cfg["tok_budget"], device)
            save_label_cache(a.cache, cache_meta, query_ids, a.P, candidates, teacher_scores)
    del teacher

    net = StudentKeys(ngram.dim, a.dim, residual=a.residual).to(device)
    train_meta = {"version": 2, "cache": _fingerprint(cache_meta), "dim": a.dim,
                  "temperature": a.temperature, "pairwise_weight": a.pairwise_weight,
                  "lr": a.lr, "seed": a.seed, "residual": a.residual,
                  "infonce_weight": a.infonce_weight, "infonce_batch": a.infonce_batch,
                  "infonce_temperature": a.infonce_temperature}
    if a.overwrite and os.path.exists(a.checkpoint):
        os.remove(a.checkpoint)
    infonce = None
    if a.infonce_weight > 0:
        infonce = {
            "weight": a.infonce_weight, "batch": a.infonce_batch, "gid": pool.gid,
            "temperature": a.infonce_temperature,
            "prefix_features": torch.stack([ngram_features(pool, all_ids, ngram, P=P, bs=a.feature_bs,
                                                           device=device) for P in a.P]),
        }
    last = train_student(net, query_features, document_features, candidates, teacher_scores,
                         a.steps, a.batch_size, a.lr, a.temperature, a.pairwise_weight,
                         a.seed, a.checkpoint, train_meta, infonce)
    del infonce
    net.eval()

    uq, usrc, _ = eval_sets(pool, a.pool_seed)["unseen"]
    ev = usrc.c
    eq = np.arange(uq.n_docs)
    eq = eq[uq.lengths()[eq] > max(a.P)]
    eq = np.sort(rng.choice(eq, min(a.n_eval_queries, len(eq)), replace=False))
    if not len(eq):
        raise ValueError("no evaluation document is longer than the largest prefix")
    ev_features = ngram_features(ev, np.arange(ev.n_docs), ngram, bs=a.feature_bs, device=device)

    # Same-candidate teacher/student top-4 overlap uses the evidence-only store.
    teacher, teacher_cfg = load_run(a.teacher, str(device))
    overlaps = {}
    for P in a.P:
        qf = ngram_features(uq, eq, ngram, P=P, bs=a.feature_bs, device=device)
        first = direct_search(qf, ev_features, min(a.n_candidates, ev.n_docs)).cpu().numpy()
        cand = build_candidate_sets(first, ev.n_docs, n_top=first.shape[1],
                                    n_random=min(a.random_negatives, ev.n_docs - first.shape[1]),
                                    seed=a.seed + 7919 * P)
        ts = teacher_prefix_scores(teacher, teacher_cfg["arm"], uq, eq, cand, ev, P,
                                   teacher_cfg["tok_budget"], device)
        with torch.no_grad():
            cf = ev_features[torch.as_tensor(cand, device=device).reshape(-1)]
            ss = net.score(qf, cf.view(len(eq), cand.shape[1], -1))
        overlaps[str(P)] = topk_overlap(ss, torch.as_tensor(ts, device=device), 4)
    del teacher

    result = {
        "config": {k: v for k, v in vars(a).items() if k != "overwrite"},
        "training": last, "n_train_queries": int(nq), "n_eval_queries": int(len(eq)),
        "same_candidate_top4_overlap": overlaps, "stores": {},
    }
    readers = {}
    for name in a.readers:
        if _available_run(name):
            readers[name] = load_run(name, str(device))
        else:
            result.setdefault("unavailable_readers", []).append(name)

    precision_for_gate = {}
    refreshed_for_gate = []
    for nd in a.n_distract:
        dist_ids = (np.sort(rng.choice(pool.n_docs, nd, replace=False))
                    if nd else np.zeros(0, np.int64))
        store = ev.concat(pool.subset(dist_ids)) if nd else ev
        sf = torch.cat([ev_features, document_features[torch.as_tensor(dist_ids, device=device)]]) if nd else ev_features
        labels = np.concatenate([ev.gid, -np.ones(nd, np.int64)])
        with torch.no_grad():
            sk = _encode(net, sf, "k").half()
        sres = {
            "n_documents": int(store.n_docs),
            "index_bytes_fp16": index_bytes(store.n_docs, net.index_dim),
            "search_flops_per_query": search_flops(store.n_docs, net.index_dim),
            "prefixes": {},
        }
        reader_rows = {name: [] for name in readers}
        for pi, P in enumerate(a.P):
            active = eq[uq.lengths()[eq] > P]
            qf = ngram_features(uq, active, ngram, P=P, bs=a.feature_bs, device=device)
            with torch.no_grad():
                qk = net.keys(qf, "q").half()
                ids = direct_search(qk, sk, min(4, store.n_docs)).cpu().numpy()
                ngram_ids = direct_search(qf, sf, min(4, store.n_docs)).cpu().numpy()
            prec = _precision(ids, labels, uq.gid[active])
            pres = {"precision_at_4": prec, "n_queries": int(len(active)),
                    "ngram_precision_at_4": _precision(ngram_ids, labels, uq.gid[active])}
            end = a.P[pi + 1] if pi + 1 < len(a.P) else None
            if readers:
                pres["readers"] = {}
                evidence = [row.astype(np.int64) for row in ids]
                for name, (reader, cfg) in readers.items():
                    nll, ntok = score_segment(reader, cfg["arm"], uq, active, evidence,
                                              store, P, end, cfg["tok_budget"], device)
                    row = {"segment_nll": nll, "n_tokens": ntok}
                    pres["readers"][name] = row
                    reader_rows[name].append(row)
            sres["prefixes"][str(P)] = pres
        if readers:
            sres["refreshed_readers"] = {}
            for name, rows in reader_rows.items():
                ntok = sum(r["n_tokens"] for r in rows)
                nll = (sum(r["segment_nll"] * r["n_tokens"] for r in rows) / ntok
                       if ntok else float("nan"))
                sres["refreshed_readers"][name] = {"nll": nll, "n_tokens": ntok}
                if nd == max(a.n_distract):
                    refreshed_for_gate.append(nll)
        result["stores"][str(nd)] = sres
        if nd == max(a.n_distract):
            precision_for_gate = {
                str(P): sres["prefixes"][str(P)]["precision_at_4"] for P in a.P
            }
        atomic_dump_partial(result, a.out)

    precision_thresholds = {"64": 0.40, "128": 0.74, "256": 0.89}
    precision_gates = {
        prefix: _gate(precision_for_gate.get(prefix), threshold)
        for prefix, threshold in precision_thresholds.items()
    }
    max_store = max(row["n_documents"] for row in result["stores"].values())
    nll_value = min(refreshed_for_gate) if refreshed_for_gate else None
    gates = {
        "same_candidate_top4_overlap": _gate(min(overlaps.values()), 0.80),
        "direct_precision_at_4": precision_gates,
        "refreshed_reader_nll": _gate(nll_value, 0.970, "le"),
        "retrieval_flops": _gate(search_flops(max_store, net.index_dim), 1.5e10, "le"),
    }
    available = [g["passed"] for name, g in gates.items() if name != "direct_precision_at_4"]
    available += [g["passed"] for g in precision_gates.values()]
    gates["all_available_passed"] = all(x for x in available if x is not None)
    gates["all_gates_available"] = all(x is not None for x in available)
    result["gates"] = gates
    result["index"] = {"dimension": net.index_dim, "learned_dimension": a.dim,
                       "dtype": "float16", "max_store_bytes": index_bytes(max_store, net.index_dim)}
    atomic_dump_partial(result, a.out)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(gates, indent=1), flush=True)


if __name__ == "__main__":
    main()
