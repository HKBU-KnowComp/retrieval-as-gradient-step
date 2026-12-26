"""Exact CFG metrics for every arm.

retr (optional dict) describes how a model gets neighbors at evaluation time:
    index   ChunkIndex (the datastore; can differ from training, e.g. after a datastore swap)
    k       neighbors per block
    level   leakage level applied at test time
    mode    "sim" | "oracle" | "random"
    in_index  True if the evaluated documents are themselves in the index (memorization eval),
              offsets of the documents inside the index corpus are then passed for L1/L2 filtering
    doc_ids   document ids of the evaluated documents inside the index corpus (when in_index)
    gid_offset  grammar-id shift of the evaluated corpus inside the index (oracle mode)
"""
import numpy as np
import torch
import torch.nn.functional as F

from .datastore import retrieve_for_batch
from .data import make_batch
from .model import block_memory


def _neighbors(model, retr, x, doc_ids, corpus, rng):
    if retr is None or not model.cfg.cca_layers:
        return None, None
    idx = retr["index"]
    q_doc = q_off = None
    if retr.get("in_index"):
        q_doc = torch.as_tensor(retr["doc_ids"][doc_ids], device=x.device)
        q_off = torch.as_tensor(idx.c.offsets[retr["doc_ids"][doc_ids]], device=x.device)
    q_gid = torch.as_tensor(corpus.gid[doc_ids].astype(np.int64) + retr.get("gid_offset", 0), device=x.device)
    return retrieve_for_batch(idx, x[:, :-1], retr["k"], retr.get("level", "L0"), model.cfg.chunk,
                              q_doc=q_doc, q_off=q_off, q_gid=q_gid, mode=retr.get("mode", "sim"), rng=rng)


@torch.no_grad()
def score_docs(model, corpus, doc_ids=None, retr=None, bs=64, device="cuda", seed=0, return_tok=False):
    """Per-document log q(x) (sum over all predicted tokens incl. EOS) and token NLL summaries."""
    model.eval()
    rng = np.random.default_rng(seed)
    doc_ids = np.arange(corpus.n_docs) if doc_ids is None else np.asarray(doc_ids)
    chunk = model.cfg.chunk
    pad = corpus.sp["pad"]
    logq = np.zeros(len(doc_ids))
    tot = {"nll": 0.0, "n": 0, "nll_b1": 0.0, "n_b1": 0}
    per_tok = []
    for s in range(0, len(doc_ids), bs):
        ids = doc_ids[s:s + bs]
        x, _, _ = make_batch(corpus, ids, device, chunk)
        neigh, _ = _neighbors(model, retr, x, ids, corpus, rng)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x[:, :-1], neighbors=neigh)
        y = x[:, 1:]
        lp = -F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none", ignore_index=pad)
        m = (y != pad)
        b1 = m.clone()
        b1[:, :chunk] = False
        logq[s:s + len(ids)] = (lp * m).sum(1).cpu().numpy()
        tot["nll"] -= (lp * m).sum().item()
        tot["n"] += m.sum().item()
        tot["nll_b1"] -= (lp * b1).sum().item()
        tot["n_b1"] += b1.sum().item()
        if return_tok:
            per_tok += [lp[b][m[b]].cpu().numpy() for b in range(len(ids))]
    out = {"nll": tot["nll"] / tot["n"], "nll_b1": tot["nll_b1"] / max(tot["n_b1"], 1)}
    return (logq, out, per_tok) if return_tok else (logq, out)


def true_logprob(corpus, doc_ids=None, device="cuda"):
    """log p*(x) of every document under its own grammar (cached on the corpus object)."""
    doc_ids = np.arange(corpus.n_docs) if doc_ids is None else np.asarray(doc_ids)
    cache = getattr(corpus, "_logp_cache", {})
    need = [i for i in doc_ids if i not in cache]
    by_g = {}
    for i in need:
        by_g.setdefault(int(corpus.gid[i]), []).append(i)
    for g, ids in by_g.items():
        seqs = [corpus.doc(i)[1:-1].astype(np.int64) for i in ids]
        lp = corpus.grammars[g].inside_logprob(seqs, device=device, batch_size=16)
        for i, v in zip(ids, lp):
            cache[i] = v
    corpus._logp_cache = cache
    return np.array([cache[i] for i in doc_ids])


def kl_per_token(corpus, logq, doc_ids=None, device="cuda"):
    doc_ids = np.arange(corpus.n_docs) if doc_ids is None else np.asarray(doc_ids)
    logp = true_logprob(corpus, doc_ids, device)
    n_pred = corpus.lengths()[doc_ids] - 1
    return float(np.mean((logp - logq) / n_pred)), float(np.mean(-logp / n_pred))


@torch.no_grad()
def complete(model, corpus, doc_ids, prefix_len=64, retr=None, bs=256, device="cuda", seed=0,
             temperature=1.0, knn=None):
    """Complete each document from its first `prefix_len` input tokens (BOS included)."""
    model.eval()
    cfg = model.cfg
    chunk = cfg.chunk
    sp = corpus.sp
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    outs = []
    max_T = 480
    for s in range(0, len(doc_ids), bs):
        ids = np.asarray(doc_ids[s:s + bs])
        B = len(ids)
        x, _, _ = make_batch(corpus, ids, device, chunk)
        seq = torch.full((B, max_T), sp["pad"], dtype=torch.long, device=device)
        seq[:, :prefix_len] = x[:, :prefix_len]
        cache = [dict() for _ in range(cfg.n_layer)]
        use_r = retr is not None and cfg.cca_layers

        def mem_for(b):
            if not use_r:
                return None
            nb_tokens = torch.full((B, 1, retr["k"], retr["index"].value_len), sp["pad"], dtype=torch.long, device=device)
            if b > 0:
                key = seq[:, (b - 1) * chunk:b * chunk]
                q_gid = torch.as_tensor(corpus.gid[ids].astype(np.int64) + retr.get("gid_offset", 0), device=device)
                qvec = None
                if getattr(retr["index"], "ctx_model", None) is not None:
                    pre = seq[:, :b * chunk]
                    qvec = retr["index"].ctx_query(pre, torch.arange(B, device=device) * pre.shape[1] + pre.shape[1] - 1)
                cid = retr["index"].search(key, retr["k"], level="L0", q_gid=q_gid, mode=retr.get("mode", "sim"),
                                           rng=rng, qvec=qvec)
                nb_tokens[:, 0] = retr["index"].values(cid)
            with torch.autocast("cuda", dtype=torch.float16):
                mem = model.encode_neighbors(nb_tokens)
            return block_memory(mem, 0, B)

        with torch.autocast("cuda", dtype=torch.float16):
            logits = None
            for b in range(prefix_len // chunk):
                logits, h = model.step(seq[:, b * chunk:(b + 1) * chunk], b * chunk, cache, mem_for(b))
            mem_b = None
            done = torch.zeros(B, dtype=torch.bool, device=device)
            for pos in range(prefix_len, max_T):
                lg = logits[:, -1].float()
                if knn is not None:
                    probs = knn.mix(lg, h[:, -1])
                else:
                    probs = F.softmax(lg / temperature, dim=-1)
                tok = torch.multinomial(probs, 1, generator=gen).squeeze(1)
                tok = torch.where(done, torch.full_like(tok, sp["pad"]), tok)
                seq[:, pos] = tok
                done |= tok == sp["eos"]
                if bool(done.all()):
                    break
                if pos % chunk == 0 or mem_b is None:
                    mem_b = mem_for(pos // chunk)
                logits, h = model.step(tok[:, None], pos, cache, mem_b)
        for b in range(B):
            row = seq[b, 1:].tolist()
            outs.append(row[:row.index(sp["eos"])] if sp["eos"] in row else None)
    return outs


def completion_accuracy(model, corpus, doc_ids, prefix_len=64, retr=None, device="cuda", seed=0, knn=None):
    outs = complete(model, corpus, doc_ids, prefix_len, retr, device=device, seed=seed, knn=knn)
    ok = np.zeros(len(doc_ids), dtype=bool)
    by_g = {}
    for j, (i, o) in enumerate(zip(doc_ids, outs)):
        if o is not None and len(o) > 0 and all(1 <= t <= corpus.vocab for t in o):
            by_g.setdefault(int(corpus.gid[i]), []).append((j, o))
    for g, items in by_g.items():
        res = corpus.grammars[g].contains([np.array(o) for _, o in items], device=device, batch_size=16)
        for (j, _), r in zip(items, res):
            ok[j] = r
    return float(ok.mean()), ok


def neighbor_state_precision(index, eval_corpus, doc_ids, k, chunk=32, level="L0", in_index=False,
                             index_doc_ids=None, mode="sim", device="cuda", seed=0):
    """D1: fraction of retrieved neighbors whose continuation starts in the same parse state as the
    query block (per level, and full ancestor chain), plus same-grammar precision."""
    rng = np.random.default_rng(seed)
    D = eval_corpus.anc.shape[0]
    hits = np.zeros(D)
    full = 0.0
    same_g = 0.0
    n = 0
    for s in range(0, len(doc_ids), 64):
        ids = np.asarray(doc_ids[s:s + 64])
        x, off, gid = make_batch(eval_corpus, ids, device, chunk)
        q_doc = q_off = None
        if in_index:
            q_doc = torch.as_tensor(index_doc_ids[ids], device=device)
            q_off = torch.as_tensor(index.c.offsets[index_doc_ids[ids]], device=device)
        _, cid = retrieve_for_batch(index, x[:, :-1], k, level, chunk, q_doc=q_doc, q_off=q_off, q_gid=gid, mode=mode, rng=rng)
        bb, blk, kk = (cid >= 0).nonzero(as_tuple=True)
        if len(bb) == 0:
            continue
        q_pos = (off[bb] + blk * chunk).cpu().numpy()
        c = cid[bb, blk, kk]
        n_pos = (index.start[c] + index.key_len).cpu().numpy()
        n_pos = np.minimum(n_pos, len(index.c.tokens) - 1)
        qa = eval_corpus.anc[:, q_pos]
        na = index.c.anc[:, n_pos]
        valid = qa[1] >= 0
        eq = (qa == na)[1:, valid]
        hits[1:] += eq.sum(1)
        full += eq.all(0).sum()
        same_g += (index.cgid[c].cpu().numpy()[valid] == (gid[bb].cpu().numpy()[valid])).sum()
        n += valid.sum()
    return {"level_precision": (hits[1:] / max(n, 1)).tolist(), "full_state_precision": full / max(n, 1),
            "same_grammar_precision": same_g / max(n, 1), "n": int(n)}


def boundary_probe(model, corpus, doc_ids, retr=None, device="cuda", epochs=200, seed=0):
    """Diagonal linear probe (Result 5 of Part 1): at tokens ending a level-l subtree, predict the
    level-l ancestor symbol from the final hidden state. Returns accuracy per level 1..D-1."""
    model.eval()
    rng = np.random.default_rng(seed)
    D = corpus.anc.shape[0]
    feats = {l: [] for l in range(1, D)}
    labels = {l: [] for l in range(1, D)}
    with torch.no_grad():
        for s in range(0, len(doc_ids), 64):
            ids = np.asarray(doc_ids[s:s + 64])
            x, off, _ = make_batch(corpus, ids, device, model.cfg.chunk)
            neigh, _ = _neighbors(model, retr, x, ids, corpus, rng)
            with torch.autocast("cuda", dtype=torch.float16):
                _, h = model(x[:, :-1], neighbors=neigh, return_hidden=True)
            h = h.float()
            for b, i in enumerate(ids):
                o, L = corpus.offsets[i], corpus.offsets[i + 1] - corpus.offsets[i]
                bnd = corpus.bnd[o:o + L - 1]
                anc = corpus.anc[:, o:o + L - 1]
                for l in range(1, D):
                    pos = np.nonzero((bnd >> l) & 1)[0]
                    feats[l].append(h[b, pos])
                    labels[l].append(torch.as_tensor(anc[l, pos].astype(np.int64), device=device))
    acc = []
    for l in range(1, D):
        X, Y = torch.cat(feats[l]), torch.cat(labels[l])
        perm = torch.randperm(len(X), device=device, generator=torch.Generator(device=device).manual_seed(seed))
        X, Y = X[perm], Y[perm]
        ntr = int(0.7 * len(X))
        mu, sd = X[:ntr].mean(0), X[:ntr].std(0) + 1e-5
        X = (X - mu) / sd
        W = torch.nn.Linear(X.shape[1], int(Y.max()) + 1).to(device)
        opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            F.cross_entropy(W(X[:ntr]), Y[:ntr]).backward()
            opt.step()
        with torch.no_grad():
            acc.append(float((W(X[ntr:]).argmax(1) == Y[ntr:]).float().mean()))
    return acc
