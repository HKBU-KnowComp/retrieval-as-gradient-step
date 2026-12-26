"""Oracle-evidence experiments: can the model infer a grammar from other documents of that grammar?

Every query document comes with E evidence documents of the same grammar (never the query itself), i.e.
retrieval is assumed perfect at the grammar level and the only question is whether the model uses the
evidence. Training grammars come from a large pool (K grammars x M documents) so they cannot all be
stored in the weights; the main evaluation is on grammars never seen in training.

Arms:
    prefix  plain GPT; the evidence documents are concatenated in front of the query (in-context,
            order-sensitive). E = 0 is the parametric baseline.
    setx    evidence documents are encoded independently by the decoder stack itself (shared weights,
            positions restart per document) and every query layer cross-attends to the same layer of the
            whole evidence set (exchangeable, TabPFN-style test-to-train attention). E = 0 is the
            parameter-matched baseline (cross-attention to an empty set).
    pfn2    as setx, but each evidence document is pooled into n_latent summary tokens per layer, the
            summaries of the set attend to each other (cross-document inference), and the query reads
            the mixed summaries. Training is TabPFN-style: a batch is bs/nq grammars, each with E context
            and nq query documents; one encoding of the context serves all nq queries, and --ctx_loss
            adds the context documents' own LM loss (no leakage: queries never feed the context).
Metrics cover the query document only; the loss does too unless --ctx_loss > 0.

    python -m npscale.evidence --name ev_prefix_E4_1.3M --arm prefix --E 4 --size 1.3M
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import random_grammars, MAX_LEN, DATA_DIR
from .datastore import Corpus
from .disk_guard import check_disk
from .evaluate import kl_per_token
from .model import GPT, GPTConfig
from .train import SIZES, default_lr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E_TEST = (0, 1, 2, 4, 8, 16, 32)


# ---------------------------------------------------------------------- data
def sample_corpus(grammars, doc_grammar, rng, tree=False):
    """Documents of the given grammars; strings longer than MAX_LEN are resampled."""
    c = Corpus.build(grammars, doc_grammar, rng, tree=tree)
    c.grammars = grammars
    long = c.lengths() - 2 > MAX_LEN
    if long.any():
        keep = c.subset(np.nonzero(~long)[0])
        extra = sample_corpus(grammars, np.asarray(doc_grammar)[long], rng, tree)
        c = keep.concat(extra)
    return c


def get_pool(K, M, seed):
    path = os.path.join(DATA_DIR, f"pool_K{K}_M{M}_s{seed}.npz")
    if os.path.exists(path):
        return Corpus.load(path)
    os.makedirs(DATA_DIR, exist_ok=True)
    check_disk(K * M * 300 * 2)
    gr = random_grammars(K, seed=seed)
    c = sample_corpus(gr, np.repeat(np.arange(K), M), np.random.default_rng([seed, 11]))
    tmp = path[:-4] + f".tmp{os.getpid()}.npz"
    c.save(tmp)
    os.replace(tmp, path)
    return c


def eval_sets(pool, seed):
    """unseen test grammars, unseen validation grammars (model selection) and seen pool grammars."""
    out = {}
    for name, gseed, G, nq in [("unseen", seed + 1000, 128, 4), ("val", seed + 1001, 64, 2)]:
        gr = random_grammars(G, seed=gseed)
        rng = np.random.default_rng([gseed, 5])
        q = sample_corpus(gr, np.repeat(np.arange(G), nq), rng)
        ev = sample_corpus(gr, np.repeat(np.arange(G), 32), rng)
        out[name] = (q, Evidence(ev), False)
    gs = pool.grammars[:128]
    q = sample_corpus(gs, np.repeat(np.arange(128), 4), np.random.default_rng([seed, 6]))
    out["seen"] = (q, Evidence(pool), False)
    return out


class Evidence:
    """Documents grouped by grammar id."""

    def __init__(self, corpus):
        self.c = corpus
        self.G = len(corpus.grammars)
        self.order = np.argsort(corpus.gid, kind="stable")
        self.start = np.concatenate([[0], np.cumsum(np.bincount(corpus.gid, minlength=self.G))])

    def pick(self, g, E, rng, exclude=-1):
        docs = self.order[self.start[g]:self.start[g + 1]]
        if exclude >= 0:
            docs = docs[docs != exclude]
        return rng.choice(docs, E, replace=E > len(docs))


def choose_evidence(qc, q_ids, src, E, seed, exclude_self, mode="same"):
    """Per query: E evidence doc ids in src. mode: same | wrong (another grammar) | reversed."""
    out = []
    for i in q_ids:
        r = np.random.default_rng([seed, int(i)])
        g = int(qc.gid[i])
        if mode == "wrong":
            g = (g + 1 + int(r.integers(src.G - 1))) % src.G
        ids = src.pick(g, E, r, exclude=int(i) if exclude_self else -1) if E else np.zeros(0, int)
        out.append(ids[::-1] if mode == "reversed" else ids)
    return out


@torch.no_grad()
def pool_neighbors(pool, P=64, top=32, bs=2048):
    """Document-level n-gram retrieval inside the pool: for every document, the `top` most similar other
    documents (query = its first P tokens, keys = whole documents). Cached under data/."""
    path = os.path.join(DATA_DIR, f"poolnn_{pool.n_docs}_P{P}_top{top}.npy")
    if os.path.exists(path):
        return np.load(path)
    from .datastore import NgramFeaturizer
    from .docretrieval import padded
    ng = NgramFeaturizer(pad_id=pool.sp["pad"])
    ids = np.arange(pool.n_docs)
    keys = torch.cat([ng(padded(pool, ids[s:s + bs])).half() for s in range(0, len(ids), bs)])
    out = np.empty((pool.n_docs, top), np.int32)
    for s in range(0, len(ids), bs):
        q = ng(padded(pool, ids[s:s + bs], P)).half()
        sim = (q @ keys.T).float()
        sim[torch.arange(len(q)), torch.arange(s, s + len(q))] = -2.0
        out[s:s + len(q)] = sim.topk(top, dim=1).indices.cpu().numpy()
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        np.save(f, out)
    os.replace(tmp, path)
    return out


def mixed_evidence(pool, q_ids, src, E, rng, nn):
    """A graded training set: c~U[0,E] correct documents and E-c wrong ones. Half of the wrong
    documents are n-gram look-alikes and half random. The query itself is always excluded."""
    out = []
    all_ids = np.arange(pool.n_docs)
    for i in q_ids:
        i, g = int(i), int(pool.gid[i])
        c = int(rng.integers(E + 1))
        correct = src.pick(g, c, rng, exclude=i) if c else np.zeros(0, np.int64)
        n_wrong = E - c
        hard_n = n_wrong // 2
        hard_pool = nn[i][pool.gid[nn[i]] != g]
        hard = rng.choice(hard_pool, hard_n, replace=hard_n > len(hard_pool)) if hard_n else np.zeros(0, np.int64)
        random_pool = all_ids[(pool.gid != g) & (all_ids != i)]
        random = rng.choice(random_pool, n_wrong - hard_n, replace=False) if n_wrong > hard_n else np.zeros(0, np.int64)
        ids = np.concatenate([correct, hard, random]).astype(np.int64)
        rng.shuffle(ids)
        out.append(ids)
    return out


def build_inputs(arm, qc, q_ids, ev, ec, dev):
    """-> x (B, T) inputs incl. the last target, tmask (B, T-1) query-target positions, neighbors or None."""
    pad = qc.sp["pad"]
    docs = [qc.doc(i).astype(np.int64) for i in q_ids]
    B = len(docs)
    if arm == "prefix":
        seqs, starts = [], []
        for d, e in zip(docs, ev):
            parts = [ec.doc(j).astype(np.int64) for j in e]
            starts.append(sum(len(p) for p in parts))
            seqs.append(np.concatenate(parts + [d]))
        neigh = None
    else:
        seqs, starts = docs, [0] * B
        E = len(ev[0])
        neigh = None
        if E:
            Le = max(len(ec.doc(j)) for e in ev for j in e)
            nb = np.full((B, 1, E, Le), pad, np.int64)
            for b, e in enumerate(ev):
                for k, j in enumerate(e):
                    t = ec.doc(j)
                    nb[b, 0, k, :len(t)] = t
            neigh = torch.as_tensor(nb, device=dev)
    T = max(len(s) for s in seqs)
    x = np.full((B, T), pad, np.int64)
    tm = np.zeros((B, T - 1), bool)
    for b, (s, st) in enumerate(zip(seqs, starts)):
        x[b, :len(s)] = s
        tm[b, st:len(s) - 1] = True
    return torch.as_tensor(x, device=dev), torch.as_tensor(tm, device=dev), neigh


def sample_sets(src, S, E, nq, rng):
    """S grammars, each with E context and nq query documents (distinct documents of that grammar)."""
    ctx, qry = [], []
    for g in rng.integers(0, src.G, S):
        docs = src.order[src.start[g]:src.start[g + 1]]
        assert E + nq <= len(docs), (E, nq, len(docs))
        pick = rng.choice(docs, E + nq, replace=False)
        ctx.append(pick[:E])
        qry.append(pick[E:])
    return ctx, qry


def set_parts(pool, ctx, qry, E, nq, tok_budget, dev):
    ms = max(1, min(len(ctx), tok_budget // ((E + nq) * 300)))
    parts = []
    for s in range(0, len(ctx), ms):
        c, q = ctx[s:s + ms], qry[s:s + ms]
        qi = np.concatenate(q)
        x, tm, _ = build_inputs("pfn2", pool, qi, [np.zeros(0, int)] * len(qi), pool, dev)
        _, _, neigh = build_inputs("pfn2", pool, [d[0] for d in q], c, pool, dev)
        parts.append((x, tm, neigh))
    return parts


def set_loss(model, x, tm, neigh, nq, want_ctx):
    """pfn2 training: query log-probs (S*nq, T-1) and, if want_ctx, context-document NLL (S*E, Le-1)."""
    with torch.autocast("cuda", dtype=torch.float16):
        mem, lg = model.encode_set(neigh, ctx_logits=want_ctx)
        idx = torch.arange(neigh.shape[0], device=x.device).repeat_interleave(nq)
        mem = {i: (k[idx], v[idx], m[idx], nb) for i, (k, v, m, nb) in mem.items()}
        logits = model(x[:, :-1], mem=mem)
    lp = -F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none") * tm
    if not want_ctx:
        return lp, None
    tgt = neigh.reshape(-1, neigh.shape[-1])[:, 1:]
    nll = F.cross_entropy(lg[:, :-1].float().transpose(1, 2), tgt, reduction="none")
    return lp, nll * (tgt != model.cfg.pad_id)


def micro_batches(n, E, tok_budget):
    mb = max(1, min(n, tok_budget // ((E + 1) * 300)))
    return [(s, min(s + mb, n)) for s in range(0, n, mb)]


# ---------------------------------------------------------------------- model
def build_model(arm, size, vocab_size, pad_id, n_latent=8):
    L, H, Dh = SIZES[size]
    cfg = GPTConfig(vocab_size=vocab_size, n_layer=L, n_head=H, d_head=Dh, pos="rope",
                    cca_layers=list(range(L)) if arm in ("setx", "pfn2") else [],
                    set_mode="pfn2" if arm == "pfn2" else "deep", pad_id=pad_id, n_latent=n_latent)
    return GPT(cfg)


def default_tok_budget(d_model):
    return 60000 if d_model <= 128 else (30000 if d_model <= 256 else 12000)


def forward_lp(model, x, tm, neigh):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x[:, :-1], neighbors=neigh)
    lp = -F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
    return lp * tm


def forward_lp_ctx(model, x, tm, neigh, want_ctx=False):
    """Query log-probabilities plus optional evidence-document LM loss for deep setx."""
    if not want_ctx or neigh is None:
        return forward_lp(model, x, tm, neigh), None
    with torch.autocast("cuda", dtype=torch.float16):
        mem, lg = model.encode_deep(neigh, ctx_logits=True)
        logits = model(x[:, :-1], mem=mem)
    lp = -F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none") * tm
    tgt = neigh.reshape(-1, neigh.shape[-1])[:, 1:]
    nll = F.cross_entropy(lg[:, :-1].float().transpose(1, 2), tgt, reduction="none")
    return lp, nll * (tgt != model.cfg.pad_id)


@torch.no_grad()
def score(model, arm, qc, src, E, seed, dev, tok_budget, exclude_self=False, mode="same", ids=None):
    """Per-query log q(query) and token NLL with E evidence documents."""
    model.eval()
    ids = np.arange(qc.n_docs) if ids is None else ids
    logq = np.zeros(len(ids))
    tot, n = 0.0, 0
    for s, e in micro_batches(len(ids), E, tok_budget * 2):
        q = ids[s:e]
        ev = choose_evidence(qc, q, src, E, seed, exclude_self, mode)
        x, tm, neigh = build_inputs(arm, qc, q, ev, src.c, dev)
        lp = forward_lp(model, x, tm, neigh)
        logq[s:e] = lp.sum(1).cpu().numpy()
        tot -= lp.sum().item()
        n += int(tm.sum())
    return logq, tot / n


@torch.no_grad()
def completion_acc(model, arm, qc, ids, src, E, seed, dev, prefix_len=64, max_q=480, bs=64):
    """Sample a completion of the first prefix_len query tokens given E evidence docs; CYK-check it."""
    model.eval()
    sp = qc.sp
    gen = torch.Generator(device=dev).manual_seed(seed)
    ok = np.zeros(len(ids), bool)
    outs = []
    for s in range(0, len(ids), bs):
        q = ids[s:s + bs]
        ev = choose_evidence(qc, q, src, E, seed, False)
        pres = [qc.doc(i)[:prefix_len].astype(np.int64) for i in q]
        mem = None
        if arm == "prefix":
            pres = [np.concatenate([src.c.doc(j).astype(np.int64) for j in e] + [p]) for e, p in zip(ev, pres)]
        elif E:
            _, _, neigh = build_inputs(arm, qc, q, ev, src.c, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                mem = model.encode_neighbors(neigh)
        B, L = len(q), max(len(p) for p in pres)
        x = torch.full((B, L), sp["pad"], dtype=torch.long, device=dev)
        valid = torch.zeros(B, L, dtype=torch.bool, device=dev)
        for b, p in enumerate(pres):
            x[b, L - len(p):] = torch.as_tensor(p, device=dev)
            valid[b, L - len(p):] = True
        cache = [dict() for _ in range(model.cfg.n_layer)]
        new = torch.full((B, max_q - prefix_len), sp["pad"], dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model.step(x, 0, cache, mem, key_valid=valid)
            for t in range(max_q - prefix_len):
                tok = torch.multinomial(F.softmax(logits[:, -1].float(), -1), 1, generator=gen).squeeze(1)
                tok = torch.where(done, torch.full_like(tok, sp["pad"]), tok)
                new[:, t] = tok
                done |= tok == sp["eos"]
                if bool(done.all()):
                    break
                valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
                logits, _ = model.step(tok[:, None], L + t, cache, mem, key_valid=valid)
        for b, i in enumerate(q):
            row = new[b].tolist()
            if sp["eos"] not in row:
                outs.append(None)
                continue
            outs.append(np.concatenate([qc.doc(i)[1:prefix_len].astype(np.int64), np.array(row[:row.index(sp["eos"])], np.int64)]))
    by_g = {}
    for j, (i, o) in enumerate(zip(ids, outs)):
        if o is not None and len(o) and ((o >= 1) & (o <= qc.vocab)).all():
            by_g.setdefault(int(qc.gid[i]), []).append((j, o))
    for g, items in by_g.items():
        for (j, _), r in zip(items, qc.grammars[g].contains([o for _, o in items], device=dev, batch_size=16)):
            ok[j] = r
    return float(ok.mean())


# ---------------------------------------------------------------------- train
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--arm", default="prefix", choices=["prefix", "setx", "pfn2"])
    p.add_argument("--nq", type=int, default=4, help="pfn2: query documents per evidence set")
    p.add_argument("--ctx_loss", type=float, default=0.0,
                   help="pfn2/setx: weight of the evidence documents' own LM loss")
    p.add_argument("--n_latent", type=int, default=8, help="pfn2: summary tokens per evidence document")
    p.add_argument("--E", type=int, default=4, help="evidence documents per query (max when --emin < E)")
    p.add_argument("--emin", type=int, default=None, help="train with E ~ U[emin, E]")
    p.add_argument("--retrieved", action="store_true",
                   help="train on n-gram document-retrieved evidence (E drawn from the top 2E) instead of oracle")
    p.add_argument("--retrieval_prefix", type=int, default=64,
                   help="prefix length used to precompute pool n-gram neighbors for retrieved training")
    p.add_argument("--evidence_mix", action="store_true",
                   help="train on c correct + E-c wrong documents, c~U[0,E]; wrong = random/look-alike")
    p.add_argument("--size", default="1.3M", choices=list(SIZES))
    p.add_argument("--K", type=int, default=16384)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--pool_seed", type=int, default=2000)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=96)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--tok_budget", type=int, default=None)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--n_gen", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(ROOT, "runs"))
    a = p.parse_args(argv)
    if a.retrieved and a.evidence_mix:
        p.error("--retrieved and --evidence_mix are mutually exclusive")
    emin = a.E if a.emin is None else a.emin
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "results.json")):
        print("already done", out)
        return
    check_disk(200 * 1024 ** 2)
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    pool = get_pool(a.K, a.M, a.pool_seed)
    src = Evidence(pool)
    sets = eval_sets(pool, a.pool_seed)
    sp = pool.sp
    model = build_model(a.arm, a.size, sp["n_tokens"], sp["pad"], a.n_latent).to(dev)
    lr = a.lr or default_lr(model.cfg.d_model)
    tb = a.tok_budget or default_tok_budget(model.cfg.d_model)
    cfg_dump = dict(vars(a), emin=emin, lr=lr, tok_budget=tb, n_params=model.n_params(), model=model.cfg.to_dict(),
                    pool_docs=int(pool.n_docs), pool_tokens=int(len(pool.tokens)))
    json.dump(cfg_dump, open(os.path.join(out, "config.json"), "w"), indent=1)
    print(json.dumps({k: cfg_dump[k] for k in ["name", "arm", "E", "emin", "size", "n_params", "lr", "tok_budget"]}), flush=True)

    decay = [q for n_, q in model.named_parameters() if q.dim() >= 2 and "wte" not in n_]
    no_decay = [q for n_, q in model.named_parameters() if not (q.dim() >= 2 and "wte" not in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.98), eps=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    ck, best_ck = os.path.join(out, "latest.pt"), os.path.join(out, "best_fp16.pt")
    step0, best_val, best_step = 0, float("inf"), 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step0, best_val, best_step = st["step"], st["best_val"], st["best_step"]
        rng = np.random.default_rng([a.seed, step0])
        print("resumed at", step0, flush=True)

    nn = pool_neighbors(pool, P=a.retrieval_prefix) if (a.retrieved or a.evidence_mix) else None
    vq, vsrc, _ = sets["val"]
    log = open(os.path.join(out, "metrics.jsonl"), "a")
    t0 = time.time()
    rec = {}
    for step in range(step0, a.steps):
        model.train()
        lr_t = lr * min(1.0, (step + 1) / a.warmup) * max(0.0, 1 - step / a.steps)
        for g in opt.param_groups:
            g["lr"] = lr_t
        E = int(rng.integers(emin, a.E + 1))
        sets_mode = a.arm == "pfn2" and E > 0
        if sets_mode:
            ctx, qry = sample_sets(src, max(1, a.bs // a.nq), E, a.nq, rng)
            parts = set_parts(pool, ctx, qry, E, a.nq, tb, dev)
            n_ctx = sum(int((nb[..., 1:] != sp["pad"]).sum()) for _, _, nb in parts)
        else:
            ids = rng.integers(0, pool.n_docs, a.bs)
            if a.evidence_mix:
                ev = mixed_evidence(pool, ids, src, E, rng, nn)
            elif nn is not None:
                ev = [rng.choice(nn[i, :2 * E], E, replace=False).astype(np.int64) if E else np.zeros(0, np.int64)
                      for i in ids]
            else:
                ev = choose_evidence(pool, ids, src, E, int(rng.integers(1 << 31)), exclude_self=True)
            parts = [build_inputs(a.arm, pool, ids[s:e], ev[s:e], pool, dev) for s, e in micro_batches(a.bs, E, tb)]
        n_tok = sum(int(tm.sum()) for _, tm, _ in parts)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for x, tm, neigh in parts:
            if sets_mode:
                lp, nll = set_loss(model, x, tm, neigh, a.nq, a.ctx_loss > 0)
                loss = -lp.sum() / n_tok
                if nll is not None:
                    loss = loss + a.ctx_loss * nll.sum() / n_ctx
            else:
                lp, nll = forward_lp_ctx(model, x, tm, neigh, a.arm == "setx" and a.ctx_loss > 0)
                loss = -lp.sum() / n_tok
                if nll is not None:
                    n_ctx_part = int((neigh[..., 1:] != sp["pad"]).sum())
                    loss = loss + a.ctx_loss * nll.sum() / max(1, n_ctx_part)
            scaler.scale(loss).backward()
            tot += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "loss": tot, "lr": lr_t, "E": E, "s_per_step": (time.time() - t0) / (step + 1 - step0)}
            if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
                _, rec["val_nll"] = score(model, a.arm, vq, vsrc, a.E, 1, dev, tb)
                if a.E:
                    _, rec["val_nll_E0"] = score(model, a.arm, vq, vsrc, 0, 1, dev, tb)
                if rec["val_nll"] < best_val:
                    best_val, best_step = rec["val_nll"], step + 1
                    torch.save({k: v.half() for k, v in model.state_dict().items()}, best_ck)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "step": step + 1, "best_val": best_val, "best_step": best_step}, ck)
                print(rec, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()

    train_time = time.time() - t0
    best_sd = torch.load(best_ck, map_location=dev)
    model.load_state_dict({k: v.float() for k, v in best_sd.items()})
    torch.save({"model": best_sd, "cfg": model.cfg.to_dict()}, os.path.join(out, "model_fp16.pt"))
    res = {"train_time_s": train_time, "n_params": model.n_params(), "best_step": best_step, "best_val_nll": best_val,
           "ctx_tokens_per_query_token": a.E / a.nq + 1 if a.arm == "pfn2" else a.E + 1}
    res.update(evaluate(model, a.arm, a.E, sets, dev, tb, a.n_gen))
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    os.remove(best_ck)
    if os.path.exists(ck):
        os.remove(ck)
    print(json.dumps(res), flush=True)


def evaluate(model, arm, E, sets, dev, tb, n_gen):
    res = {}
    uq, usrc, _ = sets["unseen"]
    res["unseen_kl"], res["unseen_nll"] = {}, {}
    for e in E_TEST:
        lq, nll = score(model, arm, uq, usrc, e, 7, dev, tb)
        res["unseen_kl"][e], res["true_entropy_unseen"] = kl_per_token(uq, lq)
        res["unseen_nll"][e] = nll
    if E:
        lq, _ = score(model, arm, uq, usrc, E, 7, dev, tb, mode="wrong")
        res["unseen_kl_wrong_grammar"] = kl_per_token(uq, lq)[0]
        if arm == "prefix":
            lq, _ = score(model, arm, uq, usrc, E, 7, dev, tb, mode="reversed")
            res["unseen_kl_reversed"] = kl_per_token(uq, lq)[0]
    sq, ssrc, _ = sets["seen"]
    for e in sorted({0, E}):
        lq, _ = score(model, arm, sq, ssrc, e, 7, dev, tb)
        res[f"seen_kl_E{e}"] = kl_per_token(sq, lq)[0]
    gid = np.arange(min(n_gen, uq.n_docs))
    for e in sorted({0, E}):
        res[f"unseen_acc_E{e}"] = completion_acc(model, arm, uq, gid, usrc, e, 7, dev)
    return res


if __name__ == "__main__":
    main()
