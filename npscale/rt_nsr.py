"""Neighbor-set reader (NSR): a PFN-style learned replacement for the kNN-LM combination rule.

kNN-LM turns the k retrieved (key, next-token) pairs into a distribution with a fixed rule: a softmax
over negative L2 distances, a hard vote for each neighbour's literal next token, and a fixed
interpolation weight. The reader replaces each part with a small network on top of the frozen GPT,
trained across a prior over stores so that it learns when and how to trust them:

    weighting   attention over the neighbour set (exchangeable, no positions) from the query state,
                each neighbour's key offset, its distance, and how many preceding tokens of its
                context match the query's (lexical verification of the hidden-state match)
    copy        a pointer distribution over the neighbours' next tokens (what kNN-LM does)
    generalize  a neighbour-conditioned correction of the GPT logits through the tied output
                embedding, so mass also reaches tokens similar to the neighbours' values
    trust       a per-token softmax gate over {GPT, copy, generalize}
    history     (optional) how often the neighbours held the actual next token at the earlier positions
                of the same text (running and exponentially decayed means): in-context evidence of how
                reliable this store is for this text, which only a prior over stores teaches to read

    p(y) = g_lm p_GPT(y) + g_copy sum_i a_i [v_i = y] + g_gen softmax(z_GPT + E u)(y)

Training prior (PFN): queries from FineWeb text outside a 20M-token training store (held-out text)
or aligned windows of the store itself (memorized text); per batch a random store subsample rate,
emulating smaller stores; per window, with some probability, neighbours replaced by random store
entries (a store that does not match the text). The evaluation stores (the first 20M FineWeb tokens,
Wikipedia, code) are disjoint from the training store.

    python -m npscale.rt_nsr train --name nsr_r20M --run rt2B_r20M_s0
    python -m npscale.rt_nsr eval --name nsr_r20M --lps runs/rt2B_r20M_s0/knn_bma_dense_lps.npz \
        --out runs/nsr_r20M/nsr_lps.npz
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .realtext import ROOT, RT, SEQ, TokenStore, _autocast, load_corpus, load_rt_model

MATCH = 16
N_FEAT = 8
N_HIST = 2
HIST_DECAY = 0.9


class NeighborStore:
    """TokenStore over consecutive 513-token windows, with the windows kept on the GPU for
    neighbour values and context matching."""

    def __init__(self, model, windows, dev="cuda", host=False):
        self.store = TokenStore(model, windows, dev=dev, host=host)
        self.keys = self.store.keys
        self.win = torch.as_tensor(windows, device=dev, dtype=torch.int32)
        self.per = windows.shape[1] - 1
        self.n = len(self.store.vals)

    @torch.no_grad()
    def fast_search(self, q, k, chunk=1 << 19):
        """Top-k by fp16 tensor-core inner products (|k|^2 - 2 q.k); approximate near ties. Per chunk,
        the k best blocks of 128 keys by their minimum hold the k best keys, so top-k runs on k*128
        candidates instead of the whole chunk."""
        if not hasattr(self, "knorm16"):
            self.knorm16 = (self.keys.float() ** 2).sum(1).half()
        B = 128
        best_d = best_i = None
        for s in range(0, self.n, chunk):
            dist = torch.addmm(self.knorm16[s:s + chunk][None], q, self.keys[s:s + chunk].T, alpha=-2)
            n, m = dist.shape
            if m % B or m // B < k:
                v, i = dist.topk(k, dim=1, largest=False)
            else:
                blocks = dist.view(n, m // B, B)
                gi = blocks.amin(-1).topk(k, dim=1, largest=False).indices
                v, j = blocks.gather(1, gi[..., None].expand(-1, -1, B)).reshape(n, -1).topk(k, dim=1, largest=False)
                i = gi.gather(1, j // B) * B + j % B
            i += s
            if best_d is not None:
                v, o = torch.cat([best_d, v], 1).topk(k, dim=1, largest=False)
                i = torch.cat([best_i, i], 1).gather(1, o)
            best_d, best_i = v, i
        return best_d, best_i

    @torch.no_grad()
    def neighbors(self, h, x, k, keep_rate=1.0, k_big=None, corrupt=None, gen=None, fast=False):
        """For final states h (n, T, d) of windows x (n, T+1): neighbour ids (n*T, k) under a random
        subsample of the store, with windows flagged in ``corrupt`` given random entries instead."""
        n, T, _ = h.shape
        q = h.reshape(-1, h.shape[-1]).half() @ self.store.proj
        kb = k if keep_rate >= 1 else (k_big or 4 * k)
        _, idx = (self.fast_search if fast else self.store.search_projected)(q, kb)
        if keep_rate < 1:
            salt = int(torch.randint(1 << 20, (1,), generator=gen))
            keep = ((idx * 2654435761 + salt) % 1000) < int(keep_rate * 1000)
            rank = torch.arange(kb, device=idx.device).expand_as(idx)
            order = torch.where(keep, rank, kb + rank).argsort(1)[:, :k]
            idx = idx.gather(1, order)
        if corrupt is not None and corrupt.any():
            rows = corrupt.repeat_interleave(T)
            rnd = torch.randint(0, self.n, (int(rows.sum()), k), device=idx.device, generator=None)
            idx[rows] = rnd
        return q, idx

    @torch.no_grad()
    def features(self, q, idx, x):
        """Per neighbour: (n*T, k, N_FEAT) scalar features, key offsets (n*T, k, kdim) and values."""
        n, T1 = x.shape
        T = T1 - 1
        keys = (self.keys[idx] if self.keys.device == idx.device else
                self.keys[idx.cpu()].to(idx.device, non_blocking=True)).float()
        d = ((keys - q.float()[:, None]) ** 2).sum(-1).clamp(min=1e-4)
        vals = self.store.vals[idx].long()
        w, pos = idx // self.per, idx % self.per
        t = torch.arange(T, device=x.device).repeat(n)
        b = torch.arange(n, device=x.device).repeat_interleave(T)
        run = torch.ones_like(d, dtype=torch.bool)
        match = torch.zeros_like(d)
        for j in range(MATCH):
            ok = (pos - j >= 0) & ((t - j) >= 0)[:, None]
            nb_tok = self.win[w, (pos - j).clamp(min=0)]
            q_tok = x[b, (t - j).clamp(min=0)][:, None]
            run = run & ok & (nb_tok == q_tok)
            match += run.float()
        logd = torch.log(d)
        dup = (vals[:, :, None] == vals[:, None, :]).float().mean(-1)
        rank = torch.arange(idx.shape[1], device=x.device).float().expand_as(d) / idx.shape[1]
        feat = torch.stack([logd - logd[:, :1].median(), logd - logd[:, :1], match / MATCH,
                            (match >= 1).float(), (match >= 4).float(), (match >= MATCH).float(), dup, rank], -1)
        hist = hit_history(vals, x)[:, None].expand(-1, idx.shape[1], -1)
        return torch.cat([feat, hist], -1), keys - q.float()[:, None], vals


def hit_history(vals, x):
    """(n*T, N_HIST): for each position, the share of earlier positions of its window whose
    neighbours held the actual next token, as a running mean and an exponentially decayed mean
    (0 at the first position). Uses only targets already observed."""
    n, T1 = x.shape
    T = T1 - 1
    hit = (vals == x[:, 1:].reshape(-1)[:, None]).any(1).float().view(n, T)
    s = torch.arange(T, device=x.device)
    lag = s[:, None] - 1 - s[None, :]
    out = []
    for w in ((lag >= 0).float(), torch.where(lag >= 0, HIST_DECAY ** lag.clamp(min=0).float(), 0.0)):
        out.append((hit @ w.T) / w.sum(1).clamp(min=1e-6))
    return torch.stack(out, -1).reshape(n * T, N_HIST)


class NSR(nn.Module):
    """``ablate`` removes components: match (lexical-match features), keyoff (key offsets), gen (the
    logit correction), weights (copy weights fixed to kNN-LM's distance softmax, temperature 0.3), gate
    (the trust gate a learned constant instead of a per-token function of the query and neighbours),
    retrieval (no neighbour information at all and no copy path: a learned calibration of the GPT
    from its own state, the control for how much of the gain needs the store)."""

    def __init__(self, d_lm, kdim=128, d=192, layers=2, heads=4, ablate=(), hist=False):
        super().__init__()
        self.ablate = set(ablate)
        self.hist = hist
        self.q_in = nn.Linear(d_lm + 2 + (N_HIST if hist else 0), d)
        self.f_in = nn.Linear(N_FEAT, d)
        self.k_in = nn.Linear(kdim, d, bias=False)
        self.v_in = nn.Linear(d_lm, d, bias=False)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d)
        self.copy = nn.Linear(d, 1)
        self.gate = nn.Linear(d, 3)
        self.u = nn.Linear(d, d_lm)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([3.0, 0.0, 0.0]))
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def forward(self, h, stats, feat, koff, vemb):
        if self.hist:
            stats = torch.cat([stats, feat[:, 0, N_FEAT:]], -1)
        feat = feat[..., :N_FEAT]
        if "match" in self.ablate:
            feat = torch.cat([feat[..., :2], torch.zeros_like(feat[..., 2:6]), feat[..., 6:]], -1)
        if "keyoff" in self.ablate or "retrieval" in self.ablate:
            koff = torch.zeros_like(koff)
        if "retrieval" in self.ablate:
            feat, vemb = torch.zeros_like(feat), torch.zeros_like(vemb)
        qt = self.q_in(torch.cat([h, stats], -1))[:, None]
        nt = self.f_in(feat) + self.k_in(koff) + self.v_in(vemb)
        out = self.ln(self.enc(torch.cat([qt, nt], 1)))
        if "weights" in self.ablate:
            a = F.log_softmax(-feat[..., 0].exp() / 0.3, -1)
        else:
            a = F.log_softmax(self.copy(out[:, 1:]).squeeze(-1), -1)
        gl = self.gate.bias.expand(len(out), -1) if "gate" in self.ablate else self.gate(out[:, 0])
        if "gen" in self.ablate:
            gl = torch.cat([gl[:, :2], torch.full_like(gl[:, 2:], -1e4)], 1)
        if "retrieval" in self.ablate:
            gl = torch.cat([gl[:, :1], torch.full_like(gl[:, 1:2], -1e4), gl[:, 2:]], 1)
        return a, F.log_softmax(gl, -1), self.u(out[:, 0])


def nsr_logprob(reader, lm, h, logits, y, feat, koff, vals):
    """log p(y) of the reader's mixture, and the mean gates, for flattened positions."""
    ls = F.log_softmax(logits.float(), -1)
    stats = torch.stack([-(ls.exp() * ls).sum(-1), ls.max(-1).values], -1)
    vemb = lm.wte.weight[vals].detach().float()
    a, g, u = reader(h.float(), stats, feat, koff, vemb)
    lp_lm = ls.gather(1, y[:, None]).squeeze(1)
    hit = vals == y[:, None]
    lp_copy = torch.logsumexp(torch.where(hit, a, -1e4), -1)
    gen = logits.float() + u @ lm.wte.weight.detach().float().T
    lp_gen = F.log_softmax(gen, -1).gather(1, y[:, None]).squeeze(1)
    lp = torch.logsumexp(torch.stack([g[:, 0] + lp_lm, g[:, 1] + lp_copy, g[:, 2] + lp_gen], -1), -1)
    return lp, g.exp().mean(0)


def train_windows(corpus, lo, hi):
    nw = int((hi - lo) // SEQ)
    return np.stack([corpus.tokens[lo + i * SEQ:lo + i * SEQ + SEQ + 1] for i in range(nw)]).astype(np.int64)


def topic_stores(corpus, lm, n_topics, n_stores, store_tokens, lo, rng, dev, store_share=0.7):
    """Single-topic stores for the store prior: full DocIndex windows starting at or after ``lo`` are
    clustered by their MiniLM embedding (spherical k-means); for each of ``n_stores`` random topics,
    documents are split into a store side (up to ``store_tokens``) and a held-out query side."""
    from .realtext import DocIndex
    index = DocIndex(corpus, value_len=256, dim=256, device=dev)
    index.release()
    X = F.normalize(torch.as_tensor(np.load(os.path.join(RT, "dense_minilm_fineweb_train.npy")), device=dev).float(), dim=1)
    g = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 30)))
    C = X[torch.randperm(len(X), generator=g)[:n_topics].to(dev)]
    for _ in range(25):
        assign = (X @ C.T).argmax(1)
        C = F.normalize(torch.zeros_like(C).index_add_(0, assign, X), dim=1)
    assign = assign.cpu().numpy()
    del X
    full = (index.doc_end - index.start >= SEQ + 1) & (index.start >= lo)
    out = []
    for t in rng.choice(n_topics, n_stores, replace=False):
        w = np.nonzero(full & (assign == t))[0]
        side = (index.cdoc[w].astype(np.int64) * 2654435761 % 1000) < store_share * 1000
        ws = w[side][rng.permutation(int(side.sum()))][:int(store_tokens // SEQ)]
        st = np.sort(index.start[ws])
        windows = np.stack([corpus.tokens[s:s + SEQ + 1] for s in st]).astype(np.int64)
        out.append({"topic": int(t), "store": NeighborStore(lm, windows, dev), "store_starts": st,
                    "query_starts": index.start[w[~side]]})
        print(f"topic {t}: {len(st)} store windows, {int((~side).sum())} query windows", flush=True)
    torch.cuda.empty_cache()
    return out


def train_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--run", default="rt2B_r20M_s0")
    p.add_argument("--store_lo", type=float, default=1e8, help="training store: FineWeb tokens [lo, lo + size)")
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--query_hi", type=float, default=4e8)
    p.add_argument("--tokens", type=float, default=1.2e7, help="scored query tokens")
    p.add_argument("--bs", type=int, default=8, help="query windows per step")
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--min_pos", type=int, default=32, help="first trained position (scored from 64 at eval)")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--p_in_store", type=float, nargs="+", default=[0.15],
                   help="share of queries taken from the store; several values: one is drawn per step")
    p.add_argument("--p_shift", type=float, default=0.0,
                   help="share of in-store queries started off the store's window boundaries")
    p.add_argument("--mutate_max", type=float, default=0.0,
                   help="in-store queries get a share of tokens, uniform in [0, this], replaced at random")
    p.add_argument("--p_corrupt", type=float, default=0.1)
    p.add_argument("--keep_rates", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--ablate", nargs="*", default=[], choices=["match", "keyoff", "gen", "weights", "gate", "retrieval"])
    p.add_argument("--hist", action="store_true", help="give the reader the text's neighbour hit history")
    p.add_argument("--exact_search", action="store_true", help="exact fp32 search during training")
    p.add_argument("--topic_stores", type=int, default=0,
                   help="store prior over domains: also train with this many single-topic FineWeb stores")
    p.add_argument("--n_topics", type=int, default=16)
    p.add_argument("--topic_store_tokens", type=float, default=5e6)
    p.add_argument("--p_broad", type=float, default=0.5, help="share of steps on the broad store")
    p.add_argument("--p_in_topic", type=float, default=0.5, help="share of topic-store queries from the same topic")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "reader.pt")):
        print("already done", out)
        return
    dev = "cuda"
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    lm = load_rt_model(a.run, dev).half().eval()
    for q_ in lm.parameters():
        q_.requires_grad_(False)
    corpus = load_corpus(os.path.join(RT, "fineweb_train.npz"))
    lo, hi = int(a.store_lo), int(a.store_lo + a.store_tokens)
    q_hi = min(int(a.query_hi), len(corpus.tokens)) - a.Q
    sw = train_windows(corpus, lo, hi)
    ns = NeighborStore(lm, sw, dev)
    topics = (topic_stores(corpus, lm, a.n_topics, a.topic_stores, a.topic_store_tokens, hi, rng, dev)
              if a.topic_stores else [])
    reader = NSR(lm.cfg.d_model, ablate=a.ablate, hist=a.hist).to(dev)
    opt = torch.optim.AdamW(reader.parameters(), lr=a.lr, weight_decay=0.01)
    scored = a.Q - 1 - a.min_pos
    steps = int(a.tokens / (a.bs * scored))
    json.dump(dict(vars(a), steps=steps, n_params=sum(q_.numel() for q_ in reader.parameters()),
                   spec="nsr"), open(os.path.join(out, "config.json"), "w"), indent=1)
    log = open(os.path.join(out, "metrics.jsonl"), "w")
    t0 = time.time()
    acc = {"nsr": 0.0, "lm": 0.0, "n": 0}
    for step in range(steps):
        lr_t = a.lr * min(1.0, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for g_ in opt.param_groups:
            g_["lr"] = lr_t
        ins = rng.random(a.bs) < float(rng.choice(a.p_in_store))
        anywhere = rng.integers(hi, q_hi, a.bs)
        if topics and rng.random() >= a.p_broad:
            tp = topics[rng.integers(len(topics))]
            cur = tp["store"]
            in_topic = tp["query_starts"][rng.integers(0, len(tp["query_starts"]), a.bs)] + \
                rng.integers(0, SEQ + 2 - a.Q, a.bs)
            starts = np.where(ins, tp["store_starts"][rng.integers(0, len(tp["store_starts"]), a.bs)],
                              np.where(rng.random(a.bs) < a.p_in_topic, in_topic, anywhere))
        else:
            cur = ns
            in_store = np.where(rng.random(a.bs) < a.p_shift, lo + rng.integers(0, hi - lo - a.Q, a.bs),
                                lo + rng.integers(0, len(sw), a.bs) * SEQ)
            starts = np.where(ins, in_store, anywhere)
        xs = np.stack([corpus.tokens[s:s + a.Q] for s in starts]).astype(np.int64)
        m = np.zeros(xs.shape, bool)
        if a.mutate_max > 0:
            m = (rng.random(xs.shape) < rng.uniform(0, a.mutate_max, (a.bs, 1))) & ins[:, None]
            xs[m] = corpus.tokens[rng.integers(0, q_hi, int(m.sum()))]
        x = torch.as_tensor(xs, device=dev)
        corrupt = torch.as_tensor(rng.random(a.bs) < a.p_corrupt, device=dev)
        keep = float(rng.choice(a.keep_rates))
        with torch.no_grad(), _autocast(dev):
            logits, h = lm(x[:, :-1], return_hidden=True)
        q, idx = cur.neighbors(h, x, a.k, keep, corrupt=corrupt, gen=gen, fast=not a.exact_search)
        feat, koff, vals = cur.features(q, idx, x)
        # mutated targets are label noise: training on them teaches a uniform floor, not retrieval
        pos = (torch.arange(a.Q - 1, device=dev).repeat(a.bs) >= a.min_pos) & \
            ~torch.as_tensor(m[:, 1:].reshape(-1), device=dev)
        y = x[:, 1:].reshape(-1)[pos]
        lp, gates = nsr_logprob(reader, lm, h.reshape(-1, h.shape[-1])[pos], logits.reshape(-1, logits.shape[-1])[pos],
                                y, feat[pos], koff[pos], vals[pos])
        loss = -lp.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            lp_lm = F.log_softmax(logits.reshape(-1, logits.shape[-1])[pos].float(), -1).gather(1, y[:, None])
        acc["nsr"] += float(loss) * len(y)
        acc["lm"] += float(-lp_lm.mean()) * len(y)
        acc["n"] += len(y)
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "lr": lr_t, "nll_nsr": acc["nsr"] / acc["n"], "nll_lm": acc["lm"] / acc["n"],
                   "gates": [round(float(v), 3) for v in gates], "s": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            acc = {"nsr": 0.0, "lm": 0.0, "n": 0}
            if (step + 1) % 500 == 0:
                print(rec, flush=True)
    torch.save({"reader": reader.state_dict(), "d_lm": lm.cfg.d_model, "run": a.run, "ablate": a.ablate,
                "hist": a.hist}, os.path.join(out, "reader.pt"))
    json.dump({"train_time_s": time.time() - t0, "steps": steps}, open(os.path.join(out, "results.json"), "w"))


@torch.no_grad()
def reader_lps(reader, lm, ns, x, prefix, k, bs=4, dev="cuda"):
    """(n, Q-1) reader log-probs of the targets, NaN before the prefix; and mean gates. Neighbours of
    every window are searched in one call, so a host-memory store is streamed once per slice."""
    hs = []
    for s in range(0, len(x), 16):
        with _autocast(dev):
            hs.append(lm(torch.as_tensor(x[s:s + 16], device=dev)[:, :-1], return_hidden=True)[1].half())
    h_all = torch.cat(hs)
    _, idx_all = ns.store.search_projected(h_all.reshape(-1, h_all.shape[-1]) @ ns.store.proj, k)
    T = h_all.shape[1]
    out, gs = [], []
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s:s + bs], device=dev)
        with _autocast(dev):
            logits, h = lm(xb[:, :-1], return_hidden=True)
        q = h.reshape(-1, h.shape[-1]).half() @ ns.store.proj
        feat, koff, vals = ns.features(q, idx_all[s * T:(s + len(xb)) * T], xb)
        lp, g = nsr_logprob(reader, lm, h.reshape(-1, h.shape[-1]), logits.reshape(-1, logits.shape[-1]),
                            xb[:, 1:].reshape(-1), feat, koff, vals)
        out.append(lp.view(len(xb), -1).cpu().numpy())
        gs.append(g.cpu().numpy())
    lp = np.concatenate(out)
    lp[:, :prefix - 1] = np.nan
    return lp, np.mean(gs, 0)


def eval_main(argv=None):
    from .rt_evidence import store_windows
    from .rt_reader import STORE_PATHS, eval_slices
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--lps", required=True, help="knn_bma --save_lps file: its slices and windows")
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--in_store_tokens", type=float, default=2e7)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--stores", nargs="*", default=None, help="only slices against these stores")
    p.add_argument("--host_store", action="store_true", help="kNN keys in CPU memory (stores beyond GPU memory)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    ck = torch.load(os.path.join(ROOT, "runs", a.name, "reader.pt"), map_location=dev)
    lm = load_rt_model(ck["run"], dev).half().eval()
    reader = NSR(ck["d_lm"], ablate=ck.get("ablate", ()), hist=ck.get("hist", False)).to(dev).eval()
    reader.load_state_dict(ck["reader"])
    z = np.load(a.lps)
    xs = eval_slices(z.files, a.in_store_tokens, a.n, a.Q)
    saved, summary = {}, {}
    for sname in sorted({sl.split("__")[1] for sl in xs} & set(a.stores or STORE_PATHS)):
        ns = NeighborStore(lm, store_windows(load_corpus(os.path.join(RT, STORE_PATHS[sname])), a.knn_store_tokens),
                           dev, host=a.host_store)
        for sl, x in xs.items():
            if sl.split("__")[1] != sname:
                continue
            lp, g = reader_lps(reader, lm, ns, x, a.prefix, a.k, dev=dev)
            base = z[sl + "__base"]
            saved[sl + "__nsr"] = lp.astype(np.float32)
            summary[sl] = {"nsr": float(-np.nanmean(lp)), "base": float(-np.nanmean(base)),
                           "gates_lm_copy_gen": g.tolist()}
            print(sl, json.dumps(summary[sl]), flush=True)
        del ns
        torch.cuda.empty_cache()
    np.savez(a.out, **saved)
    json.dump(summary, open(a.out.replace(".npz", ".json"), "w"), indent=1)


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    {"train": train_main, "eval": eval_main}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
