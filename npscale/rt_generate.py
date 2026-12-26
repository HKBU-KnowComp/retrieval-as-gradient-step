"""Open-ended generation: does retrieval make sampled continuations better, not only likelier?

kNN-LM lowers perplexity but has been reported not to improve open-ended generation (Wang et al.,
2023). For prompts from FineWeb and Wikipedia validation documents (128 tokens), every method samples
its own 128-token continuation (nucleus sampling, p = 0.9, the same seed for every method) from its
full next-token distribution:

    none            the plain GPT
    knn_fixed       kNN-LM, lambda and temperature frozen from an rt_baselines result (FineWeb-tuned)
    knn_adaptive    the adaptive kNN-LM frozen from the same result
    ralm_top1       the top dense-retrieved document in context
    bma_all         the averaging over {GPT, 16 documents, kNN-LM at 4 lambdas, adaptive kNN-LM}; its
                    weights start from the prior, are updated on the prompt after the 64-token
                    retrieval prefix, then on every generated token
    nsr, bma_all+nsr  the neighbour-set reader alone and as one more hypothesis (--reader)

Documents are retrieved once per prompt from its first 64 tokens, as in the perplexity evaluation.
Continuations are saved as token ids; ``rt_genmetrics`` scores them.

    python -m npscale.rt_generate --run rt2B_r20M_s0 --baselines runs/rt2B_r20M_s0/baselines_s20M.json \
        --reader nsr_r20M --out runs/rt2B_r20M_s0/gen.npz
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .realtext import RT, SP, DocIndex, TokenStore, eval_windows, load_corpus, load_rt_model
from .rt_baselines import all_prior
from .rt_evidence import left_pack, store_windows

STORES = {"fineweb": "fineweb_train.npz", "wikipedia": "wiki_store.npz"}
PROMPTS = {"fineweb": "fineweb_val.npz", "wikipedia": "wiki_val.npz"}
METHODS = ("none", "knn_fixed", "knn_adaptive", "ralm_top1", "bma_all", "nsr", "bma_all+nsr")


def top_p_sample(p, top_p, gen):
    sp, si = p.sort(1, descending=True)
    keep = sp.cumsum(1) - sp < top_p
    sp = torch.where(keep, sp, torch.zeros_like(sp))
    j = torch.multinomial(sp / sp.sum(1, keepdim=True), 1, generator=gen)
    return si.gather(1, j).squeeze(1)


class Decoder:
    """Incremental state of one model over rows of tokens. The prefill runs in row chunks and keeps
    only the log-probs of the rows' own targets from ``score_from`` and the last position's logits and
    state, so that prepended documents do not need full-vocabulary logits at every position."""

    def __init__(self, model, rows, score_from=1, chunk=32):
        self.model = model
        dev = next(model.parameters()).device
        caches, lps, lgs, hs = [], [], [], []
        for s in range(0, len(rows), chunk):
            c = [{} for _ in model.blocks]
            tok = torch.as_tensor(rows[s:s + chunk], device=dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                lg, h = model.step(tok, 0, c)
            ls = F.log_softmax(lg[:, score_from - 1:-1].float(), -1)
            lps.append(ls.gather(2, tok[:, score_from:, None]).squeeze(2))
            lgs.append(lg[:, -1].float())
            hs.append(h[:, -1])
            caches.append(c)
        self.cache = [{k: torch.cat([c[i][k] for c in caches]) for k in ("k", "v")} for i in range(len(model.blocks))]
        self.pos = rows.shape[1]
        self.target_lp, self.logits, self.h = torch.cat(lps), torch.cat(lgs), torch.cat(hs)

    @torch.no_grad()
    def feed(self, tok):
        with torch.autocast("cuda", dtype=torch.float16):
            lg, h = self.model.step(tok, self.pos, self.cache)
        self.pos += tok.shape[1]
        self.logits, self.h = lg[:, -1].float(), h[:, -1]


def knn_dist(store, h, k):
    dist, idx = store.search(h, k)
    return dist.float(), idx


def p_knn(store, dist, idx, temp, scale, V):
    w = F.softmax(-dist / (temp * scale), -1)
    return torch.zeros(len(dist), V, device=dist.device).scatter_add_(1, store.vals[idx].long(), w)


def adaptive_lambda(p_lm, dist, idx, store, scale, ad):
    w, mu, sd = (torch.as_tensor(v, device=dist.device, dtype=torch.float32) for v in ad)
    ls = torch.log(p_lm.clamp(min=1e-30))
    ent = -(p_lm * ls).sum(1)
    nb = store.vals[idx].long()
    distinct = (nb.sort(1).values.diff(1) != 0).sum(1) + 1
    f = torch.stack([ent, ls.max(1).values, torch.log(dist[:, 0].clamp(min=1e-6) / scale),
                     torch.log(dist.mean(1).clamp(min=1e-6) / scale), distinct.float() / idx.shape[1]], 1)
    return torch.sigmoid(((f - mu) / sd) @ w[1:] + w[0])


def nsr_last(reader, lm, ns, q, idx, x, h, logits, med):
    """Full next-token distribution of the reader at the last position of x (B, T)."""
    from .rt_nsr import MATCH
    B, T = x.shape
    t = T - 1
    keys = ns.keys[idx].float()
    d = ((keys - q.float()[:, None]) ** 2).sum(-1).clamp(min=1e-4)
    vals = ns.store.vals[idx].long()
    w, pos = idx // ns.per, idx % ns.per
    run = torch.ones_like(d, dtype=torch.bool)
    match = torch.zeros_like(d)
    for j in range(MATCH):
        ok = (pos - j >= 0) & (t - j >= 0)
        run = run & ok & (ns.win[w, (pos - j).clamp(min=0)] == x[:, max(t - j, 0)][:, None])
        match += run.float()
    logd = torch.log(d)
    dup = (vals[:, :, None] == vals[:, None, :]).float().mean(-1)
    rank = torch.arange(idx.shape[1], device=x.device).float().expand_as(d) / idx.shape[1]
    feat = torch.stack([logd - med, logd - logd[:, :1], match / MATCH, (match >= 1).float(), (match >= 4).float(),
                        (match >= MATCH).float(), dup, rank], -1)
    ls = F.log_softmax(logits, -1)
    stats = torch.stack([-(ls.exp() * ls).sum(-1), ls.max(-1).values], -1)
    vemb = lm.wte.weight[vals].detach().float()
    a, g, u = reader(h.float(), stats, feat, keys - q.float()[:, None], vemb)
    g = g.exp()
    copy = torch.zeros_like(ls).scatter_add_(1, vals, a.exp())
    gen = F.softmax(logits + u @ lm.wte.weight.detach().float().T, -1)
    return g[:, :1] * ls.exp() + g[:, 1:2] * copy + g[:, 2:] * gen


@torch.no_grad()
def generate(method, model, store, ns, reader, prompts, docs, a, tuned, ad, w_ad, seed):
    """(B, G) sampled continuation tokens of one method."""
    dev = "cuda"
    B, P = prompts.shape
    V = model.cfg.vocab_size
    special = torch.tensor([v for v in (SP["bos"], SP["eos"], SP["sep"], SP["pad"]) if v < V], device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.as_tensor(prompts, device=dev)
    n_docs = {"ralm_top1": 1, "bma_all": a.K, "bma_all+nsr": a.K}.get(method, 0)
    use_knn = method not in ("none", "ralm_top1")
    use_nsr = method in ("nsr", "bma_all+nsr")
    averaging = method in ("bma_all", "bma_all+nsr")
    plain_cache = [{} for _ in model.blocks]
    with torch.autocast("cuda", dtype=torch.float16):
        lg_p, h_p = model.step(x, 0, plain_cache)
    lg_p, plain_pos = lg_p.float(), P
    if n_docs:
        drows = np.concatenate([np.concatenate([left_pack(docs[:, k]), prompts], 1) for k in range(n_docs)], 0)
        dec = Decoder(model, drows, score_from=a.L + 1)
    # kNN temperature scale and the reader's distance reference from the prompt's own queries
    dist0, _ = store.search(h_p[:, :-1].reshape(-1, h_p.shape[-1]), a.knn_k)
    dist0 = dist0.float()
    scale = dist0[:, 0].median().clamp(min=1e-3)
    med = torch.log(dist0[:, :1].clamp(min=1e-4)).median()
    if averaging:
        prior = all_prior(a.K, len(a.bma_lams), w_ad)
        if method == "bma_all+nsr":
            prior = np.concatenate([prior + np.log(0.5), [np.log(0.5)]])
        prior = torch.as_tensor(prior - np.logaddexp.reduce(prior), device=dev, dtype=torch.float32)
        logw = prior[None].repeat(B, 1)

    def token_hyps(lg, h, xs):
        """Non-document hypotheses at one position: list of (B, V) distributions, in averaging order
        [GPT] + kNN lambdas + [adaptive] (+ [reader]), or the single arm's distribution."""
        p_lm = F.softmax(lg, -1)
        if not use_knn:
            return [p_lm]
        dist, idx = store.search(h, a.knn_k)
        dist = dist.float()
        pk_t = p_knn(store, dist, idx, tuned["temp"], scale, V)
        if method == "knn_fixed":
            return [(1 - tuned["lambda"]) * p_lm + tuned["lambda"] * pk_t]
        lam = adaptive_lambda(p_lm, dist, idx, store, scale, ad)[:, None]
        p_ad = (1 - lam) * p_lm + lam * pk_t
        if method == "knn_adaptive":
            return [p_ad]
        p_nsr = nsr_last(reader, model, ns, h.half() @ ns.store.proj, idx, xs, h, lg, med) if use_nsr else None
        if method == "nsr":
            return [p_nsr]
        pk = p_knn(store, dist, idx, a.bma_temp, scale, V)
        return [p_lm] + [(1 - l) * p_lm + l * pk for l in a.bma_lams] + [p_ad] + ([p_nsr] if use_nsr else [])

    def lp_vector(tok_lp, doc_lp):
        """Per-hypothesis log-probs in prior order [GPT] + docs + kNN + [adaptive] (+ [reader])."""
        return torch.cat([tok_lp[:, :1], doc_lp, tok_lp[:, 1:]], 1)

    def update(logw, lp):
        post = logw + lp
        post = post - torch.logsumexp(post, 1, keepdim=True)
        return torch.logaddexp(np.log1p(-a.alpha) + post, np.log(a.alpha) + prior[None])

    if averaging:
        doc_lp_prompt = dec.target_lp.view(n_docs, B, P - 1).transpose(0, 1)
        for t in range(a.prefix - 1, P - 1):
            y = x[:, t + 1]
            th = token_hyps(lg_p[:, t], h_p[:, t], x[:, :t + 1])
            tok_lp = torch.stack([q.gather(1, y[:, None]).squeeze(1) for q in th], 1).clamp(min=1e-30).log()
            logw = update(logw, lp_vector(tok_lp, doc_lp_prompt[:, :, t]))
    lg, h = lg_p[:, -1], h_p[:, -1]
    out = []
    for _ in range(a.G):
        th = token_hyps(lg, h, x)
        if n_docs:
            p_docs = F.softmax(dec.logits, -1).view(n_docs, B, V).transpose(0, 1)
        if averaging:
            w = logw.exp()
            p = w[:, :1] * th[0] + (w[:, 1:1 + n_docs, None] * p_docs).sum(1)
            for j, q in enumerate(th[1:]):
                p = p + w[:, 1 + n_docs + j:2 + n_docs + j] * q
        elif method == "ralm_top1":
            p = p_docs[:, 0]
        else:
            p = th[0]
        p[:, special] = 0
        y = top_p_sample(p, a.top_p, gen)
        if averaging:
            tok_lp = torch.stack([q.gather(1, y[:, None]).squeeze(1) for q in th], 1).clamp(min=1e-30).log()
            doc_lp = p_docs.gather(2, y[:, None, None].expand(-1, n_docs, 1)).squeeze(2).clamp(min=1e-30).log()
            logw = update(logw, lp_vector(tok_lp, doc_lp))
        out.append(y)
        x = torch.cat([x, y[:, None]], 1)
        with torch.autocast("cuda", dtype=torch.float16):
            lg, h = model.step(y[:, None], plain_pos, plain_cache)
        lg, h, plain_pos = lg[:, -1].float(), h[:, -1], plain_pos + 1
        if n_docs:
            dec.feed(y.repeat(n_docs)[:, None])
    return torch.stack(out, 1).cpu().numpy()


def main(argv=None):
    from .rt_retrieval import DenseEncoder, decode, dense_keys, dense_search
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--baselines", required=True)
    p.add_argument("--reader", default="")
    p.add_argument("--domains", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    p.add_argument("--methods", nargs="+", default=None, choices=METHODS)
    p.add_argument("--n", type=int, default=512, help="prompts per domain")
    p.add_argument("--P", type=int, default=128, help="prompt tokens")
    p.add_argument("--G", type=int, default=128, help="generated tokens")
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--knn_k", type=int, default=32)
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--bma_lams", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.9])
    p.add_argument("--bma_temp", type=float, default=0.3)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    t = json.load(open(a.baselines))["methods"]["exact"]["tuned"]
    tuned = t["knn_fixed"]
    ad = tuple(np.array(t[k]) for k in ("knn_adaptive_weights", "knn_adaptive_mu", "knn_adaptive_sd"))
    model = load_rt_model(a.run, dev)
    reader = None
    methods = list(a.methods or [m for m in METHODS if a.reader or "nsr" not in m])
    if a.reader:
        from .realtext import ROOT
        from .rt_nsr import NSR
        ck = torch.load(os.path.join(ROOT, "runs", a.reader, "reader.pt"), map_location=dev)
        assert ck["run"] == a.run and not ck.get("hist", False)
        reader = NSR(ck["d_lm"], ablate=ck.get("ablate", ())).to(dev).eval()
        reader.load_state_dict(ck["reader"])
    encoder = DenseEncoder(dev)
    saved = {}
    for dom in a.domains:
        w, _ = eval_windows(load_corpus(os.path.join(RT, PROMPTS[dom])), a.n, 11)
        prompts, human = w[:, :a.P].copy(), w[:, a.P:a.P + a.G]
        prompts[:, 0] = SP["bos"]
        saved[f"{dom}__prompt"], saved[f"{dom}__human"] = w[:, :a.P], human
        corpus = load_corpus(os.path.join(RT, STORES[dom]))
        index = DocIndex(corpus, value_len=a.L, dim=256, device=dev)
        dk = dense_keys(index, encoder, os.path.join(RT, f"dense_minilm_{STORES[dom].replace('.npz', '')}.npy"))
        ids = dense_search(dk, encoder(decode(w[:, 1:a.prefix]), keep_end=True), a.K)
        docs = index._windows(ids.reshape(-1), a.L).reshape(len(w), a.K, a.L)
        del dk
        index.release()
        del index
        torch.cuda.empty_cache()
        if reader is not None:
            from .rt_nsr import NeighborStore
            ns = NeighborStore(model, store_windows(corpus, a.knn_store_tokens), dev)
            store = ns.store
        else:
            ns, store = None, TokenStore(model, store_windows(corpus, a.knn_store_tokens), dev=dev)
        for m in methods:
            outs = []
            for s in range(0, len(prompts), a.bs):
                outs.append(generate(m, model, store, ns, reader, prompts[s:s + a.bs], docs[s:s + a.bs], a, tuned, ad,
                                     t["bma_all_w_adaptive"], a.seed + s))
            saved[f"{dom}__{m}"] = np.concatenate(outs)
            print(dom, m, "done", flush=True)
            np.savez(a.out.replace(".npz", ".part.npz"), **saved)
        del store, ns
        torch.cuda.empty_cache()
    np.savez(a.out, **saved)


if __name__ == "__main__":
    main()
