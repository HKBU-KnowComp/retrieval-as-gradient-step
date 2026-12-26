"""Real-text evidence sensitivity: does the setx reader use what its evidence says?

    oracle    score held-out windows with no / random / n-gram / same-document evidence
    finetune  fine-tune a setx reader on mixed same-document, retrieved and random evidence,
              then run the oracle test on the result
    ceiling   the same question for a plain GPT, with a same-document chunk in its context
    gpt_bma   GPT reader with each retrieved document in context, online Bayesian averaging over
              {no evidence, top-K documents}, with the FineWeb and the Wikipedia store
    knn_bma   as gpt_bma, plus token-level kNN-LM hypotheses at several interpolation weights,
              with store swap, FineWeb non-regression and in-store memorization
    mix_variants  grouped priors, fixed-share switching and oracle bounds on saved knn_bma log-probs
    overlap   share of scored targets whose preceding n-gram occurs in each kNN store (leakage check)

Same-document evidence is drawn from the query's own document outside the query window, so it shares
the document's latent topic without containing the scored tokens. Source-document exclusion keeps
retrieved evidence from doing the same.

    python -m npscale.rt_evidence finetune --name rt_setx_r20M_mixev --tokens 5e7
    python -m npscale.rt_evidence oracle --run rt_setx_r20M --out runs/rt_setx_r20M/oracle.json
    python -m npscale.rt_evidence ceiling --run rt_param_r20M --out runs/rt_param_r20M/ceiling.json
    python -m npscale.rt_evidence gpt_bma --run rt_param_r20M --K 16 --out runs/rt_param_r20M/gpt_bma.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .realtext import (ROOT, RT, SEQ, SP, DocIndex, _autocast, eval_windows, load_corpus, load_rt_model)

T = SEQ + 1
# {wiki,code}{20M,100M}: the domain-adaptation text of qwen_pilot domains (also up-trained on)
STORE_PATHS = {"fineweb": "fineweb_train.npz", "wikipedia": "wiki_store.npz", "code": "code_store.npz",
               "news2026_20M": "news2026_20M.npz",
               **{f"{d}{n}": f"{d}_extra_{n}.npz" for d in ("wiki", "code") for n in ("20M", "100M")}}
EVAL_FILES = {"fineweb_val": "fineweb_val.npz", "wikipedia_val": "wiki_val.npz", "code_val": "code_val.npz",
              "news2026_val": "news2026_val.npz"}


def same_doc_chunks(corpus, doc, q_start, n, L, rng, pad=SP["pad"]):
    """Up to n length-L chunks of `doc` outside [q_start, q_start + T), right-padded; also the count."""
    lo, hi = int(corpus.offsets[doc]), int(corpus.offsets[doc + 1])
    spans = [(lo, q_start), (q_start + T, hi)]
    starts = [s for a, b in spans for s in range(a, b - L + 1, L)]
    if not starts:
        starts = [a for a, b in spans if b - a >= L // 4]
    out = np.full((n, L), pad, np.int64)
    pick = rng.permutation(len(starts))[:n] if starts else []
    for j, i in enumerate(pick):
        a = starts[i]
        end = min(a + L, q_start if a < q_start else hi)
        out[j, :end - a] = corpus.tokens[a:end]
    return out, len(pick)


def sample_query_windows(corpus, n, rng, min_extra):
    """Document-contained windows from documents with at least `min_extra` tokens outside the window."""
    lens = np.diff(corpus.offsets)
    counts = np.where(lens >= T + min_extra, lens - T + 1, 0).astype(np.int64)
    cum = np.cumsum(counts)
    pick = rng.integers(0, cum[-1], n)
    docs = np.searchsorted(cum, pick, side="right")
    starts = corpus.offsets[docs] + pick - np.where(docs > 0, cum[docs - 1], 0)
    x = np.stack([corpus.tokens[s:s + T] for s in starts]).astype(np.int64)
    return x, starts, docs


def mixed_evidence(corpus, index, x, starts, docs, E, L, rng, p_same, p_random, prefix, expansion,
                   device):
    """Per slot: same-document chunk with prob p_same, else random with prob p_random, else retrieved."""
    q = torch.as_tensor(x[:, :prefix], device=device)
    ret = index.search(q, E, level="L2", q_doc=docs, expansion=expansion).cpu().numpy()
    ev = index._windows(ret.reshape(-1), L).reshape(len(x), E, L)
    rand = index._windows(rng.integers(0, index.n, len(x) * E), L).reshape(len(x), E, L)
    u = rng.random((len(x), E))
    ev = np.where(((u >= p_same) & (u < p_same + p_random))[..., None], rand, ev)
    n_same = (u < p_same).sum(1)
    for i in np.nonzero(n_same)[0]:
        chunks, got = same_doc_chunks(corpus, docs[i], starts[i], int(n_same[i]), L, rng)
        slots = np.nonzero(u[i] < p_same)[0][:got]
        ev[i, slots] = chunks[:got]
    return ev


# ---------------------------------------------------------------------- oracle test
def windows_with_tail(corpus, n, seed, E, L, pad=SP["pad"]):
    """Windows from the start of documents long enough for E evidence chunks after the window."""
    rng = np.random.default_rng(seed)
    lens = np.diff(corpus.offsets)
    ok = np.nonzero(lens >= T + L)[0]
    pick = rng.choice(ok, min(n, len(ok)), replace=False)
    st = corpus.offsets[pick]
    x = np.stack([corpus.tokens[s:s + T] for s in st]).astype(np.int64)
    tails = np.full((len(pick), E, L), pad, np.int64)
    for i, d in enumerate(pick):
        t = corpus.tokens[corpus.offsets[d] + T:corpus.offsets[d + 1]].astype(np.int64)
        for j in range(E):
            seg = t[j * L:(j + 1) * L]
            tails[i, j, :len(seg)] = seg
    return x, tails


@torch.no_grad()
def nll_after_prefix(model, x, ev, prefix, bs, device):
    """Per-window mean NLL of targets after the prefix; ev is (n, E, L) or None."""
    out = []
    model.eval()
    for s in range(0, len(x), bs):
        q = torch.as_tensor(x[s:s + bs], device=device)
        neigh = None if ev is None else torch.as_tensor(ev[s:s + bs], device=device)[:, None]
        with _autocast(device):
            lg = model(q[:, :-1], neighbors=neigh)
        nll = F.cross_entropy(lg.float().transpose(1, 2), q[:, 1:], reduction="none")
        out.append(nll[:, prefix - 1:].mean(1).cpu().numpy())
    return np.concatenate(out)


def paired_ci(a, b, n_boot=2000, seed=0):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]}


def oracle_test(model, n=512, E=4, L=256, prefix=64, bs=8, expansion=4, device="cuda",
                index_max_gb=4.0):
    res = {}
    for name, val, store in [("fineweb", "fineweb_val.npz", "fineweb_train.npz"),
                             ("wikipedia", "wiki_val.npz", "wiki_store.npz")]:
        x, tails = windows_with_tail(load_corpus(os.path.join(RT, val)), n, 0, E, L)
        index = DocIndex(load_corpus(os.path.join(RT, store)), value_len=L, dim=256, device=device,
                         max_key_bytes=int(index_max_gb * 1024 ** 3))
        rng = np.random.default_rng(1)
        rand = index._windows(rng.integers(0, index.n, len(x) * E), L).reshape(len(x), E, L)
        ids = np.concatenate([
            index.search(torch.as_tensor(x[s:s + 32, :prefix], device=device), E, level="L0",
                         expansion=expansion).cpu().numpy() for s in range(0, len(x), 32)])
        ngram = index._windows(ids.reshape(-1), L).reshape(len(x), E, L)
        one = ngram.copy()
        one[:, 0] = tails[:, 0]
        nll = {k: nll_after_prefix(model, x, ev, prefix, bs, device) for k, ev in
               [("none", None), ("random", rand), ("ngram", ngram), ("same_doc_1of4", one),
                ("same_doc_4of4", tails)]}
        res[name] = {"n_windows": len(x), "nll": {k: float(v.mean()) for k, v in nll.items()},
                     "minus_random": {k: paired_ci(v, nll["random"]) for k, v in nll.items() if k != "random"}}
        print(name, json.dumps(res[name]["nll"]), flush=True)
        index.release()
        del index
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def in_context_lp(model, x, prefix_tokens, score_from, bs=16, device="cuda"):
    """(n, Q-1) log-probs of x's targets with optional tokens prepended; NaN before `score_from`."""
    if os.environ.get("NPSCALE_NO_AMP") == "1":
        bs = min(bs, 4)
    out = []
    model.eval()
    for s in range(0, len(x), bs):
        q = x[s:s + bs]
        seq = q if prefix_tokens is None else np.concatenate([prefix_tokens[s:s + bs], q], 1)
        off = 0 if prefix_tokens is None else prefix_tokens.shape[1]
        t = torch.as_tensor(seq, device=device)
        with _autocast(device):
            lg = model(t[:, :-1])
        out.append((-F.cross_entropy(lg.float().transpose(1, 2), t[:, 1:], reduction="none")[:, off:])
                   .cpu().numpy())
    lp = np.concatenate(out)
    lp[:, :score_from - 1] = np.nan
    return lp


def left_pack(ev, pad=SP["pad"]):
    """Move right padding to the left so prepended evidence ends right before the query."""
    out = np.full_like(ev, pad)
    for i, r in enumerate(ev):
        real = r[r != pad]
        out[i, len(r) - len(real):] = real
    return out


def ceiling_main(argv=None):
    """How much a plain GPT gains from a later same-document chunk in context, against another document's."""
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_param_r20M")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    model = load_rt_model(a.run)
    res = {"run": a.run, "config": vars(a)}
    for name, val in [("fineweb", "fineweb_val.npz"), ("wikipedia", "wiki_val.npz")]:
        x, tails = windows_with_tail(load_corpus(os.path.join(RT, val)), a.n, 0, 1, a.L)
        keep = (tails[:, 0] != SP["pad"]).all(1)
        x, same = x[keep, :a.Q], tails[keep, 0]
        other = same[np.random.default_rng(1).permutation(len(same))]
        nll = {k: -np.nanmean(in_context_lp(model, x, pre, a.prefix), 1)
               for k, pre in [("none", None), ("same_doc", same), ("other_doc", other)]}
        res[name] = {"n_windows": int(len(x)), "nll": {k: float(v.mean()) for k, v in nll.items()},
                     "same_minus_other": paired_ci(nll["same_doc"], nll["other_doc"]),
                     "other_minus_none": paired_ci(nll["other_doc"], nll["none"])}
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def gpt_bma_main(argv=None):
    """GPT reader with each retrieved document in context, online Bayesian averaging, both stores."""
    from .clusterbma import online_mixture_logprobs
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_param_r20M")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    res = {"run": a.run, "config": vars(a)}
    ks = [k for k in (1, 2, 4, 8, 16, 32) if k <= a.K]
    for vname, val in [("fineweb", "fineweb_val.npz"), ("wikipedia", "wiki_val.npz")]:
        x, _ = eval_windows_q(load_corpus(os.path.join(RT, val)), a.n, a.Q)
        base = in_context_lp(model, x, None, a.prefix, device=dev)
        per_store = {}
        for sname, spath in [("fineweb", "fineweb_train.npz"), ("wikipedia", "wiki_store.npz")]:
            index = DocIndex(load_corpus(os.path.join(RT, spath)), value_len=a.L, dim=256, device=dev)
            ids = np.concatenate([
                index.search(torch.as_tensor(x[s:s + 32, :a.prefix], device=dev), a.K, level="L0",
                             expansion=4).cpu().numpy() for s in range(0, len(x), 32)])
            hyps = [in_context_lp(model, x, left_pack(index._windows(ids[:, k], a.L)), a.prefix, device=dev)
                    for k in range(a.K)]
            index.release()
            del index
            torch.cuda.empty_cache()
            b = -np.nanmean(base, 1)
            row = {"none": float(b.mean()), "top1_only": float(-np.nanmean(hyps[0]))}
            for k in ks:
                per = -np.nanmean(online_mixture_logprobs([base] + hyps[:k]), 1)
                row[f"bma_top{k}"] = float(per.mean())
            row[f"bma_top{ks[-1]}_minus_none"] = paired_ci(per, b)
            per_store[sname] = per
            res[f"{vname}_val/{sname}_store"] = row
            print(vname, sname, json.dumps(row), flush=True)
        res[f"{vname}_val/wikipedia_minus_fineweb_store"] = paired_ci(per_store["wikipedia"], per_store["fineweb"])
        print(vname, "swap", json.dumps(res[f"{vname}_val/wikipedia_minus_fineweb_store"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def store_windows(corpus, n_tokens):
    """Consecutive 513-token windows (stride 512) over the first n_tokens of a corpus."""
    nw = min(int(n_tokens // SEQ), (len(corpus.tokens) - 1) // SEQ)
    return np.stack([corpus.tokens[i * SEQ:i * SEQ + T] for i in range(nw)]).astype(np.int64)


@torch.no_grad()
def knn_lps(model, store, x, lams, prefix, k=32, temp=0.3, bs=8, device="cuda", search=None):
    """Per-lambda (n, Q-1) log-probs of (1-lam) p_LM + lam p_kNN; NaN before the prefix.
    The kNN temperature is `temp` times the median top-1 distance over all query positions.
    ``search(h, k)`` replaces ``store.search`` (e.g. an IVF index over the projected keys)."""
    search = store.search if search is None else search
    lm, hs = [], []
    model.eval()
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s:s + bs], device=device)
        with _autocast(device):
            lg, h = model(xb[:, :-1], return_hidden=True)
        lm.append(F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2))
        hs.append(h.half())
    lm, h = torch.cat(lm), torch.cat(hs)
    y = torch.as_tensor(x[:, 1:], device=device)
    dist, i = search(h.reshape(-1, h.shape[-1]), k)
    dist = dist.view(len(x), -1, k)
    hit = (store.vals[i] == y.reshape(-1, 1).int()).view(len(x), -1, k).float()
    scale = dist[..., 0].median().clamp(min=1e-3)
    pk = (F.softmax(-dist / (temp * scale), -1) * hit).sum(-1)
    out = {}
    for lam in lams:
        lp = torch.log((1 - lam) * lm.exp() + lam * pk + 1e-30).cpu().numpy()
        lp[:, :prefix - 1] = np.nan
        out[lam] = lp
    return out


def knn_bma_main(argv=None):
    """Bayesian averaging over {GPT, GPT + each retrieved document in context, GPT + kNN-LM at several
    interpolation weights}. Stores are swapped (FineWeb or Wikipedia), never mixed."""
    from .clusterbma import online_mixture_logprobs
    from .realtext import TokenStore
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_param_r20M")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--lams", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.9])
    p.add_argument("--knn_k", type=int, default=32)
    p.add_argument("--knn_temp", type=float, default=0.3)
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--retriever", choices=["ngram", "dense"], default="ngram",
                   help="document retrieval: hashed n-gram index, or MiniLM embeddings (rt_retrieval)")
    p.add_argument("--stores", nargs="+", choices=list(STORE_PATHS), default=["fineweb", "wikipedia"])
    p.add_argument("--evals", nargs="+", choices=list(EVAL_FILES), default=["fineweb_val", "wikipedia_val"])
    p.add_argument("--in_store_tokens", type=float, default=2e7,
                   help="memorization windows are drawn from this many leading store tokens")
    p.add_argument("--host_store", action="store_true", help="kNN keys in CPU memory (stores beyond GPU memory)")
    p.add_argument("--ivf_lists", type=int, default=0, help="faiss IVF-Flat kNN search instead of exact")
    p.add_argument("--nprobe", type=int, default=8)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--save_lps", default="", help="npz path for per-token log-probs of every hypothesis")
    p.add_argument("--doc_file", default="", help="FineWeb documents from this corpus under data/rt "
                   "(dense retriever only; the kNN store is unchanged)")
    p.add_argument("--doc_store_tokens", type=float, default=0,
                   help="FineWeb documents only from windows inside the document corpus's first this many tokens")
    p.add_argument("--skip_knn", action="store_true", help="document hypotheses only")
    p.add_argument("--doc_bs", type=int, default=16, help="batch of [document; query] rows")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if (a.doc_file or a.doc_store_tokens) and a.retriever != "dense":
        raise ValueError("--doc_file / --doc_store_tokens need --retriever dense")
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    saved = {}
    paths = STORE_PATHS
    stores = {s: load_corpus(os.path.join(RT, paths[s])) for s in a.stores}
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    if "fineweb" in stores:
        fw_store_windows = store_windows(stores["fineweb"], min(a.knn_store_tokens, a.in_store_tokens))
        pick = np.random.default_rng(5).choice(len(fw_store_windows), a.n, replace=False)
        evals["fineweb_in_store"] = fw_store_windows[pick, :a.Q]
        del fw_store_windows
    encoder = None
    if a.retriever == "dense":
        from .rt_retrieval import DenseEncoder
        encoder = DenseEncoder(dev)
    res = {"run": a.run, "config": vars(a), "results": {}}
    per_window = {}
    for sname, corpus in stores.items():
        targets = [e for e in evals if e != "fineweb_in_store" or sname == "fineweb"]
        t0 = time.time()
        if encoder is None:
            index = DocIndex(corpus, value_len=a.L, dim=256, device=dev)
        else:
            from .rt_retrieval import DocRetriever, decode
            own = sname == "fineweb"
            index = DocRetriever(a.doc_file if own and a.doc_file else paths[sname], encoder, a.L,
                                 int(a.doc_store_tokens) if own else 0, dev)
            res.setdefault("doc_windows", {})[sname] = index.n_windows
        # dense document keys are cached per store file, so this is the build time only on a first run
        res.setdefault("timing", {})[f"doc_index/{sname}"] = time.time() - t0
        docs = {}
        for e in targets:
            x = evals[e]
            if encoder is None:
                ids = np.concatenate([
                    index.search(torch.as_tensor(x[s:s + 32, :a.prefix], device=dev), a.K, level="L0",
                                 expansion=4).cpu().numpy() for s in range(0, len(x), 32)])
                win = index._windows
            else:
                ids = index.search(encoder(decode(x[:, :a.prefix]), keep_end=True), a.K)
                win = index.windows
            docs[e] = [in_context_lp(model, x, left_pack(win(ids[:, k], a.L)), a.prefix, bs=a.doc_bs, device=dev)
                       for k in range(a.K)]
        index.release()
        del index
        torch.cuda.empty_cache()
        if a.skip_knn:
            for e in targets:
                base = in_context_lp(model, evals[e], None, a.prefix, device=dev)
                if a.save_lps:
                    saved[f"{e}__{sname}__base"] = base.astype(np.float32)
                    saved[f"{e}__{sname}__docs"] = np.stack(docs[e]).astype(np.float32)
                nll = {"none": -np.nanmean(base, 1), "docs": -np.nanmean(online_mixture_logprobs([base] + docs[e]), 1)}
                res["results"][f"{e}/{sname}_store"] = {
                    "nll": {k: float(v.mean()) for k, v in nll.items()},
                    "minus_none": {"docs": paired_ci(nll["docs"], nll["none"], a.n_boot)}}
                print(e, sname, json.dumps(res["results"][f"{e}/{sname}_store"]["nll"]), flush=True)
            continue
        t0 = time.time()
        store = TokenStore(model, store_windows(corpus, a.knn_store_tokens), dev=dev, host=a.host_store)
        res["timing"][f"knn_store/{sname}"] = time.time() - t0
        search = None
        if a.ivf_lists:
            from .clusterbma_knn import IVFSearch
            ivf = IVFSearch(store, a.ivf_lists, a.nprobe)
            res.setdefault("knn_search_flops_per_token", {})[sname] = ivf.flops_per_query()
            search = lambda h, k: ivf(h.half() @ store.proj, k)  # noqa: E731
        knn = {e: knn_lps(model, store, evals[e], a.lams, a.prefix, a.knn_k, a.knn_temp, device=dev,
                          search=search)
               for e in targets}
        knn_tokens = int(len(store.vals))
        del store, search
        if a.ivf_lists:
            del ivf
        torch.cuda.empty_cache()
        for e in targets:
            base = in_context_lp(model, evals[e], None, a.prefix, device=dev)
            kh = [knn[e][lam] for lam in a.lams]
            if a.save_lps:
                saved[f"{e}__{sname}__base"] = base.astype(np.float32)
                saved[f"{e}__{sname}__docs"] = np.stack(docs[e]).astype(np.float32)
                saved[f"{e}__{sname}__knn"] = np.stack(kh).astype(np.float32)
            arms = {"none": base, "docs": online_mixture_logprobs([base] + docs[e]),
                    "knn": online_mixture_logprobs([base] + kh),
                    "docs+knn": online_mixture_logprobs([base] + docs[e] + kh)}
            for lam in a.lams:
                arms[f"knn_fixed_{lam}"] = knn[e][lam]
            nll = {k: -np.nanmean(v, 1) for k, v in arms.items()}
            row = {"knn_store_tokens": knn_tokens, "nll": {k: float(v.mean()) for k, v in nll.items()},
                   "minus_none": {k: paired_ci(v, nll["none"], a.n_boot) for k, v in nll.items() if k != "none"}}
            res["results"][f"{e}/{sname}_store"] = row
            per_window[(e, sname)] = nll
            print(e, sname, json.dumps(row["nll"]), flush=True)
    if ("wikipedia_val", "wikipedia") in per_window and ("wikipedia_val", "fineweb") in per_window:
        res["store_swap"] = {arm: paired_ci(per_window[("wikipedia_val", "wikipedia")][arm],
                                            per_window[("wikipedia_val", "fineweb")][arm], a.n_boot)
                             for arm in ("docs", "knn", "docs+knn")}
        res["fineweb_store_swap"] = {arm: paired_ci(per_window[("fineweb_val", "wikipedia")][arm],
                                                    per_window[("fineweb_val", "fineweb")][arm], a.n_boot)
                                     for arm in ("docs", "knn", "docs+knn")}
        print("swap", json.dumps(res["store_swap"]), flush=True)
    if ("code_val", "code") in per_window and ("code_val", "fineweb") in per_window:
        res["code_store_swap"] = {arm: paired_ci(per_window[("code_val", "code")][arm],
                                                 per_window[("code_val", "fineweb")][arm], a.n_boot)
                                  for arm in ("docs", "knn", "docs+knn")}
        print("code swap", json.dumps(res["code_store_swap"]), flush=True)
    if a.save_lps:
        np.savez(a.save_lps, **saved)
    json.dump(res, open(a.out, "w"), indent=1)


def ngram_hashes(tokens, n):
    """64-bit polynomial hashes of every n-gram along the last axis (wrapping arithmetic)."""
    t = np.asarray(tokens).astype(np.uint64)
    m = t.shape[-1] - n + 1
    h = np.zeros(t.shape[:-1] + (m,), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * np.uint64(1_000_003) + t[..., j:m + j]
    return h


def overlap_main(argv=None):
    """Share of scored targets whose preceding n-gram (ending at the target) occurs in a kNN store,
    for each evaluation slice and store: a leakage check on the store-swap gain."""
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--orders", type=int, nargs="+", default=[8, 13, 32])
    p.add_argument("--stores", nargs="+", choices=["fineweb", "wikipedia"], default=["fineweb", "wikipedia"])
    p.add_argument("--lps", default="", help="knn_bma --save_lps file: also score targets with a novel n-gram")
    p.add_argument("--novel_order", type=int, default=13)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    evals = {"fineweb_val": eval_windows_q(load_corpus(os.path.join(RT, "fineweb_val.npz")), a.n, a.Q)[0],
             "wikipedia_val": eval_windows_q(load_corpus(os.path.join(RT, "wiki_val.npz")), a.n, a.Q)[0]}
    lps = np.load(a.lps) if a.lps else {}
    res = {"config": vars(a), "results": {}, "novel": {}}
    paths = {"fineweb": "fineweb_train.npz", "wikipedia": "wiki_store.npz"}
    for sname in a.stores:
        toks = store_windows(load_corpus(os.path.join(RT, paths[sname])), a.store_tokens)
        for n in a.orders:
            stored = np.unique(np.concatenate([ngram_hashes(toks[s:s + 16384], n).ravel()
                                               for s in range(0, len(toks), 16384)]))
            for e, x in evals.items():
                q = ngram_hashes(x, n)
                # column c is the n-gram ending at target c + n - 1 (input position c + n - 2)
                q = q[:, max(a.prefix - n + 1, 0):]
                share = float(np.isin(q, stored).mean())
                res["results"].setdefault(f"{e}/{sname}_store", {})[f"{n}gram"] = share
                print(e, sname, n, share, flush=True)
                if a.lps and n == a.novel_order and f"{e}__{sname}__base" in lps.files:
                    seen = np.zeros(x[:, 1:].shape, bool)
                    seen[:, n - 2:] = np.isin(ngram_hashes(x, n), stored)
                    res["novel"][f"{e}/{sname}_store"] = novel_nll(lps, f"{e}__{sname}", ~seen, a.n_boot)
                    print("novel", e, sname, json.dumps(res["novel"][f"{e}/{sname}_store"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def novel_nll(lps, sl, novel, n_boot):
    """NLL of none / kNN / documents + kNN averaging on all scored targets and on targets whose
    n-gram is absent from the store; differences against no evidence are paired per window."""
    from .clusterbma import fixed_share_logprobs, online_mixture_logprobs
    from .mixvariants import group_prior
    base, docs, knn = lps[sl + "__base"], list(lps[sl + "__docs"]), list(lps[sl + "__knn"])
    arms = {"none": base, "knn": online_mixture_logprobs([base] + knn),
            "docs+knn": fixed_share_logprobs([base] + docs + knn, 0.01, group_prior(len(docs), len(knn)))}
    scored = ~np.isnan(base)
    out = {"share_novel": float(novel[scored].mean())}
    for subset, mask in (("all", np.ones_like(novel)), ("novel", novel)):
        # windows whose every scored target is a stored n-gram have no novel targets and are left out
        rows = (mask & scored).any(1)
        per = {k: -np.nanmean(np.where(mask, v, np.nan)[rows], 1) for k, v in arms.items()}
        out[subset] = {"n_windows": int(rows.sum()), "nll": {k: float(v.mean()) for k, v in per.items()},
                       "minus_none": {k: paired_ci(v, per["none"], n_boot) for k, v in per.items() if k != "none"}}
    return out


def mix_variants_main(argv=None):
    """Score every weighting scheme of ``mixvariants`` on the log-probs saved by ``knn_bma --save_lps``."""
    from .mixvariants import variants
    p = argparse.ArgumentParser()
    p.add_argument("--lps", required=True)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    z = np.load(a.lps)
    slices = sorted({k.rsplit("__", 1)[0] for k in z.files})
    res, per = {"lps": a.lps, "results": {}}, {}
    for sl in slices:
        base, docs, knn = z[sl + "__base"], z[sl + "__docs"], z[sl + "__knn"]
        keep = ~np.isnan(base)
        nll = {k: -np.nanmean(v, 1) for k, v in variants(base, list(docs), list(knn), keep).items()}
        per[sl] = nll
        res["results"][sl.replace("__", "/") + "_store"] = {
            "nll": {k: float(v.mean()) for k, v in nll.items()},
            "minus_knn": {k: paired_ci(v, nll["knn"], a.n_boot) for k, v in nll.items() if k != "knn"},
        }
        print(sl, json.dumps(res["results"][sl.replace("__", "/") + "_store"]["nll"]), flush=True)
    if "wikipedia_val__wikipedia" in per:
        arms = list(per["wikipedia_val__wikipedia"])
        res["store_swap"] = {k: paired_ci(per["wikipedia_val__wikipedia"][k], per["wikipedia_val__fineweb"][k],
                                          a.n_boot) for k in arms}
        res["fineweb_store_swap"] = {k: paired_ci(per["fineweb_val__wikipedia"][k],
                                                  per["fineweb_val__fineweb"][k], a.n_boot) for k in arms}
    json.dump(res, open(a.out, "w"), indent=1)


def eval_windows_q(corpus, n, Q):
    x, starts = eval_windows(corpus, n, 0)
    return x[:, :Q], starts


def oracle_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_setx_r20M")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = {"run": a.run, **oracle_test(load_rt_model(a.run), n=a.n)}
    json.dump(res, open(a.out, "w"), indent=1)


# ---------------------------------------------------------------------- fine-tuning
def finetune_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", default="rt_setx_r20M")
    p.add_argument("--tokens", type=float, default=5e7)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--micro_bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--E", type=int, default=4)
    p.add_argument("--evidence_len", type=int, default=256)
    p.add_argument("--p_same", type=float, default=0.5)
    p.add_argument("--p_random", type=float, default=0.15)
    p.add_argument("--min_extra", type=int, default=256,
                   help="tokens the query document must have outside the query window")
    p.add_argument("--retrieval_prefix", type=int, default=64)
    p.add_argument("--expansion", type=int, default=4)
    p.add_argument("--n_oracle", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.bs % a.micro_bs:
        p.error("bs must be a multiple of micro_bs")
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "results.json")):
        print("already done", out)
        return
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    corpus = load_corpus(os.path.join(RT, "fineweb_train.npz"))
    model = load_rt_model(a.init, dev).float()
    index = DocIndex(corpus, value_len=a.evidence_len, dim=256, device=dev)
    steps = int(a.tokens / (a.bs * SEQ))
    json.dump(dict(vars(a), steps=steps, model=model.cfg.to_dict(), spec="realtext_finetune"),
              open(os.path.join(out, "config.json"), "w"), indent=1)
    decay = [q for n_, q in model.named_parameters() if q.dim() >= 2 and "wte" not in n_]
    no_decay = [q for n_, q in model.named_parameters() if not (q.dim() >= 2 and "wte" not in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")
    log = open(os.path.join(out, "metrics.jsonl"), "w")
    t0 = time.time()
    for step in range(steps):
        model.train()
        lr_t = a.lr * min(1.0, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr_t
        x, starts, docs = sample_query_windows(corpus, a.bs, rng, a.min_extra)
        ev = mixed_evidence(corpus, index, x, starts, docs, a.E, a.evidence_len, rng, a.p_same,
                            a.p_random, a.retrieval_prefix, a.expansion, dev)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for s in range(0, a.bs, a.micro_bs):
            xb = torch.as_tensor(x[s:s + a.micro_bs], device=dev)
            nb = torch.as_tensor(ev[s:s + a.micro_bs], device=dev)[:, None]
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(xb[:, :-1], neighbors=nb)
                loss = F.cross_entropy(lg[:, a.retrieval_prefix - 1:].float().reshape(-1, lg.shape[-1]),
                                       xb[:, a.retrieval_prefix:].reshape(-1)) * (a.micro_bs / a.bs)
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "loss": total, "lr": lr_t,
                   "tok_per_s": (step + 1) * a.bs * SEQ / (time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if (step + 1) % 500 == 0:
                print(rec, flush=True)
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()}, "cfg": model.cfg.to_dict()},
               os.path.join(out, "model_fp16.pt"))
    index.release()
    del index
    torch.cuda.empty_cache()
    res = {"train_time_s": time.time() - t0, "steps": steps,
           "oracle": oracle_test(model.eval(), n=a.n_oracle, device=dev)}
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(json.dumps(res["oracle"]), flush=True)


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    {"oracle": oracle_main, "finetune": finetune_main, "ceiling": ceiling_main,
     "gpt_bma": gpt_bma_main, "knn_bma": knn_bma_main, "mix_variants": mix_variants_main,
     "overlap": overlap_main}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
