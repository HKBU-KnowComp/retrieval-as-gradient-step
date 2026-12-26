"""Zero-shot tasks: does retrieval help beyond perplexity, and only on text the store can be copied from?

Multiple-choice tasks are scored as in lm-evaluation-harness: every candidate continuation is scored
by its summed log-prob given the context (``acc``) and by that sum divided by the continuation's
length in characters (``acc_norm``); LAMBADA is scored by the NLL of the last word. Contexts are
formatted as in the harness; SciQ is closed-book (no support passage); BLiMP compares the full good
and bad sentences of a pair. Arms are those of ``rt_facts`` (the kNN-LM and the averaging frozen from
an rt_baselines result tuned on FineWeb), plus

    bma_all_task       the averaging with its weights carried from item to item over the task's
                       contexts (never the answers), so it learns which strategies suit the task
    nsr, bma_all+nsr   the neighbour-set reader alone and as one more hypothesis (--reader)

Averaging weights are updated on each row's context before its continuation is scored. Every item
is also tagged with how much of it is in the training corpus (share of the gold row's 8-grams in the
2B-token training bitset) and how copyable its answer is from the store (share of gold-answer
tokens among the k neighbours' next tokens), so gains can be split into memorization and
generalization.

    python -m npscale.rt_tasks --run rt2B_r85M_s0 --baselines runs/rt2B_r85M_s0/baselines_s20M.json \
        --out runs/rt2B_r85M_s0/tasks.json
"""
import argparse
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

from .clusterbma import fixed_share_logprobs, online_mixture_logprobs
from .mixvariants import group_prior
from .realtext import RT, SP, ngram_hash, load_corpus, load_rt_model
from .rt_baselines import all_prior, apply_adaptive, interp
from .rt_evidence import in_context_lp, left_pack, paired_ci, store_windows
from .rt_sweep import knn_probs, lm_pass

TASKS = ("hellaswag", "piqa", "winogrande", "arc_easy", "openbookqa", "sciq", "blimp", "lambada")
NORM = {"hellaswag", "piqa", "arc_easy", "openbookqa"}
STORES = {"fineweb": "fineweb_train.npz", "wikipedia": "wiki_store.npz", "fineweb2B": "fineweb_train.npz"}
KNN_CORPORA = {"fineweb2B": ["fineweb_train_2B.npz"]}
MAX_ROW = 256
CONTAM_EDGES = (0.0, 0.25, 0.75, 1.0001)


def _hs(text):
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


TRAIN_SPLIT = {"hellaswag": "train", "piqa": "train", "winogrande": "train", "arc_easy": "train",
               "openbookqa": "train", "sciq": "train"}


def task_items(name, n_items, seed, train=False):
    """Items {rows: [(context, continuation)], gold, query} with the harness's formatting, cached
    under data/tasks so that jobs do not depend on the hub. ``train`` takes the task's training split
    (disjoint from the evaluation split) for fine-tuning."""
    if train and name not in TRAIN_SPLIT:
        raise ValueError(f"{name} has no training split")
    tag = "_train" if train else ""
    cache = os.path.join(RT, "..", "tasks", f"{name}{tag}_n{n_items}_s{seed}.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    from datasets import get_dataset_config_names, load_dataset
    rng = np.random.default_rng(seed)
    items = []
    if name == "hellaswag":
        for r in load_dataset("Rowan/hellaswag", split="train" if train else "validation"):
            ctx = _hs(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize())
            items.append({"rows": [(ctx, " " + _hs(e)) for e in r["endings"]], "gold": int(r["label"]), "query": ctx})
    elif name == "piqa":
        for r in load_dataset("ybisk/piqa", split="train" if train else "validation", revision="refs/convert/parquet"):
            ctx = f"Question: {r['goal']}\nAnswer:"
            items.append({"rows": [(ctx, " " + r["sol1"]), (ctx, " " + r["sol2"])], "gold": int(r["label"]),
                          "query": r["goal"]})
    elif name == "winogrande":
        for r in load_dataset("allenai/winogrande", "winogrande_xl", split="train" if train else "validation"):
            s = r["sentence"]
            i = s.index("_")
            cont = " " + s[i + 1:].strip()
            items.append({"rows": [(s[:i] + r["option1"], cont), (s[:i] + r["option2"], cont)],
                          "gold": int(r["answer"]) - 1, "query": s})
    elif name in ("arc_easy", "openbookqa"):
        sp = "train" if train else "test"
        d = (load_dataset("allenai/ai2_arc", "ARC-Easy", split=sp) if name == "arc_easy"
             else load_dataset("allenai/openbookqa", "main", split=sp))
        for r in d:
            q = r["question"] if name == "arc_easy" else r["question_stem"]
            ctx = f"Question: {q}\nAnswer:" if name == "arc_easy" else q
            labels = list(r["choices"]["label"])
            if r["answerKey"] not in labels:
                continue
            items.append({"rows": [(ctx, " " + t) for t in r["choices"]["text"]],
                          "gold": labels.index(r["answerKey"]), "query": q})
    elif name == "sciq":
        for r in load_dataset("allenai/sciq", split="train" if train else "test"):
            ctx = f"Question: {r['question']}\nAnswer:"
            c = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
            items.append({"rows": [(ctx, " " + t) for t in c], "gold": 3, "query": r["question"]})
    elif name == "blimp":
        per = max(1, n_items // 67)
        local = os.path.expanduser("~/.cache/huggingface/datasets/nyu-mll___blimp")
        cfgs = sorted(os.listdir(local)) if os.path.isdir(local) else get_dataset_config_names("nyu-mll/blimp")
        for cfg in cfgs:
            d = load_dataset("nyu-mll/blimp", cfg, split="train")
            for j in rng.choice(len(d), min(per, len(d)), replace=False):
                r = d[int(j)]
                items.append({"rows": [("", r["sentence_good"]), ("", r["sentence_bad"])], "gold": 0, "query": None,
                              "sub": cfg})
    elif name == "lambada":
        for r in load_dataset("EleutherAI/lambada_openai", "default", split="test"):
            ctx, last = r["text"].rsplit(" ", 1)
            items.append({"rows": [(ctx, " " + last)], "gold": 0, "query": ctx})
    else:
        raise ValueError(name)
    if len(items) > n_items:
        items = [items[i] for i in np.sort(rng.choice(len(items), n_items, replace=False))]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(items, open(cache, "w"))
    return items


def encode(items):
    from .tok import encode as enc
    for it in items:
        it["ids"] = []
        for ctx, cont in it["rows"]:
            c = enc(cont)[:MAX_ROW - 2]
            p = enc(ctx) if ctx else []
            p = p[max(0, len(p) - (MAX_ROW - 1 - len(c))):]
            it["ids"].append(([SP["bos"]] + p, c))
    return items


def sequences(items):
    """(rows, W + 1) right-padded tokens; (rows, W) masks of context and continuation targets."""
    rows = [p + c for it in items for p, c in it["ids"]]
    width = max(map(len, rows))
    x = np.full((len(rows), width), SP["pad"], np.int64)
    ev = np.zeros((len(rows), width - 1), bool)
    ans = np.zeros_like(ev)
    k = 0
    for it in items:
        for p, c in it["ids"]:
            x[k, :len(p) + len(c)] = p + c
            ev[k, :len(p) - 1] = True
            ans[k, len(p) - 1:len(p) - 1 + len(c)] = True
            k += 1
    return x, ev, ans


def fixed_share_from(H, alpha, log_prior, logw0):
    """``fixed_share_logprobs`` started from per-row log-weights (nh, n); also returns the final weights."""
    prior = (log_prior - np.logaddexp.reduce(log_prior))[:, None]
    logw = logw0 - np.logaddexp.reduce(logw0, axis=0, keepdims=True)
    nh, n, T = H.shape
    out = np.full((n, T), np.nan)
    keep, share = np.log1p(-alpha), np.log(alpha)
    for t in range(T):
        valid = ~np.isnan(H[0, :, t])
        if not valid.any():
            continue
        joint = logw + np.nan_to_num(H[:, :, t], nan=0.0)
        z = np.logaddexp.reduce(joint, axis=0)
        out[valid, t] = z[valid]
        post = np.logaddexp(keep + joint - z, share + prior)
        logw = np.where(valid[None], post, logw)
    return out, logw


def task_stream(hyps, ev, row_item, alpha, log_prior):
    """Averaging whose starting weights for item i are the weights after the contexts of items < i
    (first row of each item; answers never update the carried weights)."""
    H = np.stack(hyps)
    nh = len(H)
    first = np.r_[0, np.nonzero(np.diff(row_item))[0] + 1]
    state = log_prior - np.logaddexp.reduce(log_prior)
    starts = np.zeros((nh, len(row_item)))
    for i, r in enumerate(first):
        end = first[i + 1] if i + 1 < len(first) else len(row_item)
        starts[:, r:end] = state[:, None]
        ctx = np.where(ev[r][None, None], H[:, r:r + 1], np.nan)
        _, w = fixed_share_from(ctx, alpha, log_prior, state[:, None])
        state = w[:, 0]
    out, _ = fixed_share_from(H, alpha, log_prior, starts)
    return out


def contam_cache(name, n_items, n, corpus_file):
    """Token-level caches are per tokenizer: corpora of other backends share file names with data/rt."""
    tag = "" if os.path.basename(RT) == "rt" else os.path.basename(RT) + "_"
    return os.path.join(RT, "..", "tasks", f"{name}_n{n_items}_contam{n}_{tag}{os.path.basename(corpus_file)}.npy")


def contamination(name, items, corpus_file, n=13, chunk=50_000_000):
    """Per item, the share of the gold row's n-grams (context and answer, 64-bit hashes) that occur
    anywhere in the training corpus; exact up to hash collisions. Cached per task."""
    cache = contam_cache(name, len(items), n, corpus_file)
    if os.path.exists(cache):
        return np.load(cache)
    grams = []
    for it in items:
        p, c = it["ids"][it["gold"]]
        t = np.array(p[1:] + c, np.int64)
        grams.append(ngram_hash(t, n) if len(t) >= n else np.zeros(0, np.uint64))
    q = np.unique(np.concatenate(grams))
    found = np.zeros(len(q), bool)
    tokens = load_corpus(corpus_file).tokens
    for s in range(0, len(tokens), chunk):
        h = ngram_hash(np.asarray(tokens[s:s + chunk + n - 1]), n)
        found |= np.isin(q, h)
    out = np.array([found[np.searchsorted(q, g)].mean() if len(g) else 0.0 for g in grams])
    np.save(cache, out)
    return out


def precompute_contamination(names, n_items, seed, corpus_file, n=13, chunk=50_000_000):
    """``contamination`` for several tasks in one pass over the corpus."""
    per = {}
    for name in names:
        items = encode(task_items(name, n_items, seed))
        grams = []
        for it in items:
            p, c = it["ids"][it["gold"]]
            t = np.array(p[1:] + c, np.int64)
            grams.append(ngram_hash(t, n) if len(t) >= n else np.zeros(0, np.uint64))
        per[name] = (items, grams)
    q = np.unique(np.concatenate([g for _, gs in per.values() for g in gs]))
    found = np.zeros(len(q), bool)
    tokens = load_corpus(corpus_file).tokens
    for s in range(0, len(tokens), chunk):
        found |= np.isin(q, ngram_hash(np.asarray(tokens[s:s + chunk + n - 1]), n))
        print(f"contamination: {s + chunk:,} tokens, {found.mean():.4f} of n-grams found", flush=True)
    for name, (items, grams) in per.items():
        out = np.array([found[np.searchsorted(q, g)].mean() if len(g) else 0.0 for g in grams])
        np.save(contam_cache(name, len(items), n, corpus_file), out)
        print(name, "mean", round(float(out.mean()), 4), "share>0.5", round(float((out > 0.5).mean()), 4), flush=True)


def scores(lp, ans, items, char_len):
    s = np.where(ans, np.nan_to_num(lp, nan=0.0), 0.0).sum(1)
    out, k = [], 0
    for it in items:
        n = len(it["ids"])
        out.append((s[k:k + n], s[k:k + n] / char_len[k:k + n]))
        k += n
    return out


def summarize(name, arm_lps, ans, items, char_len, contam, copy, n_boot):
    gold = np.array([it["gold"] for it in items])
    res = {"n": len(items), "metric": "answer_nll" if name == "lambada" else ("acc_norm" if name in NORM else "acc")}
    per = {}
    for k, lp in arm_lps.items():
        sc = scores(lp, ans, items, char_len)
        per[k] = {"acc": np.array([float(np.argmax(s) == g) for (s, _), g in zip(sc, gold)]),
                  "acc_norm": np.array([float(np.argmax(m) == g) for (_, m), g in zip(sc, gold)]),
                  "answer_nll": np.array([-s[g] for (s, _), g in zip(sc, gold)])}
    m = res["metric"]
    res["score"] = {k: float(v[m].mean()) for k, v in per.items()}
    res["answer_nll"] = {k: float(v["answer_nll"].mean()) for k, v in per.items()}
    res["minus_none"] = {k: paired_ci(v[m], per["none"][m], n_boot) for k, v in per.items() if k != "none"}
    res["contamination_mean"] = float(contam.mean())
    res["copy_mean"] = float(np.nanmean(copy))
    buckets = {}
    for lo, hi in zip(CONTAM_EDGES[:-1], CONTAM_EDGES[1:]):
        sel = (contam >= lo) & (contam < hi)
        if sel.sum() >= 20:
            buckets[f"[{lo:g},{min(hi, 1):g}]"] = {
                "n": int(sel.sum()), "score": {k: float(v[m][sel].mean()) for k, v in per.items()},
                "minus_none": {k: paired_ci(v[m][sel], per["none"][m][sel], n_boot) for k, v in per.items() if k != "none"}}
    res["by_contamination"] = buckets
    return res, {k: v[m] for k, v in per.items()}


SELECT = ("none", "knn_fixed", "knn_adaptive", "ralm_top1", "bma_all")


def mc_acc(lp, ans, items, char_len, metric):
    gold = [it["gold"] for it in items]
    sc = scores(lp, ans, items, char_len)
    return float(np.mean([np.argmax(s if metric == "acc" else n) == g for (s, n), g in zip(sc, gold)]))


def fit_weights(hyps, ans, items, char_len, norm, log_prior, steps=300, lr=0.05, l2=0.01):
    """Static mixture weights over the strategies that maximize the probability of the gold candidate
    under the evaluation's scoring rule (softmax over candidates' summed or per-character log-probs),
    on labelled held-out items; L2 pull towards the prior keeps them close to it on little data."""
    H = torch.as_tensor(np.nan_to_num(np.stack(hyps)[:, ans], nan=0.0))
    rows = torch.as_tensor(np.nonzero(ans)[0])
    n_rows = ans.shape[0]
    sizes = [len(it["ids"]) for it in items]
    item_mean = np.repeat([char_len[o:o + n].mean() for o, n in zip(np.r_[0, np.cumsum(sizes)[:-1]], sizes)], sizes)
    scale = torch.as_tensor(char_len / item_mean if norm else np.ones(n_rows))
    first = np.r_[0, np.cumsum(sizes)[:-1]]
    idx = torch.as_tensor(first[:, None] + np.minimum(np.arange(max(sizes))[None], np.array(sizes)[:, None] - 1))
    pad = torch.as_tensor(np.arange(max(sizes))[None] >= np.array(sizes)[:, None])
    gold = torch.as_tensor([it["gold"] for it in items])
    z0 = torch.as_tensor(log_prior - np.logaddexp.reduce(log_prior))
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        lw = torch.log_softmax(z, 0)
        tok = torch.logsumexp(lw[:, None] + H, 0)
        row = torch.zeros(n_rows, dtype=tok.dtype).index_add_(0, rows, tok) / scale
        cand = row[idx].masked_fill(pad, -torch.inf)
        loss = F.cross_entropy(cand, gold)
        loss = loss + l2 * ((z - z0) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.log_softmax(z, 0).detach().numpy()


def main(argv=None):
    from .realtext import TokenStore
    from .rt_retrieval import DenseEncoder, DocRetriever
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--baselines", required=True, help="rt_baselines result whose exact-search tuning is frozen")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--n_items", type=int, default=2000)
    p.add_argument("--stores", nargs="+", choices=list(STORES), default=list(STORES))
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--host_store", action="store_true")
    p.add_argument("--streaming", action="store_true", help="IVF-PQ kNN store built in one streaming pass "
                   "(stores in KNN_CORPORA; documents still from the store's dense index)")
    p.add_argument("--ivfpq_lists", type=int, default=131072)
    p.add_argument("--pq_m", type=int, default=32)
    p.add_argument("--nprobe", type=int, default=256)
    p.add_argument("--knn_k", type=int, default=32)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--bma_lams", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.9])
    p.add_argument("--bma_temp", type=float, default=0.3)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--reader", default="", help="rt_nsr run name (trained for this --run)")
    p.add_argument("--lm_run", default="", help="fine-tuned model (rt_sft) that scores answers and reads "
                   "documents; --run still embeds the store and the kNN queries")
    p.add_argument("--train_corpus", default=os.path.join(RT, "fineweb_train_2B.npz"),
                   help="corpus the model was trained on, for the contamination split")
    p.add_argument("--fit_dev", type=int, default=0, help="with --lm_run: fit strategy weights per task on "
                   "this many held-out training items of rt_sft (bma_fit, select_dev)")
    p.add_argument("--doc_file", default="", help="FineWeb documents from this corpus under data/rt "
                   "(the kNN store is unchanged)")
    p.add_argument("--doc_store_tokens", type=float, default=0,
                   help="FineWeb documents only from windows inside the document corpus's first this many tokens")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--doc_bs", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    t = json.load(open(a.baselines))["methods"]["exact"]["tuned"]
    tuned = t["knn_fixed"]
    ad = tuple(np.array(t[k]) for k in ("knn_adaptive_weights", "knn_adaptive_mu", "knn_adaptive_sd"))
    temps = sorted({tuned["temp"], a.bma_temp})
    model = load_rt_model(a.run, dev)
    lm_model = load_rt_model(a.lm_run, dev) if a.lm_run else model
    assert not (a.lm_run and a.reader), "the reader was trained on the base model's features"
    reader = None
    if a.reader:
        from .rt_nsr import NSR
        from .realtext import ROOT
        ck = torch.load(os.path.join(ROOT, "runs", a.reader, "reader.pt"), map_location=dev)
        assert ck["run"] == a.run, (ck["run"], a.run)
        reader = NSR(ck["d_lm"], ablate=ck.get("ablate", ()), hist=ck.get("hist", False)).to(dev).eval()
        reader.load_state_dict(ck["reader"])
    data = {}
    if a.fit_dev:
        from .rt_sft import split_train_dev
        assert a.lm_run, "--fit_dev is for fine-tuned models"
        _, dev_items = split_train_dev(n_dev=a.fit_dev, seed=a.seed)
        for name in a.tasks:
            if name in dev_items:
                items = dev_items[name]
                x, ev, ans = sequences(items)
                char_len = np.array([max(1, len(cont)) for it in items for _, cont in it["rows"]], np.float64)
                row_item = np.repeat(np.arange(len(items)), [len(it["ids"]) for it in items])
                data[name + "@dev"] = (items, x, ev, ans, char_len, row_item, np.zeros(len(items)))
    for name in a.tasks:
        items = encode(task_items(name, a.n_items, a.seed))
        x, ev, ans = sequences(items)
        char_len = np.array([max(1, len(cont)) for it in items for _, cont in it["rows"]], np.float64)
        row_item = np.repeat(np.arange(len(items)), [len(it["ids"]) for it in items])
        data[name] = (items, x, ev, ans, char_len, row_item, contamination(name, items, a.train_corpus))
        print(name, len(items), "items", x.shape, "contamination", round(float(data[name][6].mean()), 3), flush=True)
    encoder = DenseEncoder(dev)
    res = {"run": a.run, "config": vars(a), "knn_fixed": tuned, "tasks": {n: {} for n in a.tasks}}
    saved = {}
    dev_fit = {}
    for sname in a.stores:
        corpus = load_corpus(os.path.join(RT, STORES[sname]))
        own = sname.startswith("fineweb")
        retr = DocRetriever(a.doc_file if own and a.doc_file else STORES[sname], encoder, a.L,
                            int(a.doc_store_tokens) if own else 0, dev)
        res.setdefault("doc_windows", {})[sname] = retr.n_windows
        docs_by_task = {}
        for name, (items, x, ev, ans, _, row_item, _) in data.items():
            if items[0]["query"] is None:
                docs_by_task[name] = []
                continue
            q = encoder([it["query"] for it in items], keep_end=True)
            ids = retr.search(q, a.K)[row_item]
            target = ev | ans
            docs = []
            for k in range(a.K):
                d = in_context_lp(lm_model, x, left_pack(retr.windows(ids[:, k], a.L)), 1, bs=a.doc_bs, device=dev)
                d[~target] = np.nan
                docs.append(d)
            docs_by_task[name] = docs
        retr.release()
        del retr
        torch.cuda.empty_cache()
        if a.streaming:
            from .ann import StreamingPQStore
            assert reader is None, "the reader needs full-precision keys"
            store = StreamingPQStore(model, [load_corpus(os.path.join(RT, f)) for f in KNN_CORPORA[sname]],
                                     a.knn_store_tokens, a.ivfpq_lists, a.pq_m, dev=dev)
            store.search.set_nprobe(a.nprobe)
            ivf = store.search
            store.search = lambda h, k: ivf(h.half() @ store.proj, k)
        elif reader is not None:
            from .rt_nsr import NeighborStore
            ns = NeighborStore(model, store_windows(corpus, a.knn_store_tokens), dev, host=a.host_store)
            store = ns.store
        else:
            store = TokenStore(model, store_windows(corpus, a.knn_store_tokens), dev=dev, host=a.host_store)
        for name, (items, x, ev, ans, char_len, row_item, contam) in data.items():
            target = ev | ans
            lp, ent, mx, h = lm_pass(lm_model, x, bs=a.bs, device=dev)
            if lm_model is not model:
                del h
                h = lm_pass(model, x, bs=a.bs, device=dev)[3]
            lm = lp.cpu().numpy().astype(np.float64)
            lm[~target] = np.nan
            flat = torch.as_tensor(target.reshape(-1), device=dev)
            y = torch.as_tensor(x[:, 1:].reshape(-1), device=dev)[flat]
            dist, idx = store.search(h[flat], a.knn_k)
            pk_v, _, nb_feat = knn_probs(store.vals, dist, idx.to(dev), y, temps)
            nb = store.vals[idx.to(store.vals.device)].to(dev).long()
            if store.vals.dtype == torch.int16:
                nb &= 0xFFFF
            hit = np.full(target.shape, np.nan)
            hit[target] = (nb == y[:, None]).any(1).float().cpu().numpy()
            pk = np.full((len(temps), *target.shape), np.nan)
            pk[:, target] = pk_v.cpu().numpy()
            feat = np.zeros((*target.shape, 5))
            lm_feat = torch.stack([ent.reshape(-1), mx.reshape(-1)], 1)
            feat[target] = torch.cat([lm_feat[flat], nb_feat], 1).cpu().numpy()
            del dist, idx, nb
            kh = [interp(lm, pk[temps.index(a.bma_temp)], lam) for lam in a.bma_lams]
            adaptive = apply_adaptive(lm, pk[temps.index(tuned["temp"])], feat, ad)
            docs = docs_by_task[name]
            hyps = [lm] + docs + kh + [adaptive]
            prior = all_prior(len(docs), len(kh), t["bma_all_w_adaptive"]) if docs else \
                np.log(np.r_[0.5 * (1 - t["bma_all_w_adaptive"]), np.full(len(kh), 0.5 * (1 - t["bma_all_w_adaptive"]) / len(kh)),
                             t["bma_all_w_adaptive"]])
            arms = {"none": lm, "knn_fixed": interp(lm, pk[temps.index(tuned["temp"])], tuned["lambda"]),
                    "knn_adaptive": adaptive, "bma_knn": online_mixture_logprobs([lm] + kh),
                    "bma_all": fixed_share_logprobs(hyps, a.alpha, prior),
                    "bma_all_task": task_stream(hyps, ev, row_item, a.alpha, prior)}
            if docs:
                arms["ralm_top1"] = docs[0]
                arms["bma_docs"] = fixed_share_logprobs([lm] + docs, a.alpha,
                                                        group_prior(len(docs), 0, w_none=0.5, w_docs=0.5))
            if reader is not None:
                from .rt_nsr import reader_lps
                nsr, g = reader_lps(reader, model, ns, x, 1, a.knn_k, bs=16, dev=dev)
                nsr = nsr.astype(np.float64)
                nsr[~target] = np.nan
                arms["nsr"] = nsr
                p2 = np.concatenate([prior + np.log(0.5), [np.log(0.5)]])
                arms["bma_all+nsr"] = fixed_share_logprobs(hyps + [nsr], a.alpha, p2)
                arms["bma_all+nsr_task"] = task_stream(hyps + [nsr], ev, row_item, a.alpha, p2)
            if name.endswith("@dev"):
                dev_fit[name[:-4]] = (hyps, {k: arms[k] for k in SELECT if k in arms}, ans, items, char_len)
                print(sname, name, "kept for fitting", flush=True)
                continue
            if name in dev_fit:
                dh, darms, dans, ditems, dchar = dev_fit.pop(name)
                logw = fit_weights(dh, dans, ditems, dchar, name in NORM, prior)
                arms["bma_fit"] = np.logaddexp.reduce(logw[:, None, None] + np.stack(hyps), axis=0)
                m = "acc_norm" if name in NORM else "acc"
                dev_acc = {k: mc_acc(v, dans, ditems, dchar, m) for k, v in darms.items()}
                pick = max(dev_acc, key=dev_acc.get)
                arms["select_dev"] = arms[pick]
                res.setdefault("fit", {}).setdefault(name, {})[sname] = {
                    "weights": np.exp(logw).round(4).tolist(), "dev_acc": dev_acc, "selected": pick}
            gold_rows = np.r_[0, np.cumsum([len(it["ids"]) for it in items])[:-1]] + np.array([it["gold"] for it in items])
            copy = np.array([np.nanmean(np.where(ans[r], hit[r], np.nan)) for r in gold_rows])
            out, per_item = summarize(name, arms, ans, items, char_len, contam, copy, a.n_boot)
            saved.update({f"{name}__{sname}__{k}": v.astype(np.float32) for k, v in per_item.items()})
            saved[f"{name}__{sname}__copy"] = copy.astype(np.float32)
            saved[f"{name}__contamination"] = contam.astype(np.float32)
            res["tasks"][name][sname] = out
            print(sname, name, json.dumps({k: round(v, 4) for k, v in out["score"].items()}), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
        del store
        if reader is not None:
            del ns
        torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez(a.out.replace(".json", "_items.npz"), **saved)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["contam"]:
        precompute_contamination(TASKS, 2000, 0, os.path.join(RT, "fineweb_train_2B.npz"))
    else:
        main()
