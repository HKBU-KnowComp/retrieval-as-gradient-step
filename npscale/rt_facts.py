"""Fact cloze on PopQA: does retrieval help the GPT pick the right object of a (subject, relation) fact?

Every PopQA fact becomes a cloze prompt from a per-relation template ("{s} was born in") and C
candidates: the gold object and C - 1 objects of other facts of the same relation (never one of the
gold answer's aliases). Each candidate sequence [bos] prompt " " candidate is scored by every arm; the
prediction is the candidate with the highest summed log-prob over its tokens (``acc``; ``acc_mean``
uses the per-token mean instead). Arms, with the same retrieval as ``rt_baselines``:

    none            the plain GPT
    knn_fixed       kNN-LM, lambda and temperature frozen from an rt_baselines result (FineWeb-tuned)
    knn_adaptive    lambda = sigmoid(w . target-free features), w frozen from the same result
    ralm_top1       the top dense-retrieved document (MiniLM on the prompt) in context
    bma_knn         online averaging over {GPT, kNN-LM at fixed lambdas}
    bma_docs+knn    grouped prior, fixed share 0.01 over {GPT, K documents, kNN}
    bma_docs+knn+adaptive   the same with the adaptive kNN-LM as one more kNN-group hypothesis
    bma_docs+adaptive       fixed share over {adaptive kNN-LM, documents}
    bma_all         every hypothesis, the adaptive kNN-LM's prior weight frozen from the rt_baselines result

Averaging weights are updated on the prompt tokens before the answer, so they are shared by all
candidates of a fact. Results per store (the store-swap comparison is Wikipedia against FineWeb),
overall, per relation and per subject-popularity bucket.

    python -m npscale.rt_facts --run rt_param_r20M --baselines runs/rt_param_r20M/baselines_s20M.json \
        --out runs/rt_param_r20M/facts.json
"""
import argparse
import json
import os

import numpy as np
import torch

from .clusterbma import fixed_share_logprobs, online_mixture_logprobs
from .mixvariants import group_prior
from .realtext import RT, SP, DocIndex, load_corpus, load_rt_model
from .rt_baselines import all_prior, apply_adaptive, interp
from .rt_evidence import in_context_lp, left_pack, paired_ci, store_windows
from .rt_sweep import knn_probs, lm_pass

TEMPLATES = {
    "occupation": "{s}'s occupation is", "place of birth": "{s} was born in", "genre": "The genre of {s} is",
    "father": "The father of {s} is", "mother": "The mother of {s} is", "country": "{s} is located in the country of",
    "producer": "{s} was produced by", "director": "{s} was directed by", "screenwriter": "The screenplay of {s} was written by",
    "composer": "The music of {s} was composed by", "author": "{s} was written by", "capital of": "{s} is the capital of",
    "capital": "The capital of {s} is", "religion": "The religion of {s} is", "sport": "{s} plays the sport of",
    "color": "The color of {s} is",
}
POP_EDGES = (0, 100, 1000, 10000, np.inf)
STORES = {"fineweb": "fineweb_train.npz", "wikipedia": "wiki_store.npz"}


def build_items(n_items, C, seed=0):
    """PopQA facts with C candidates each (gold first), as token ids (GPT-2 ids + 1, the corpus convention)."""
    from datasets import load_dataset
    from .tok import encode as enc
    d = load_dataset("akariasai/PopQA", split="test")
    objs = {}
    for r in d:
        objs.setdefault(r["prop"], set()).add(r["obj"])
    objs = {p: sorted(v) for p, v in objs.items()}
    rng = np.random.default_rng(seed)
    items = []
    for i in rng.permutation(len(d)):
        r = d[int(i)]
        gold = {a.lower() for a in json.loads(r["possible_answers"])} | {r["obj"].lower()}
        pool = [o for o in objs[r["prop"]] if o.lower() not in gold]
        if len(pool) < C - 1:
            continue
        cands = [r["obj"]] + [pool[j] for j in rng.choice(len(pool), C - 1, replace=False)]
        prompt = TEMPLATES[r["prop"]].format(s=r["subj"])
        items.append({"prop": r["prop"], "s_pop": int(r["s_pop"]), "prompt": prompt,
                      "prompt_ids": [SP["bos"]] + enc(prompt),
                      "cand_ids": [enc(" " + c) for c in cands]})
        if len(items) == n_items:
            break
    return items


def sequences(items):
    """(n_items * C, W + 1) right-padded token rows; (n, W) masks of prompt-evidence and answer targets."""
    rows = [it["prompt_ids"] + c for it in items for c in it["cand_ids"]]
    width = max(map(len, rows))
    x = np.full((len(rows), width), SP["pad"], np.int64)
    ev = np.zeros((len(rows), width - 1), bool)
    ans = np.zeros_like(ev)
    k = 0
    for it in items:
        P = len(it["prompt_ids"])
        for c in it["cand_ids"]:
            x[k, :P + len(c)] = it["prompt_ids"] + c
            ev[k, :P - 1] = True
            ans[k, P - 1:P - 1 + len(c)] = True
            k += 1
    return x, ev, ans


@torch.no_grad()
def shared_prefix_lp(model, items, docs, width, bs=16, device="cuda"):
    """``in_context_lp(model, x, left_pack(docs[item_of_row]), 1)`` on the prompt and answer targets of
    ``sequences(items)`` (NaN elsewhere), running each item's [document; prompt] once and sharing its
    key/value cache across the item's C candidates. HFLM masks padding and numbers positions by real
    tokens, so either way every row sees exactly its own document, prompt and candidate."""
    from .realtext import _autocast
    pad, eos = SP["pad"], SP["eos"]
    C = len(items[0]["cand_ids"])
    out = np.full((len(items) * C, width), np.nan, np.float32)
    bb, head = model.backbone, model.hf.lm_head
    for s in range(0, len(items), bs):
        its = items[s:s + bs]
        pre = [list(docs[s + i][docs[s + i] != pad]) + it["prompt_ids"] for i, it in enumerate(its)]
        Lp = max(map(len, pre))
        ids = torch.full((len(its), Lp), eos, dtype=torch.long)
        mask = torch.zeros((len(its), Lp), dtype=torch.long)
        for i, p_ in enumerate(pre):
            ids[i, Lp - len(p_):] = torch.as_tensor(p_)
            mask[i, Lp - len(p_):] = 1
        ids, mask = ids.to(device), mask.to(device)
        with _autocast(device):
            o = bb(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp(min=0), use_cache=True)
        h, past = o.last_hidden_state, o.past_key_values
        cands = [c for it in its for c in it["cand_ids"]]
        m = max(map(len, cands))
        cid = torch.full((len(cands), m), eos, dtype=torch.long)
        cmask = torch.zeros((len(cands), m), dtype=torch.long)
        for r, c in enumerate(cands):
            cid[r, :len(c)] = torch.as_tensor(c)
            cmask[r, :len(c)] = 1
        cid, cmask = cid.to(device), cmask.to(device)
        past.batch_repeat_interleave(C)
        am = torch.cat([mask.repeat_interleave(C, 0), cmask], 1)
        cpos = mask.sum(1).repeat_interleave(C)[:, None] + torch.arange(m, device=device)[None]
        with _autocast(device):
            hc = bb(input_ids=cid, attention_mask=am, position_ids=cpos, past_key_values=past,
                    use_cache=False).last_hidden_state
        del past
        vecs, tgts, spans = [], [], []
        for i, it in enumerate(its):
            P = len(it["prompt_ids"])
            hp = h[i, Lp - P:]
            vecs.append(hp[:-1])
            tgts += it["prompt_ids"][1:]
            for c_i, c in enumerate(it["cand_ids"]):
                vecs += [hp[-1:], hc[i * C + c_i, :len(c) - 1]]
                tgts += c
        V = torch.cat(vecs)
        vdev = V.device
        y = torch.as_tensor(tgts, device=vdev)
        lp = torch.empty(len(V), device=vdev)
        for c0 in range(0, len(V), 512):
            with _autocast(vdev):
                lg = head(V[c0:c0 + 512]).float()
            lp[c0:c0 + 512] = lg.gather(1, y[c0:c0 + 512, None]).squeeze(1) - torch.logsumexp(lg, -1)
        lp = lp.cpu().numpy()
        k = 0
        for i, it in enumerate(its):
            P = len(it["prompt_ids"])
            prompt = lp[k:k + P - 1]
            k += P - 1
            for c_i, c in enumerate(it["cand_ids"]):
                r = (s + i) * C + c_i
                out[r, :P - 1] = prompt
                out[r, P - 1:P - 1 + len(c)] = lp[k:k + len(c)]
                k += len(c)
    return out


def answer_scores(lp, ans, C):
    """(n_items, C) summed and per-token-mean log-prob of every candidate."""
    s = np.where(ans, np.nan_to_num(lp, nan=0.0), 0.0).sum(1)
    return s.reshape(-1, C), (s / ans.sum(1)).reshape(-1, C)


def summarize(scores, items, n_boot):
    """Accuracy and gold-answer NLL per arm: overall, per relation and per popularity bucket."""
    props = np.array([it["prop"] for it in items])
    pop = np.array([it["s_pop"] for it in items])
    acc = {k: (s.argmax(1) == 0).astype(float) for k, (s, _) in scores.items()}
    acc_mean = {k: (m.argmax(1) == 0).astype(float) for k, (_, m) in scores.items()}
    nll = {k: -s[:, 0] for k, (s, _) in scores.items()}

    def block(mask):
        return {"n": int(mask.sum()), "acc": {k: float(v[mask].mean()) for k, v in acc.items()},
                "acc_mean": {k: float(v[mask].mean()) for k, v in acc_mean.items()},
                "answer_nll": {k: float(v[mask].mean()) for k, v in nll.items()}}

    out = block(np.ones(len(items), bool))
    out["acc_minus_none"] = {k: paired_ci(v, acc["none"], n_boot) for k, v in acc.items() if k != "none"}
    out["answer_nll_minus_none"] = {k: paired_ci(v, nll["none"], n_boot) for k, v in nll.items() if k != "none"}
    out["per_relation"] = {p: block(props == p) for p in sorted(set(props))}
    out["per_popularity"] = {f"[{lo:g},{hi:g})": block((pop >= lo) & (pop < hi))
                             for lo, hi in zip(POP_EDGES[:-1], POP_EDGES[1:]) if ((pop >= lo) & (pop < hi)).any()}
    return out, acc, nll


def main(argv=None):
    from .realtext import TokenStore
    from .rt_retrieval import DenseEncoder, dense_keys, dense_search
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_param_r20M")
    p.add_argument("--baselines", default="", help="rt_baselines result whose exact-search tuned kNN-LM is frozen")
    p.add_argument("--shared_prefix", action="store_true",
                   help="run each [document; prompt] once for all C candidates (shared_prefix_lp)")
    p.add_argument("--no_knn", action="store_true",
                   help="document arms only (none, ralm_top1, bma_docs); no rt_baselines result needed")
    p.add_argument("--n_items", type=int, default=4000)
    p.add_argument("--C", type=int, default=10)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--stores", nargs="+", choices=list(STORES), default=list(STORES))
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--host_store", action="store_true")
    p.add_argument("--knn_k", type=int, default=32)
    p.add_argument("--bma_lams", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.9])
    p.add_argument("--bma_temp", type=float, default=0.3)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--doc_bs", type=int, default=32, help="batch of [document; candidate] rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    if not a.no_knn:
        t = json.load(open(a.baselines))["methods"]["exact"]["tuned"]
        tuned = t["knn_fixed"]
        ad = tuple(np.array(t[k]) for k in ("knn_adaptive_weights", "knn_adaptive_mu", "knn_adaptive_sd"))
        temps = sorted({tuned["temp"], a.bma_temp})
    else:
        tuned = None
    items = build_items(a.n_items, a.C, a.seed)
    x, ev, ans = sequences(items)
    target = ev | ans
    model = load_rt_model(a.run, dev)
    lp, ent, mx, h = lm_pass(model, x, bs=a.bs, device=dev)
    lm_feat = torch.stack([ent.reshape(-1), mx.reshape(-1)], 1)
    lm = lp.cpu().numpy().astype(np.float64)
    lm[~target] = np.nan
    flat = torch.as_tensor(target.reshape(-1), device=dev)
    y = torch.as_tensor(x[:, 1:].reshape(-1), device=dev)[flat]
    encoder = DenseEncoder(dev)
    q_docs = encoder([it["prompt"] for it in items], keep_end=True)
    item_of_row = np.repeat(np.arange(len(items)), a.C)
    res = {"run": a.run, "config": vars(a), "knn_fixed": tuned, "n_items": len(items),
           "chance": 1.0 / a.C, "stores": {}}
    per_store = {}
    for sname in a.stores:
        corpus = load_corpus(os.path.join(RT, STORES[sname]))
        index = DocIndex(corpus, value_len=a.L, dim=256, device=dev)
        dk = dense_keys(index, encoder, os.path.join(RT, f"dense_minilm_{STORES[sname].replace('.npz', '')}.npy"))
        ids_item = dense_search(dk, q_docs, a.K)
        ids = ids_item[item_of_row]
        docs = []
        for k in range(a.K):
            if a.shared_prefix:
                d = shared_prefix_lp(model, items, index._windows(ids_item[:, k], a.L), x.shape[1] - 1,
                                     bs=a.doc_bs, device=dev)
            else:
                d = in_context_lp(model, x, left_pack(index._windows(ids[:, k], a.L)), 1, bs=a.doc_bs, device=dev)
            d[~target] = np.nan
            docs.append(d)
        del dk
        index.release()
        del index
        torch.cuda.empty_cache()
        if a.no_knn:
            arms = {"none": lm, "ralm_top1": docs[0],
                    "bma_docs": fixed_share_logprobs([lm] + docs, 0.01, group_prior(len(docs), 0, 0.5, 0.5, 0.0))}
            scores = {k: answer_scores(v, ans, a.C) for k, v in arms.items()}
            res["stores"][sname], acc, nll = summarize(scores, items, a.n_boot)
            per_store[sname] = (acc, nll)
            print(sname, json.dumps({k: res["stores"][sname][k] for k in ("acc", "answer_nll")}), flush=True)
            continue
        store = TokenStore(model, store_windows(corpus, a.knn_store_tokens), dev=dev, host=a.host_store)
        dist, idx = store.search(h[flat], a.knn_k)
        pk_v, _, nb_feat = knn_probs(store.vals, dist, idx.to(dev), y, temps)
        pk = np.full((len(temps), *target.shape), np.nan)
        pk[:, target] = pk_v.cpu().numpy()
        feat = np.zeros((*target.shape, 5))
        feat[target] = torch.cat([lm_feat[flat], nb_feat], 1).cpu().numpy()
        del store, dist, idx
        torch.cuda.empty_cache()
        kh = [interp(lm, pk[temps.index(a.bma_temp)], lam) for lam in a.bma_lams]
        adaptive = apply_adaptive(lm, pk[temps.index(tuned["temp"])], feat, ad)
        arms = {"none": lm, "knn_fixed": interp(lm, pk[temps.index(tuned["temp"])], tuned["lambda"]),
                "knn_adaptive": adaptive, "ralm_top1": docs[0], "bma_knn": online_mixture_logprobs([lm] + kh),
                "bma_docs+knn": fixed_share_logprobs([lm] + docs + kh, 0.01, group_prior(len(docs), len(kh))),
                "bma_docs+knn+adaptive": fixed_share_logprobs([lm] + docs + kh + [adaptive], 0.01,
                                                              group_prior(len(docs), len(kh) + 1)),
                "bma_docs+adaptive": fixed_share_logprobs([adaptive] + docs, 0.01,
                                                          group_prior(len(docs), 0, w_none=0.5, w_docs=0.5)),
                "bma_all": fixed_share_logprobs([lm] + docs + kh + [adaptive], 0.01,
                                                all_prior(len(docs), len(kh), t["bma_all_w_adaptive"]))}
        scores = {k: answer_scores(v, ans, a.C) for k, v in arms.items()}
        res["stores"][sname], acc, nll = summarize(scores, items, a.n_boot)
        per_store[sname] = (acc, nll)
        print(sname, json.dumps({k: res["stores"][sname][k] for k in ("acc", "answer_nll")}), flush=True)
    if {"wikipedia", "fineweb"} <= set(per_store):
        (aw, nw), (af, nf) = per_store["wikipedia"], per_store["fineweb"]
        res["store_swap"] = {k: {"acc": paired_ci(aw[k], af[k], a.n_boot), "answer_nll": paired_ci(nw[k], nf[k], a.n_boot)}
                             for k in aw if k != "none"}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
