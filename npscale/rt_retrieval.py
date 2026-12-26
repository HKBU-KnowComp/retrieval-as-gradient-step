"""How much of the same-document ceiling does each first-stage retriever recover on real text?

The reader is the plain GPT with each retrieved window in context, averaged online with the
no-evidence run (as ``rt_evidence gpt_bma``). Windows come from documents long enough to have
four 256-token chunks after the 513-token query window; averaging over those chunks is the
ceiling. Retrievers, each returning the top K store windows:

    ngram    hashed 2-4-gram cosine with query expansion (the current first stage)
    dense    all-MiniLM-L6-v2 mean-pooled embeddings of the decoded text, cosine
    union    the top K/2 of each

``fixed`` retrieves once from the 64-token prefix; ``refresh`` retrieves again from the first
128 tokens for targets 128-256. NLL is over targets after position 64 throughout.

    python -m npscale.rt_retrieval --out runs/rt_param_r20M/retrieval.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .clusterbma import online_mixture_logprobs
from .realtext import RT, SP, VOCAB, DocIndex, load_corpus, load_rt_model
from .rt_evidence import in_context_lp, left_pack, paired_ci, windows_with_tail

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
HF_CACHE = os.path.expanduser("~/.cache/huggingface/hub")


def decode(windows):
    from .tok import decode_batch
    return decode_batch(np.asarray(windows))


class DenseEncoder:
    def __init__(self, device="cuda", max_len=256):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(ENCODER, cache_dir=HF_CACHE, local_files_only=True)
        self.model = AutoModel.from_pretrained(ENCODER, cache_dir=HF_CACHE, local_files_only=True)
        self.model = self.model.to(device).half().eval()
        self.device, self.max_len = device, max_len

    @torch.no_grad()
    def __call__(self, texts, keep_end=False, bs=512):
        self.tok.truncation_side = "left" if keep_end else "right"
        out = []
        for s in range(0, len(texts), bs):
            b = self.tok(texts[s:s + bs], padding=True, truncation=True, max_length=self.max_len,
                         return_tensors="pt").to(self.device)
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"][..., None].to(h.dtype)
            out.append(F.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=1).half())
        return torch.cat(out)


def dense_keys(index, encoder, cache, bs=8192):
    """Embeddings of every DocIndex key window (first 512 tokens of each window), cached on disk."""
    if os.path.exists(cache):
        return torch.as_tensor(np.load(cache), device=encoder.device)
    keys = []
    for s in range(0, index.n, bs):
        win = index._windows(np.arange(s, min(s + bs, index.n)), index.key_len)
        keys.append(encoder(decode(win)).cpu())
        if s // bs % 20 == 0:
            print(f"dense keys {s}/{index.n}", flush=True)
    keys = torch.cat(keys)
    tmp = f"{cache}.{os.getpid()}.tmp.npy"
    np.save(tmp, keys.numpy())
    os.replace(tmp, cache)
    return keys.to(encoder.device)


class DocRetriever:
    """Dense document retrieval over a store file's DocIndex windows, optionally restricted to the
    windows lying wholly inside the file's first ``max_tokens`` tokens (a smaller document store)."""

    def __init__(self, store_file, encoder, value_len=256, max_tokens=0, device="cuda"):
        self.index = DocIndex(load_corpus(os.path.join(RT, store_file)), value_len=value_len, dim=256,
                              device=device)
        keys = dense_keys(self.index, encoder, os.path.join(RT, f"dense_minilm_{store_file.replace('.npz', '')}.npy"))
        self.sel = None
        if max_tokens:
            end = np.minimum(self.index.start + self.index.key_len, self.index.doc_end)
            self.sel = np.flatnonzero(end <= max_tokens)
            keys = keys[torch.as_tensor(self.sel, device=keys.device)]
        self.keys, self.n_windows = keys, len(keys)
        self.index.release()

    def search(self, q, k):
        ids = dense_search(self.keys, q, k)
        return ids if self.sel is None else self.sel[ids]

    def windows(self, ids, length):
        return self.index._windows(ids, length)

    def release(self):
        self.keys = None


@torch.no_grad()
def dense_search(keys, q, k, chunk=262144):
    best_s = best_i = None
    for s in range(0, len(keys), chunk):
        sc = (q @ keys[s:s + chunk].T).float()
        v, i = sc.topk(min(k, sc.shape[1]), dim=1)
        i += s
        if best_s is not None:
            v, o = torch.cat([best_s, v], 1).topk(k, dim=1)
            i = torch.cat([best_i, i], 1).gather(1, o)
        best_s, best_i = v, i
    return best_i.cpu().numpy()


def union(a, b, k):
    """Top k/2 of each ranking, deduplicated, filled from the remaining ranks of both in turn."""
    out = []
    for ra, rb in zip(a, b):
        seen, row = set(), []
        for c in list(ra[:k // 2]) + list(rb[:k // 2]) + [x for p in zip(ra[k // 2:], rb[k // 2:]) for x in p]:
            if c not in seen:
                seen.add(c)
                row.append(c)
            if len(row) == k:
                break
        out.append(row)
    return np.asarray(out, np.int64)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_param_r20M")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--refresh", type=int, default=128)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    encoder = DenseEncoder(dev)
    res = {"run": a.run, "config": vars(a), "results": {}}
    for name, val, store in [("fineweb", "fineweb_val.npz", "fineweb_train.npz"),
                             ("wikipedia", "wiki_val.npz", "wiki_store.npz")]:
        x, tails = windows_with_tail(load_corpus(os.path.join(RT, val)), a.n, 0, 4, a.L)
        x = x[:, :a.Q]
        index = DocIndex(load_corpus(os.path.join(RT, store)), value_len=a.L, dim=256, device=dev)
        dkeys = dense_keys(index, encoder, os.path.join(RT, f"dense_minilm_{store.replace('.npz', '')}.npy"))
        ids = {}
        for P in (a.prefix, a.refresh):
            ng = np.concatenate([index.search(torch.as_tensor(x[s:s + 32, :P], device=dev), a.K, level="L0",
                                              expansion=4).cpu().numpy() for s in range(0, len(x), 32)])
            de = dense_search(dkeys, encoder(decode(x[:, :P]), keep_end=True), a.K)
            ids[("ngram", P)], ids[("dense", P)], ids[("union", P)] = ng, de, union(ng, de, a.K)
        del dkeys
        base = in_context_lp(model, x, None, a.prefix, device=dev)
        pos = np.arange(base.shape[1])[None]
        late = pos >= a.refresh - 1
        lps = {key: [in_context_lp(model, x, left_pack(index._windows(v[:, k], a.L)), a.prefix, device=dev)
                     for k in range(a.K)] for key, v in ids.items()}
        index.release()
        del index
        torch.cuda.empty_cache()
        same = [in_context_lp(model, x, left_pack(tails[:, j]), a.prefix, device=dev) for j in range(4)]
        arms = {"none": base, "same_doc": online_mixture_logprobs([base] + same)}
        for r in ("ngram", "dense", "union"):
            early = online_mixture_logprobs([base] + lps[(r, a.prefix)])
            arms[f"{r}_top1"] = lps[(r, a.prefix)][0]
            arms[f"{r}_fixed"] = early
            arms[f"{r}_refresh"] = np.where(late, online_mixture_logprobs([base] + lps[(r, a.refresh)]), early)
        nll = {k: -np.nanmean(v, 1) for k, v in arms.items()}
        gap = nll["none"].mean() - nll["same_doc"].mean()
        row = {"n_windows": int(len(x)), "nll": {k: float(v.mean()) for k, v in nll.items()},
               "fraction_of_ceiling": {k: float((nll["none"].mean() - v.mean()) / gap) for k, v in nll.items()},
               "minus_none": {k: paired_ci(v, nll["none"], a.n_boot) for k, v in nll.items() if k != "none"},
               "minus_ngram_fixed": {k: paired_ci(v, nll["ngram_fixed"], a.n_boot)
                                     for k, v in nll.items() if k != "ngram_fixed"}}
        res["results"][name] = row
        print(name, json.dumps(row["nll"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
