"""Scores of ``rt_generate`` continuations, per domain and method:

    judge_nll   NLL per token of the continuation given the prompt under an external model
                (Qwen2.5-1.5B, tokenized with its own tokenizer): lower is more plausible text
    mauve       MAUVE (Pillutla et al., 2021) between the generated and the human continuations,
                with gpt2-large features of the continuation text
    rep4        within-continuation share of repeated 4-grams (GPT-2 tokens); human text is the reference
    distinct2   share of distinct 2-grams over all continuations of the method
    copy8       share of the continuation's 8-grams that occur verbatim in the retrieval store
                (copying from the datastore, as opposed to new text)

Judge NLL differences against the plain model come with 95% paired bootstrap intervals over prompts.

    python -m npscale.rt_genmetrics --gen runs/rt2B_r20M_s0/gen.npz --out runs/rt2B_r20M_s0/gen_metrics.json
"""
import argparse
import json
import os

import numpy as np
import torch

from .realtext import RT, SP, ngram_hash, load_corpus
from .rt_evidence import paired_ci, store_windows
from .rt_generate import STORES

JUDGE = "Qwen/Qwen2.5-1.5B"
FEAT = "openai-community/gpt2-large"


def to_text(rows):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    out = []
    for r in rows:
        ids = [int(t) - 1 for t in r if 0 < t <= 50257]
        out.append(enc.decode(ids))
    return out


@torch.no_grad()
def judge_nll(prompts, conts, dev, bs=16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE)
    model = AutoModelForCausalLM.from_pretrained(JUDGE, torch_dtype=torch.float16).to(dev).eval()
    nll = []
    for s in range(0, len(conts), bs):
        rows, starts = [], []
        for p, c in zip(prompts[s:s + bs], conts[s:s + bs]):
            pi, ci = tok(p)["input_ids"], tok(c)["input_ids"]
            rows.append(pi + ci)
            starts.append(len(pi))
        W = max(map(len, rows))
        ids = torch.full((len(rows), W), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            att[i, :len(r)] = 1
        lg = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()
        lp = torch.log_softmax(lg[:, :-1], -1).gather(2, ids[:, 1:, None].to(dev)).squeeze(2).cpu()
        for i, r in enumerate(rows):
            seg = lp[i, starts[i] - 1:len(r) - 1]
            nll.append(float(-seg.mean()) if len(seg) else np.nan)
    del model
    torch.cuda.empty_cache()
    return np.array(nll)


@torch.no_grad()
def features(texts, dev, bs=32):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(FEAT)
    tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(FEAT, torch_dtype=torch.float16).to(dev).eval()
    out = []
    for s in range(0, len(texts), bs):
        b = tok(texts[s:s + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        h = model(**b).last_hidden_state
        last = b["attention_mask"].sum(1) - 1
        out.append(h[torch.arange(len(h)), last].float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out)


def in_sorted(x, sorted_unique):
    i = np.minimum(np.searchsorted(sorted_unique, x), len(sorted_unique) - 1)
    return sorted_unique[i] == x


def rep4(rows):
    out = []
    for r in rows:
        g = [tuple(r[i:i + 4]) for i in range(len(r) - 3)]
        out.append(1 - len(set(g)) / max(1, len(g)))
    return np.array(out)


def distinct2(rows):
    g = [tuple(r[i:i + 2]) for r in rows for i in range(len(r) - 1)]
    return len(set(g)) / max(1, len(g))


def main(argv=None):
    import mauve
    p = argparse.ArgumentParser()
    p.add_argument("--gen", required=True)
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    z = np.load(a.gen)
    res = {"gen": a.gen, "judge": JUDGE, "features": FEAT, "domains": {}}
    for dom in sorted({k.split("__")[0] for k in z.files}):
        prompts = to_text(z[f"{dom}__prompt"])
        methods = ["human"] + [k.split("__")[1] for k in z.files if k.startswith(dom + "__")
                               and k.split("__")[1] not in ("prompt", "human")]
        rows = {m: z[f"{dom}__{m}"] for m in methods}
        texts = {m: to_text(r) for m, r in rows.items()}
        st = store_windows(load_corpus(os.path.join(RT, STORES[dom])), a.knn_store_tokens)
        store_h = np.unique(ngram_hash(st[:, :-1].reshape(-1)))
        nll = {m: judge_nll(prompts, texts[m], dev) for m in methods}
        feats = {m: features(texts[m], dev) for m in methods}
        out = {}
        for m in methods:
            h = [ngram_hash(np.asarray(r, np.int64)) for r in rows[m]]
            copy = float(np.mean([in_sorted(x, store_h).mean() for x in h if len(x)]))
            out[m] = {"judge_nll": float(np.nanmean(nll[m])), "rep4": float(rep4(rows[m]).mean()),
                      "distinct2": distinct2(rows[m]), "copy8": copy}
            if m != "human":
                out[m]["mauve"] = float(mauve.compute_mauve(p_features=feats["human"], q_features=feats[m],
                                                            verbose=False, seed=0).mauve)
            if m not in ("human", "none"):
                out[m]["judge_nll_minus_none"] = paired_ci(nll[m], nll["none"], a.n_boot)
            print(dom, m, json.dumps(out[m]), flush=True)
        res["domains"][dom] = out
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
