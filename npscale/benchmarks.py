"""Zero-shot LAMBADA / HellaSwag / ARC-Easy for the real-text models (lm-eval-harness style prompts).

Retrieval for CCA models is the usual block-causal one, so prompts shorter than one chunk get no
neighbors (block 0 never retrieves); `frac_with_retrieval` reports how many items were affected.
"""
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

from .datastore import retrieve_for_batch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data", "rt", "bench.json")


def _hs_pre(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def download():
    from datasets import load_dataset
    out = {"lambada": [], "hellaswag": [], "arc_easy": []}
    for ex in load_dataset("EleutherAI/lambada_openai", "en", split="test"):
        ctx, word = ex["text"].rsplit(" ", 1)
        out["lambada"].append({"ctx": ctx, "choices": [" " + word], "label": 0})
    for ex in load_dataset("Rowan/hellaswag", split="validation"):
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out["hellaswag"].append({"ctx": _hs_pre(ex["activity_label"] + ": " + ctx),
                                 "choices": [" " + _hs_pre(e) for e in ex["endings"]], "label": int(ex["label"])})
    for ex in load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"):
        labels = ex["choices"]["label"]
        out["arc_easy"].append({"ctx": "Question: " + ex["question"] + "\nAnswer:",
                                "choices": [" " + t for t in ex["choices"]["text"]],
                                "label": labels.index(ex["answerKey"])})
    json.dump(out, open(BENCH, "w"))
    print({k: len(v) for k, v in out.items()})


@torch.no_grad()
def score_pairs(model, pairs, index, k, dev, bs=16, max_len=512):
    """pairs: list of (ctx_ids, cont_ids). Returns (sum logprob of cont, all-greedy flag, had_retrieval)."""
    from .realtext import SP
    pad = SP["pad"]
    lp, greedy, had = [], [], []
    for s in range(0, len(pairs), bs):
        rows, spans = [], []
        for c, t in pairs[s:s + bs]:
            seq = ([SP["bos"]] + c + t)[-(max_len + 1):]
            rows.append(seq)
            spans.append((len(seq) - len(t), len(seq)))
        T = max(len(r) for r in rows)
        x = torch.full((len(rows), T), pad, dtype=torch.long)
        for i, r in enumerate(rows):
            x[i, :len(r)] = torch.as_tensor(r)
        x = x.to(dev)
        inp = x[:, :-1]
        neigh = None
        if index is not None and model.cfg.cca_layers:
            neigh, cids = retrieve_for_batch(index, inp, k, "L0", model.cfg.chunk)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(inp, neighbors=neigh).float()
        logp = F.log_softmax(lg, -1)
        for i, (a, b) in enumerate(spans):
            tgt = x[i, a:b]
            l = logp[i, a - 1:b - 1]
            lp.append(l.gather(-1, tgt[:, None]).sum().item())
            greedy.append(bool((l.argmax(-1) == tgt).all()))
            if neigh is not None:
                blk = (b - 2) // model.cfg.chunk
                had.append(bool((cids[i, blk] >= 0).any()))
            else:
                had.append(False)
    return lp, greedy, had


def run_benchmarks(model, index, k, dev, limit=None):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    tok = lambda s: [t + 1 for t in enc.encode_ordinary(s)]
    data = json.load(open(BENCH))
    res = {}
    for name, items in data.items():
        items = items[:limit] if limit else items
        pairs, owner = [], []
        for j, it in enumerate(items):
            c = tok(it["ctx"])
            for ch in it["choices"]:
                pairs.append((c, tok(ch)))
                owner.append(j)
        lp, greedy, had = score_pairs(model, pairs, index, k, dev)
        if name == "lambada":
            res["lambada_acc"] = float(np.mean(greedy))
            n_tok = sum(len(p[1]) for p in pairs)
            res["lambada_ppl"] = float(np.exp(-np.sum(lp) / n_tok))
        else:
            acc, accn, p = [], [], 0
            for it in items:
                n = len(it["choices"])
                l = np.array(lp[p:p + n])
                ln = l / np.array([len(c) for c in it["choices"]])
                acc.append(int(l.argmax() == it["label"]))
                accn.append(int(ln.argmax() == it["label"]))
                p += n
            res[f"{name}_acc"] = float(np.mean(acc))
            res[f"{name}_acc_norm"] = float(np.mean(accn))
        res[f"{name}_frac_with_retrieval"] = float(np.mean(had))
    return res


if __name__ == "__main__":
    import sys
    download()
    sys.stdout.flush()
    os._exit(0)
