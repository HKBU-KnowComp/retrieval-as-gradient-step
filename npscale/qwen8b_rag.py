"""Qwen3-8B-Base (exact fp32, 2 GPUs) with the same 20M News-2026 passages: concat-8 RAG, 16 separate
documents, and fixed-share MoRS over base + passages, on the News-2026 / FineWeb / Code test halves.

Every sequence is scored at batch size 1 with no padding and no leading <|endoftext|> (Qwen3-Base has
no BOS; a leading 151643 is an attention-sink artifact on 8B), so the scored targets are exactly the
193 positions 64..256 used by qwen8b_anchor.py and every smaller model.

    NPSCALE_TOKENIZER=qwen3 NPSCALE_NO_AMP=1 python -u -m npscale.qwen8b_rag --docs 0 16 --concat 8
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .clusterbma import fixed_share_logprobs
from .mixvariants import group_prior
from .mors_equal_flop import dense_scores, wnll
from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q, paired_ci
from .tok import SP

OUT_DIR = os.path.join("runs", "qwen3_8B_fp32")
EVALS = ("news2026_val", "fineweb_val", "code_val")
N_EVAL, Q, PREFIX, K_DOCS = 512, 257, 64, 16
DROP = {SP["pad"], SP["bos"]}


def strip_leading(tokens):
    tokens = np.asarray(tokens, np.int64)
    tokens = tokens[tokens != SP["pad"]]
    i = 0
    while i < len(tokens) and int(tokens[i]) in DROP:
        i += 1
    return tokens[i:]


@torch.no_grad()
def score_row(model, prefix, window, dev):
    """Log-probs of window[2:] given prefix + window[1:-1], placed in a (Q-1) row (NaN before PREFIX)."""
    seq = np.concatenate([strip_leading(prefix), window[1:]]) if prefix is not None else window[1:]
    t = torch.as_tensor(seq[None], device=dev)
    lg = model(t[:, :-1])
    n = len(window) - 2
    lp = -F.cross_entropy(lg[0, -n:].float(), t[0, -n:], reduction="none")
    row = np.full(len(window) - 1, np.nan, np.float32)
    row[1:] = lp.cpu().numpy()
    row[:PREFIX - 1] = np.nan
    return row


def get_splits():
    from .cheap_pilot import get_splits as gs
    return gs()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", type=int, nargs=2, default=[0, K_DOCS], help="doc rank range [lo, hi)")
    p.add_argument("--concat", type=int, nargs="*", default=[8])
    p.add_argument("--tag", default="rag")
    a = p.parse_args()
    dev = "cuda"
    os.makedirs(OUT_DIR, exist_ok=True)
    tune, test, clean = get_splits()
    rows = np.asarray(test)

    from .rt_retrieval import DenseEncoder, DocRetriever
    encoder = DenseEncoder(dev)
    retriever = DocRetriever("news2026_20M.npz", encoder, 256, 0, dev)
    cache = {"news2026_20M.npz": (encoder, retriever)}
    xs = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0] for e in EVALS}
    ids, wins = {}, None
    for e in EVALS:
        ids[e], _, wins = dense_scores("news2026_20M.npz", xs[e], K_DOCS, dev, cache)
    doc_tok = {e: wins(ids[e][rows].reshape(-1), 256).reshape(len(rows), K_DOCS, 256) for e in EVALS}
    retriever.release()
    del encoder, retriever, cache
    torch.cuda.empty_cache()

    model = load_rt_model("qwen3_8B_fp32", dev).eval()
    t0 = time.time()
    out_path = os.path.join(OUT_DIR, f"{a.tag}_lps.npz")
    saved = dict(np.load(out_path)) if os.path.exists(out_path) else {}
    for e in EVALS:
        for k in a.concat:
            key = f"{e}__concat{k}"
            if key in saved:
                continue
            arr = np.full((N_EVAL, Q - 1), np.nan, np.float32)
            for j, r in enumerate(rows):
                pre = np.concatenate([strip_leading(d) for d in doc_tok[e][j, :k]])
                arr[r] = score_row(model, pre, xs[e][r], dev)
            saved[key] = arr
            np.savez(out_path, **saved)
            print(f"8B {e} concat{k} done ({time.time() - t0:.0f}s)", flush=True)
        for d in range(*a.docs):
            key = f"{e}__doc{d}"
            if key in saved:
                continue
            arr = np.full((N_EVAL, Q - 1), np.nan, np.float32)
            for j, r in enumerate(rows):
                arr[r] = score_row(model, doc_tok[e][j, d], xs[e][r], dev)
            saved[key] = arr
            np.savez(out_path, **saved)
            print(f"8B {e} doc{d} done ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {out_path} in {time.time() - t0:.0f}s", flush=True)


def report(paths=None):
    """Combine base anchor + RAG branches (possibly from several jobs) into NLL rows."""
    tune, test, clean = get_splits()
    base = np.load(os.path.join(OUT_DIR, "base_anchor_lps.npz"))
    z = {}
    for fn in sorted(os.listdir(OUT_DIR)):
        if fn.startswith("rag") and fn.endswith("_lps.npz"):
            z.update(dict(np.load(os.path.join(OUT_DIR, fn))))
    res = {}
    for e in EVALS:
        b = base[f"{e}__base"]
        arms = {"base": b}
        for k in (4, 8, 16):
            if f"{e}__concat{k}" in z:
                arms[f"concat{k}"] = z[f"{e}__concat{k}"]
                arms[f"mors_concat{k}"] = fixed_share_logprobs([b, z[f"{e}__concat{k}"]], 0.01, np.log([0.5, 0.5]))
        docs = [z[f"{e}__doc{d}"] for d in range(K_DOCS) if f"{e}__doc{d}" in z]
        if len(docs) == K_DOCS:
            arms["mors_docs16"] = fixed_share_logprobs([b] + docs, 0.01, group_prior(K_DOCS, 0, 0.5, 0.5, 0.0))
        res[e] = {}
        for name, lp in arms.items():
            r = {"nll": float(wnll(lp, test).mean())}
            if name != "base":
                r.update(paired_ci(wnll(lp, test), wnll(b, test)))
            if e == "news2026_val":
                r["clean_nll"] = float(wnll(lp, clean).mean())
            res[e][name] = r
        print(e, {k: round(v["nll"], 4) for k, v in res[e].items()},
              {k: round(v.get("clean_nll", float("nan")), 4) for k, v in res[e].items()} if e == "news2026_val" else "")
    json.dump(res, open(os.path.join(OUT_DIR, "rag_report.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        main()
