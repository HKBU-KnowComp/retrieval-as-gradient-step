"""Prepare genuinely post-cutoff September 2026 English news corpora (ContinuousBench/News-2026-09)
for Qwen3-1.7B-Base (released April 2025):

  - data/rt_qwen3/news2026_20M.npz  (20M tokens from official train split)
  - data/rt_qwen3/news2026_val.npz  (~5M tokens from official val split, strictly disjoint)

Run with:
  HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 NPSCALE_TOKENIZER=qwen3 python -m npscale.prepare_news2026
"""
import argparse
import json
import os
import time

import numpy as np

from .disk_guard import check_disk
from .realtext import RT, SP, TOKEN_DTYPE, VOCAB, Corpus, save_corpus
from .tok import BACKEND, encode_batch


def write_corpus(docs, path):
    seqs = [np.concatenate([[SP["bos"]], d, [SP["eos"]]]).astype(TOKEN_DTYPE) for d in docs]
    lens = [len(s) for s in seqs]
    c = Corpus(np.concatenate(seqs), np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
               np.zeros(len(seqs), np.int32), VOCAB)
    check_disk(c.tokens.nbytes)
    save_corpus(c, path)
    print(f"wrote {path}: {len(docs)} docs, {len(c.tokens):,} tokens", flush=True)


def build_split(split_name, out_path, target_tokens, max_docs=0):
    from datasets import load_dataset
    if os.path.exists(out_path):
        print(f"already exists: {out_path}", flush=True)
        return
    ds = load_dataset("ContinuousBench/News-2026-09", "corpus_small", split=split_name, streaming=True)
    docs, total, buf, dates = [], 0, [], []
    t0 = time.time()
    for ex in ds:
        if ex.get("language") != "en":
            continue
        date_s = str(ex.get("date", ""))[:10]
        if not date_s or date_s < "2026-01-01":
            continue
        txt = (ex.get("text") or "").strip()
        title = (ex.get("title") or "").strip()
        if len(txt) < 200:
            continue
        if title and not txt.startswith(title[:40]):
            txt = title + "\n" + txt
        buf.append(txt)
        dates.append(date_s)
        if len(buf) < 512:
            continue
        for ids in encode_batch(buf):
            docs.append(np.asarray(ids, dtype=TOKEN_DTYPE))
            total += len(ids) + 2
            if total >= target_tokens or (max_docs and len(docs) >= max_docs):
                break
        buf = []
        print(f"{split_name}: {total / 1e6:.2f}M tokens, {len(docs)} docs, {time.time() - t0:.0f}s", flush=True)
        if total >= target_tokens or (max_docs and len(docs) >= max_docs):
            break
    if buf and total < target_tokens:
        for ids in encode_batch(buf):
            docs.append(np.asarray(ids, dtype=TOKEN_DTYPE))
            total += len(ids) + 2
            if total >= target_tokens:
                break
    write_corpus(docs, out_path)
    meta_path = out_path.replace(".npz", ".json")
    json.dump({
        "dataset": "ContinuousBench/News-2026-09",
        "config": "corpus_small",
        "split": split_name,
        "docs": len(docs),
        "tokens": total,
        "min_date": min(dates) if dates else "",
        "max_date": max(dates) if dates else "",
    }, open(meta_path, "w"), indent=1)


def main():
    if BACKEND not in ("qwen3", "gpt2"):
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3 or gpt2")
    p = argparse.ArgumentParser()
    p.add_argument("--train_tokens", type=float, default=20_000_000)
    p.add_argument("--val_tokens", type=float, default=5_000_000)
    a = p.parse_args()
    os.makedirs(RT, exist_ok=True)
    build_split("train", os.path.join(RT, "news2026_20M.npz"), int(a.train_tokens))
    build_split("val", os.path.join(RT, "news2026_val.npz"), int(a.val_tokens))


if __name__ == "__main__":
    main()
