"""Recover the ContinuousBench article_idx of every document in data/rt_qwen3/news2026_20M.npz.

prepare_news2026.build_split keeps the first `docs` training articles passing the same filters
(English, dated 2026, >=200 chars), in streaming order, so replaying the filters recovers the ids.

    PYTHONIOENCODING=utf-8 python -m npscale.news2026_store_ids
"""
import json
import os

from .realtext import RT


def main():
    from datasets import load_dataset
    meta = json.load(open(os.path.join(RT, "news2026_20M.json")))
    n_docs = int(meta["docs"])
    ds = load_dataset("ContinuousBench/News-2026-09", "corpus_small", split="train", streaming=True)
    ids = []
    for ex in ds:
        if ex.get("language") != "en":
            continue
        date_s = str(ex.get("date", ""))[:10]
        if not date_s or date_s < "2026-01-01":
            continue
        if len((ex.get("text") or "").strip()) < 200:
            continue
        ids.append(int(ex["article_idx"]))
        if len(ids) >= n_docs:
            break
    out = os.path.join(RT, "news2026_20M_article_ids.json")
    json.dump({"n_docs": n_docs, "article_idx": ids}, open(out, "w"))
    print(f"wrote {out}: {len(ids)} ids (expected {n_docs})", flush=True)


if __name__ == "__main__":
    main()
