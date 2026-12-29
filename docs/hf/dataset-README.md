---
license: mit
task_categories:
  - text-generation
language:
  - en
pretty_name: Retrieval as a Local Gradient Step token-id corpora
tags:
  - token-ids
  - retrieval
  - language-modeling
---

# Token-id corpora for Retrieval as a Local Gradient Step

This dataset holds the token-id corpora, MiniLM embeddings, and News-2026-09 article-id lists used by *Retrieval as a Local Gradient Step for Language Models*.

The files contain integer token ids, document offsets, embedding vectors, and article identifiers. They do not contain raw News-2026-09 article text or raw question-answer text. The files prepared for this release are MIT licensed.

## What is included

`rt/` has the GPT-2 token-id corpora and MiniLM embeddings. `rt_qwen3/` has the Qwen3 token-id corpora and MiniLM embeddings. The News-2026-09 token ids are `rt_qwen3/news2026_20M.npz` and `rt_qwen3/news2026_val.npz`. The matching ContinuousBench article indexes are in `rt_qwen3/news2026_20M_article_ids.json`.

The repository also includes the synthetic CFG `.npz` files from the earlier scaling runs and the 13-gram decontamination masks in `tasks/`.

## How to use it

Download the files into the code repository as `data/`:

```bash
hf download HKBU-KnowComp/retrieval-as-gradient-step-data --repo-type dataset --local-dir data
```

News-2026-09 token ids can be decoded with the public Qwen3 or GPT-2 tokenizer. The original article text remains in the upstream ContinuousBench release.

## Sources and licenses

| Source | Identifier | License |
|---|---|---|
| News-2026-09 | `ContinuousBench/News-2026-09` | Apache-2.0 |
| Wikipedia | `wikimedia/wikipedia` `20231101.en` | CC BY-SA 3.0, GFDL |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | ODC-By |
| CodeParrot | `codeparrot/codeparrot-clean` | Source repository licenses |
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 |

Code: https://github.com/HKBU-KnowComp/retrieval-as-gradient-step
