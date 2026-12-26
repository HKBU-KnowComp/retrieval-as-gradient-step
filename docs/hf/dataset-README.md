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

# retrieval-as-gradient-step-data

Token-id corpora, MiniLM embeddings, and News-2026-09 article-id lists for
*Retrieval as a Local Gradient Step for Language Models*. The accompanying
paper was submitted to ACL ARR.

Our packaging of these files is released under the MIT license. The files
contain integer token ids, document offsets, embedding vectors, and article
identifiers. They do not contain raw News-2026-09 article text or raw
question-answer benchmark text.

## Contents

- `rt/`: GPT-2 token-id corpora and MiniLM embeddings
- `rt_qwen3/`: Qwen3 token-id corpora and MiniLM embeddings
- `rt_qwen3/news2026_20M.npz`, `news2026_val.npz`: News-2026-09 token ids
- `rt_qwen3/news2026_20M_article_ids.json`: ContinuousBench `article_idx` values
- synthetic CFG `.npz` files used by the earlier scaling runs
- `tasks/*contam13*.npy`: 13-gram decontamination index masks

## Upstream sources and licenses

| Source | Identifier | License |
|---|---|---|
| News-2026-09 | `ContinuousBench/News-2026-09` | Apache-2.0 |
| Wikipedia | `wikimedia/wikipedia` `20231101.en` | CC BY-SA 3.0, GFDL |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | ODC-By |
| CodeParrot | `codeparrot/codeparrot-clean` | Source repository licenses |
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 |

News-2026-09 token ids can be decoded with the public Qwen3 or GPT-2
tokenizer. Redistribution of the original article text is left to the
upstream ContinuousBench release.

## Code

https://github.com/HKBU-KnowComp/retrieval-as-gradient-step
