---
license: mit
tags:
  - language-modeling
  - retrieval
  - checkpoints
---

# retrieval-as-gradient-step-ckpts

Fine-tuned checkpoints, gradient-memory stores, and numeric result dumps for
*Retrieval as a Local Gradient Step for Language Models*. The accompanying
paper was submitted to ACL ARR.

Our training and evaluation code is MIT licensed. The stored weights are
derived from upstream open-weight models and keep those upstream licenses:

| Base model | Identifier | Upstream license |
|---|---|---|
| Qwen3-1.7B-Base | `Qwen/Qwen3-1.7B-Base` | Apache-2.0 |
| Qwen3-0.6B / 4B / 8B | `Qwen/Qwen3-*-Base` | Apache-2.0 |
| GPT-2 Large | `openai-community/gpt2-large` | Modified MIT |

GPT-2 Large replication dumps are under `gpt2_large/`.

This repository does not include raw News-2026-09 text, raw QA benchmark
text, Slurm logs, or generation dumps that contain benchmark questions or
model responses.

## Code and token-id data

- Code: https://github.com/HKBU-KnowComp/retrieval-as-gradient-step
- Token-id data: https://huggingface.co/datasets/HKBU-KnowComp/retrieval-as-gradient-step-data
