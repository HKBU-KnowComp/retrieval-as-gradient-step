---
license: mit
tags:
  - language-modeling
  - retrieval
  - checkpoints
---

# Key checkpoints for Retrieval as a Local Gradient Step

This repository holds the key artifacts for the main results of *Retrieval as a Local Gradient Step for Language Models*.

The main method keeps the base model frozen. Most of the stored files are gradient-memory stores, retrieval stores, and evaluation dumps. The repository also includes the saved full continued-pretraining News weights and two LoRA adapters. Frozen base models are not stored here.

Our training and evaluation code is MIT licensed. The stored weights come from upstream open-weight models and keep those upstream licenses.

| Base model | Identifier | Upstream license |
|---|---|---|
| Qwen3-1.7B-Base | `Qwen/Qwen3-1.7B-Base` | Apache-2.0 |
| Qwen3-0.6B / 4B / 8B | `Qwen/Qwen3-*-Base` | Apache-2.0 |
| GPT-2 Large | `openai-community/gpt2-large` | Modified MIT |

## What is included

`qwen3_1.7B_base/` has the main News-2026 stores, evaluation dumps, two LoRA adapters, and the saved full continued-pretraining News weights.

`qwen3_0.6B_base/`, `qwen3_4B_base/`, `qwen3_8B_base/`, and `qwen3_8B_fp32/` have the size-scaling gradient-memory stores.

`gpt2_large/` has the GPT-2 Large replication dumps.

## How to use it

Download the files into the code repository as `runs/`:

```bash
hf download HKBU-KnowComp/retrieval-as-gradient-step-ckpts --local-dir runs
```

This repository does not include the larger ablation checkpoints, older GPT-2 scaling weights, or synthetic CFG runs. It also does not include raw News-2026-09 text, raw question-answer text, Slurm logs, or generation dumps that contain benchmark questions or model responses.

Code: https://github.com/HKBU-KnowComp/retrieval-as-gradient-step

Token-id data: https://huggingface.co/datasets/HKBU-KnowComp/retrieval-as-gradient-step-data
