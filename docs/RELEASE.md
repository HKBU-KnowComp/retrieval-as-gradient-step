# Release checklist

Public code, data, and artifact descriptions must not name a submission venue
or claim that the accompanying paper was submitted, accepted, published, or
camera-ready.

## Destinations

| Host | Name | Status target |
|---|---|---|
| GitHub | `HKBU-KnowComp/retrieval-as-gradient-step` | Public code release |
| Hugging Face dataset | `HKBU-KnowComp/retrieval-as-gradient-step-data` | Token-id corpora and embeddings |
| Hugging Face artifacts | `HKBU-KnowComp/retrieval-as-gradient-step-ckpts` | Checkpoints and GM stores |

## GitHub contents

Include code, configs, tests, analysis scripts, small tracked result JSON,
README, and the MIT `LICENSE`.

Do not include:

- `paper/` source or PDF
- `/home/comp/...` local paths
- tokens, `.env`, or cluster credentials

Exact file list and SHA-256 values: `docs/manifests/github-code.tsv`.

## Hugging Face dataset contents

Include token-id corpora, MiniLM embeddings, article-id lists, synthetic CFG
`.npz` files, and 13-gram decontamination masks.

Do not include:

- raw News-2026-09 article text
- `data/rt/bench.json` raw LAMBADA / HellaSwag / ARC-Easy text
- `data/post/*.jsonl` raw GSM8K / IFEval / SFT text
- `data/tasks/*.json` raw QA text

Exact file list: `docs/manifests/hf-dataset.tsv`.
Withheld files: `docs/manifests/private-dataset.tsv`.

## Hugging Face checkpoint contents

Upload the key artifacts for the main reported results: `qwen3_1.7B_base`,
the Qwen3-0.6B / 4B / 8B gradient-memory stores, `gpt2_large`, and the model
card. Copy GPT-2 Large dumps from the sibling `npscale-paper/runs/gpt2_large`
directory into `gpt2_large/` in the artifact repo. Those dumps are part of
the reported GPT-2 Large replication. Do not upload the larger ablation
checkpoints or the full staged tree unless separately requested.

Do not include:

- `runs/slurm/` logs
- GSM8K / IFEval generation JSONL
- `runs/compression_pilot/math_store_qa.jsonl`

Exact file list: `docs/manifests/hf-ckpts.tsv`.
Withheld files: `docs/manifests/private-ckpts.tsv`.

## Licenses

- Our code: MIT. Copyright holder line is "The authors" because the paper
  author block lists several institutions and does not name a single holder.
- Qwen3 and MiniLM: Apache-2.0
- GPT-2 Large: modified MIT
- News-2026-09: Apache-2.0 on the dataset card; raw article text is still
  withheld
- FineWeb-Edu: ODC-By
- Wikipedia: CC BY-SA 3.0 and GFDL
- SciQ: CC BY-NC 3.0
- Tulu-3 SFT: ODC-By, with non-commercial subsets

## GPT-2 Large dumps

The reported GPT-2 Large replication files currently live in the sibling
checkout `npscale-paper/runs/gpt2_large` (about 165 MB). They should be
copied into the checkpoint bundle as `gpt2_large/`. A path, size, and
SHA-256 manifest is enough to verify the copy.
