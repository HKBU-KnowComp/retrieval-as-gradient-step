# Retrieval as a Local Gradient Step for Language Models

This is the code for *Retrieval as a Local Gradient Step for Language Models*. The paper was submitted to ACL ARR.

The method keeps a frozen language model. It adapts the model with retrieved passages and a gradient-memory store. This repository trains the baselines, builds the stores, runs the evaluations, and rebuilds the paper tables from saved results.

The code is MIT licensed. The token-id corpora are in [HKBU-KnowComp/retrieval-as-gradient-step-data](https://huggingface.co/datasets/HKBU-KnowComp/retrieval-as-gradient-step-data). The key checkpoints and stores for the main results are in [HKBU-KnowComp/retrieval-as-gradient-step-ckpts](https://huggingface.co/HKBU-KnowComp/retrieval-as-gradient-step-ckpts).

Raw News-2026-09 article text and raw question-answer text are not redistributed here. Download those files from the upstream releases.

## Install

The reported experiments used Python 3.11.13.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD
```

CPU FAISS 1.15.1 is the default. The 100M-token retrieval timings used GPU FAISS 1.14.1.

Qwen3 experiments need this tokenizer setting:

```bash
export NPSCALE_TOKENIZER=qwen3
```

The default tokenizer is GPT-2 and reads `data/rt`. Qwen3 reads `data/rt_qwen3`.

## Get the data and checkpoints

Download the token-id corpora and MiniLM embeddings into `data/`:

```bash
hf download HKBU-KnowComp/retrieval-as-gradient-step-data --repo-type dataset --local-dir data
```

The download already uses the `data/rt` and `data/rt_qwen3` layout expected by the code.

Download the key checkpoints and gradient-memory stores into `runs/`:

```bash
hf download HKBU-KnowComp/retrieval-as-gradient-step-ckpts --local-dir runs
```

The frozen base models are public: `Qwen/Qwen3-1.7B-Base`, the other Qwen3 sizes used in the size study, and `openai-community/gpt2-large`.

To rebuild the Qwen3 News-2026-09 token ids from `ContinuousBench/News-2026-09`:

```bash
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 NPSCALE_TOKENIZER=qwen3 \
  python -m npscale.prepare_news2026
PYTHONIOENCODING=utf-8 python -m npscale.news2026_store_ids
```

That writes token ids and document offsets only:

- `data/rt_qwen3/news2026_20M.npz` and `news2026_val.npz`
- `data/rt_qwen3/news2026_20M.json`
- `data/rt_qwen3/news2026_20M_article_ids.json`

FineWeb-Edu, Wikipedia, CodeParrot, MetaMathQA, Tulu-3, PopQA, GSM8K, and IFEval come from their original Hugging Face releases.

## Run the main experiments

Run modules from the repository root.

```bash
NPSCALE_TOKENIZER=qwen3 python -m npscale.grad_memory --help
NPSCALE_TOKENIZER=qwen3 python -m npscale.cpt_baselines lora --help
NPSCALE_TOKENIZER=qwen3 python -m npscale.cost_bench --help
```

`scripts/launch.py` starts the named experiment groups in `scripts/experiments.py`. Cluster jobs use the templates in `slurm/`.

## Rebuild the paper tables

The table scripts read saved result files under `runs/`. They do not retrain models.

The main News-2026 tables and the GPT-2 Large replication table come from `analysis/review_tables.py`. The size-scaling numbers come from `analysis/size_scaling.py`. The other scripts in `analysis/` rebuild the remaining tables and figures.

```bash
python analysis/review_tables.py
python analysis/size_scaling.py
python analysis/efficiency_tables.py
python analysis/news_qa_b4_table.py
```

GPT-2 Large replication files belong in `runs/gpt2_large/`. Set `NPSCALE_GPT2_RUNS` if those files live somewhere else.

## Tests

```bash
python -m pytest tests
```

## Repository layout

`npscale/` holds training, retrieval, gradient memory, continued pretraining, and evaluation. `scripts/` launches experiments. `analysis/` rebuilds tables and figures. `configs/` stores the synthetic grammar configs. `tests/` holds unit tests. `slurm/` holds cluster job templates.

## License

The code is MIT licensed. See `LICENSE`. The CFG configs keep `configs/cfg/LICENSE-PhysicsLM4` under Apache-2.0. Upstream models and datasets keep their own licenses: Qwen3 and MiniLM are Apache-2.0, GPT-2 Large is modified MIT, News-2026-09 is Apache-2.0, FineWeb-Edu is ODC-By, and Wikipedia is CC BY-SA 3.0 and GFDL.
