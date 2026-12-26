# Retrieval as a Local Gradient Step for Language Models

Code, evaluation scripts, and table-rebuilding commands for the paper
*Retrieval as a Local Gradient Step for Language Models*. The accompanying
paper was submitted to ACL ARR.

Our code is released under the MIT license. Token-id corpora and checkpoints
are hosted separately on Hugging Face.

## Artifacts

| Host | Repository | Contents |
|---|---|---|
| GitHub | [HKBU-KnowComp/retrieval-as-gradient-step](https://github.com/HKBU-KnowComp/retrieval-as-gradient-step) | Code, configs, tests, analysis scripts, small result JSON |
| Hugging Face dataset | [HKBU-KnowComp/retrieval-as-gradient-step-data](https://huggingface.co/datasets/HKBU-KnowComp/retrieval-as-gradient-step-data) | Token-id corpora, MiniLM embeddings, News-2026-09 article-id lists |
| Hugging Face artifacts | [HKBU-KnowComp/retrieval-as-gradient-step-ckpts](https://huggingface.co/HKBU-KnowComp/retrieval-as-gradient-step-ckpts) | Fine-tuned checkpoints and gradient-memory stores |

This repository does not redistribute raw News-2026-09 article text or raw
question-answer benchmark text. Download those items from the upstream
releases listed below.

## Layout

| Path | Role |
|---|---|
| `npscale/` | Training, datastore, retrieval, gradient-memory, CPT, and evaluation modules |
| `scripts/` | Experiment launchers and Slurm queue helpers |
| `configs/` | Synthetic CFG grammar configs |
| `analysis/` | Result aggregation, paper tables, and figures |
| `tests/` | Unit tests for retrieval, kNN, and real-text helpers |
| `slurm/` | Cluster job templates; submit from the repository root |
| `docs/` | Lab notes and artifact manifests |

## Install

Python 3.11.13 is the version used for the reported experiments.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD
```

CPU FAISS 1.15.1 is the default. GPU FAISS 1.14.1 was used for the 100M-token
retrieval timings.

Set the tokenizer backend for the Qwen3 experiments:

```bash
export NPSCALE_TOKENIZER=qwen3
```

The default backend is GPT-2 and reads `data/rt`. Qwen3 reads `data/rt_qwen3`.

## Data

Download the token-id corpora and MiniLM embeddings:

```bash
hf download HKBU-KnowComp/retrieval-as-gradient-step-data --repo-type dataset --local-dir data
```

The archive is laid out so that `data/rt` and `data/rt_qwen3` match the paths
used by the code.

Rebuild the Qwen3 News-2026-09 token-id corpora from the upstream dataset
`ContinuousBench/News-2026-09` (`corpus_small`) if needed:

```bash
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 NPSCALE_TOKENIZER=qwen3 \
  python -m npscale.prepare_news2026
PYTHONIOENCODING=utf-8 python -m npscale.news2026_store_ids
```

That writes token ids and document offsets only:

- `data/rt_qwen3/news2026_20M.npz` and `news2026_val.npz`
- `data/rt_qwen3/news2026_20M.json`
- `data/rt_qwen3/news2026_20M_article_ids.json`

Other corpora and benchmarks come from their upstream Hugging Face releases,
including FineWeb-Edu, Wikipedia, CodeParrot, MetaMathQA, Tulu-3, PopQA,
GSM8K, and IFEval.

Download checkpoints and gradient-memory stores:

```bash
hf download HKBU-KnowComp/retrieval-as-gradient-step-ckpts --local-dir runs
```

Public base models used in the paper include `Qwen/Qwen3-1.7B-Base`,
`Qwen/Qwen3-8B-Base`, and `openai-community/gpt2-large`.

## Reproduce experiments

Run modules from the repository root. Examples:

```bash
NPSCALE_TOKENIZER=qwen3 python -m npscale.prepare_news2026
NPSCALE_TOKENIZER=qwen3 python -m npscale.grad_memory --help
NPSCALE_TOKENIZER=qwen3 python -m npscale.cpt_baselines lora --help
NPSCALE_TOKENIZER=qwen3 python -m npscale.cost_bench --help
sbatch -J gm_news slurm/job.sbatch python -m npscale.grad_memory ...
```

`scripts/launch.py` submits named groups from `scripts/experiments.py`.

## Rebuild tables and figures

These commands read local `runs/` dumps. They do not retrain models.

```bash
python analysis/fit_scaling.py --cells "runs/rt2B_*/baselines_s*.json" --arm bma_all \
  --out analysis/fit_scaling_2B.json
python analysis/paper_tables.py --out paper/numbers.tex
python analysis/paper_figs.py --out paper/figs

python analysis/grad_memory_summary.py
python analysis/layer_cpt_summary.py
python analysis/gradmem_tables.py
python analysis/review_tables.py
python analysis/full_review_tables.py
python analysis/efficiency_tables.py
python analysis/gradbank_tables.py
python analysis/qwen8b_gm_table.py
python analysis/news_qa_b4_table.py
python analysis/retriever_ablation.py
python analysis/knn_mors_control.py
python analysis/size_scaling.py
python analysis/appendix_figures.py
python analysis/plot_review_summary.py
```

GPT-2 Large replication dumps belong in `runs/gpt2_large/`. Point
`NPSCALE_GPT2_RUNS` at that directory if the files live elsewhere.

## Tests

```bash
python -m pytest tests
```

## License

Our code is MIT licensed; see `LICENSE`. Third-party CFG configs keep
`configs/cfg/LICENSE-PhysicsLM4` (Apache-2.0). Upstream models and datasets
keep their own licenses: Qwen3 and MiniLM are Apache-2.0, GPT-2 Large is
modified MIT, News-2026-09 is Apache-2.0, FineWeb-Edu is ODC-By, and
Wikipedia is CC BY-SA 3.0 / GFDL.
