#!/bin/bash
# PopQA fact cloze (4,000 items, C=10) with 16 dense-retrieved Wikipedia documents, per model size.
#   bash scripts/size_facts.sh 0.6B 1.7B
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD NPSCALE_TOKENIZER=qwen3
for s in "$@"; do
  out=runs/qwen3_${s}_base/facts_docs.json
  [ -f "$out" ] && continue
  .venv/bin/python -u -m npscale.rt_facts --run qwen3_${s}_base --no_knn --shared_prefix --stores wikipedia \
    --bs 64 --doc_bs 16 --out "$out" > "${out%.json}.log" 2>&1
done
