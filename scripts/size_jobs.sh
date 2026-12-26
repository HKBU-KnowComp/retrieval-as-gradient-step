#!/bin/bash
# Memory vs. model size on Qwen3-{0.6B,1.7B,4B}-Base: five-layer gradient memory (streamed builds, so
# the 20M-token stores never sit in host memory) and 16-document retrieval, on News-2026 and Wikipedia.
# Qwen3-1.7B News-2026 reuses the main-table runs; PopQA is scripts/size_facts.sh.
#   bash scripts/size_jobs.sh <queue>     (queues: q0 q1, one GPU each)
# 4B loads fp16 weights (runs/qwen3_4B_base/config.json) so its backward pass fits a 32 GB V100; NLL
# matches fp32 to 1e-5. Qwen3-8B is not usable on V100: fp16 overflows and bf16 is unsupported.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD NPSCALE_TOKENIZER=qwen3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python

targets() {  # five o_proj targets at the same relative depths as 2/9/16/23/27 of 28 layers
  case $1 in
    0.6B|1.7B) echo "2o 9o 16o 23o 27o" ;;
    4B) echo "3o 12o 21o 30o 35o" ;;
  esac
}
mid() { case $1 in 0.6B|1.7B) echo 9o ;; *) echo 12o ;; esac; }
bs2() { case $1 in 0.6B|1.7B) echo 4 ;; *) echo 2 ;; esac; }

gm() {  # gm SIZE news|wiki
  local s=$1 d=$2 store ev out
  [ "$d" = news ] && { store=news2026_20M; ev=news2026_val; } || { store=wiki20M; ev=wikipedia_val; }
  out=runs/qwen3_${s}_base/gm_size_${d}.npz
  [ -f "${out%.npz}.json" ] && return
  $PY -u -m npscale.grad_memory_multi --run qwen3_${s}_base --store $store \
    --evals $ev fineweb_val code_val --targets $(targets "$s") --singles $(mid "$s") \
    --key_norm cos --variants dense soft --stream --bs2 $(bs2 "$s") --out "$out" > "${out%.npz}.log" 2>&1
}

docs() {  # docs SIZE news|wiki
  local s=$1 d=$2 store ev out
  [ "$d" = news ] && { store=news2026_20M; ev=news2026_val; } || { store=wiki20M; ev=wikipedia_val; }
  out=runs/qwen3_${s}_base/docs_size_${d}.json
  [ -f "$out" ] && return
  $PY -u -m npscale.rt_evidence knn_bma --run qwen3_${s}_base --K 16 --retriever dense --skip_knn \
    --stores $store --evals $ev fineweb_val code_val --save_lps "${out%.json}_lps.npz" \
    --out "$out" > "${out%.json}.log" 2>&1
}

case $1 in
  q0) gm 4B news; gm 4B wiki; docs 4B news; docs 4B wiki ;;
  q1) gm 0.6B news; gm 0.6B wiki; gm 1.7B wiki; docs 0.6B news; docs 0.6B wiki; docs 1.7B wiki ;;
esac
