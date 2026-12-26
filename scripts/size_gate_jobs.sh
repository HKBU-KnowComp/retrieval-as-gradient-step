#!/bin/bash
# Gradient memory alone across Qwen3 sizes, with and without cosine deferral (top-1 cosine >= tau per
# target): reruns the scripts/size_jobs.sh builds' pass 2 (pass 1 is reused from its cache when present).
#   bash scripts/size_gate_jobs.sh SIZE:DOMAIN ...     e.g. 0.6B:news 0.6B:wiki
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD NPSCALE_TOKENIZER=qwen3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for job in "$@"; do
  s=${job%:*} d=${job#*:}
  case $s in
    0.6B|1.7B) targets="2o 9o 16o 23o 27o" mid=9o bs2=4 ;;
    4B) targets="3o 12o 21o 30o 35o" mid=12o bs2=2 ;;
  esac
  [ "$d" = news ] && { store=news2026_20M; ev=news2026_val; } || { store=wiki20M; ev=wikipedia_val; }
  R=runs/qwen3_${s}_base out=runs/qwen3_${s}_base/gm_gate_${d}.npz
  [ -f "${out%.npz}.json" ] && continue
  .venv/bin/python -u -m npscale.grad_memory_multi --run qwen3_${s}_base --store $store \
    --evals $ev fineweb_val code_val --targets $targets --singles $mid --key_norm cos --variants soft \
    --taus 0.6 0.7 0.8 --stream --bs2 $bs2 --cache $R/gm_size_${d}_pass1.pt --out "$out" > "${out%.npz}.log" 2>&1
done
