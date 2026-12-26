#!/bin/bash
# Build Qwen3-8B gradient-memory shards on node-local /tmp (top-k values are ~9 GB per shard),
# then merge on the same node. Run inside a 2-GPU allocation via slurm/job.sbatch.
# usage: slurm/gm8b_local.sh OUT_NPZ N_SHARDS [SHARD_LIMIT] [MERGE_ARGS...]
set -euo pipefail
out=$1; n_shards=$2; limit=${3:-$2}; shift 3 || shift $#
root=/tmp/${USER}_gm8b_${SLURM_JOB_ID:-$$}
mkdir -p "$root"
trap 'rm -rf "$root"' EXIT
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
ng=${#gpus[@]}
pids=()
for g in $(seq 0 $((ng - 1))); do
  (
    for ((s = g; s < limit; s += ng)); do
      CUDA_VISIBLE_DEVICES=${gpus[$g]} python -u -m npscale.qwen8b_gm shard --shard "$s" \
        --n_shards "$n_shards" --shard_root "$root"
    done
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
NPSCALE_NO_AMP=1 python -u -m npscale.qwen8b_gm merge --n_shards "$limit" --shard_root "$root" \
  --out "$out" "$@"
