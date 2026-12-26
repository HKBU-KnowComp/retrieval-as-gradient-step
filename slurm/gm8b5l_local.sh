#!/bin/bash
# Five-layer Qwen3-8B gradient memory: build shards on node-local /tmp (~15 GB per 5M-token shard),
# then merge on the same node. Run inside a 2-GPU allocation via slurm/job2.sbatch.
# usage: slurm/gm8b5l_local.sh OUT_NPZ N_SHARDS [SHARD_LIMIT] [LIMIT_WINDOWS] [MERGE_ARGS...]
set -euo pipefail
out=$1; n_shards=$2; limit=${3:-$2}; lw=${4:-0}; shift 4 || shift $#
root=/tmp/${USER}_gm8b5_${SLURM_JOB_ID:-$$}
mkdir -p "$root"
trap 'rm -rf "$root"' EXIT
df -h /tmp
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
ng=${#gpus[@]}
pids=()
for g in $(seq 0 $((ng - 1))); do
  (
    for ((s = g; s < limit; s += ng)); do
      CUDA_VISIBLE_DEVICES=${gpus[$g]} python -u -m npscale.qwen8b_gm5 shard --shard "$s" \
        --n_shards "$n_shards" --shard_root "$root" --limit_windows "$lw"
    done
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
NPSCALE_NO_AMP=1 python -u -m npscale.qwen8b_gm5 merge --n_shards "$limit" --shard_root "$root" \
  --out "$out" "$@"
