#!/bin/bash
#SBATCH --partition=real
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=scigpu14,scigpu15,scigpu16
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.out
set -euo pipefail
source slurm/repo_root.sh
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH=$PWD
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NPSCALE_TOKENIZER=qwen3
export NPSCALE_NO_AMP=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID} gpus=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader

for idx in ${CUDA_VISIBLE_DEVICES//,/ }; do
  free=$(nvidia-smi -i "$idx" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "${free:-0}" -lt 20000 ]; then
    echo "ERROR: GPU $idx has only ${free} MiB free; aborting." >&2
    exit 3
  fi
done

"$@"
echo "[$(date)] done"
