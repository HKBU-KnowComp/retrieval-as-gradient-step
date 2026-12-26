#!/bin/bash
#SBATCH --partition=real
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --exclude=scigpu10,scigpu16
#SBATCH --output=runs/slurm/%x-%j.out
# usage: sbatch -J NAME slurm/job4.sbatch python -m npscale.realtext train --name NAME ...
# runs the command under torchrun with one process per allocated GPU
# Submit from the repository root, or set NPSCALE_DIR.
source slurm/repo_root.sh
source .venv/bin/activate
export PYTHONPATH=$PWD
echo "host $(hostname) gpus $CUDA_VISIBLE_DEVICES start $(date)"
for free in $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES"); do
  if [ "$free" -lt "${MIN_FREE_MB:-20000}" ]; then
    echo "GPU busy outside slurm (${free} MiB free); exiting, fill_queue will resubmit"
    exit 3
  fi
done
export PYTHONUNBUFFERED=1
args=("$@")
while [[ "${args[0]}" == python* || "${args[0]}" == "-u" ]]; do args=("${args[@]:1}"); done
torchrun --standalone --nproc_per_node="$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)" "${args[@]}"
echo "end $(date)"
