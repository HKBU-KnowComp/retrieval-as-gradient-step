#!/bin/bash
#SBATCH --partition=real
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --exclude=scigpu15,scigpu16
#SBATCH --output=runs/slurm/%x-%j.out
# usage: NPSCALE_TOKENIZER=qwen3 sbatch -J NAME slurm/torchrun2.sbatch -m npscale.cpt_baselines fsdp ...
# Submit from the repository root, or set NPSCALE_DIR.
source slurm/repo_root.sh
source .venv/bin/activate
export PYTHONPATH=$PWD
export PYTHONUNBUFFERED=1
echo "host $(hostname) gpus $CUDA_VISIBLE_DEVICES start $(date)"
for free in $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null); do
  if [ "$free" -lt "${MIN_FREE_MB:-20000}" ]; then
    echo "GPU busy outside slurm (${free} MiB free); exiting"
    exit 3
  fi
done
torchrun --standalone --nproc_per_node 2 "$@"
rc=$?
echo "end $(date)"
exit $rc
