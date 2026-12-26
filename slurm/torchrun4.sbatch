#!/bin/bash
#SBATCH --partition=real
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --exclude=scigpu15,scigpu16
#SBATCH --output=runs/slurm/%x-%j.out
# usage: NPSCALE_TOKENIZER=qwen3 sbatch -J NAME slurm/torchrun4.sbatch -m npscale.qwen_pilot cpt --name NAME ...
# Submit from the repository root, or set NPSCALE_DIR.
source slurm/repo_root.sh
source .venv/bin/activate
export PYTHONPATH=$PWD
echo "host $(hostname) gpus $CUDA_VISIBLE_DEVICES start $(date)"
torchrun --standalone --nproc_per_node ${NPROC:-4} "$@"
echo "end $(date)"
