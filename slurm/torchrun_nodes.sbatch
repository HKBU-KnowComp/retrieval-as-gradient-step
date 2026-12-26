#!/bin/bash
#SBATCH --partition=real
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --exclude=scigpu15,scigpu16
#SBATCH --output=runs/slurm/%x-%j.out
# usage: NPSCALE_TOKENIZER=qwen3 sbatch -J NAME [--nodes N] slurm/torchrun_nodes.sbatch -m npscale.qwen_pilot cpt ...
# Submit from the repository root, or set NPSCALE_DIR.
source slurm/repo_root.sh
source .venv/bin/activate
export PYTHONPATH=$PWD
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
echo "nodes $SLURM_JOB_NODELIST head $head start $(date)"
srun --kill-on-bad-exit=1 torchrun --nnodes "$SLURM_NNODES" --nproc_per_node 4 --rdzv_id "$SLURM_JOB_ID" \
  --rdzv_backend c10d --rdzv_endpoint "$head:29511" "$@"
echo "end $(date)"
