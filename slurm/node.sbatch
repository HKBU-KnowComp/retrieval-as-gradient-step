#!/bin/bash
#SBATCH --partition=real
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --exclude=scigpu15,scigpu16
#SBATCH --output=runs/slurm/%x-%j.out
# usage: sbatch -J NAME slurm/node.sbatch python -m npscale.rt_latency bench ...
# a whole 4-GPU node for timing; faiss-gpu lives in its own venv (the project venv has faiss-cpu)
# Submit from the repository root, or set NPSCALE_DIR.
source slurm/repo_root.sh
source .venv-faissgpu/bin/activate
export PYTHONPATH=$PWD
export SLURM_CPUS_PER_TASK=$(nproc)
echo "host $(hostname) gpus $CUDA_VISIBLE_DEVICES cpus $(nproc) start $(date)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
"$@"
rc=$?
echo "end $(date)"
exit $rc
