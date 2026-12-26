#!/bin/bash
#SBATCH --partition=real
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --exclude=scigpu16
#SBATCH --output=runs/slurm/%x-%j.out
# usage: sbatch -J NAME slurm/job.sbatch python -m npscale.train --name NAME ...
# Submit from the repository root, or set NPSCALE_DIR.
source slurm/repo_root.sh
source .venv/bin/activate
export PYTHONPATH=$PWD
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES start $(date)"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null | head -1)
[[ "$free" =~ ^[0-9]+$ ]] || free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -1)
if [ "$free" -lt "${MIN_FREE_MB:-20000}" ]; then
  echo "GPU busy outside slurm (${free} MiB free); exiting, fill_queue will resubmit"
  exit 3
fi
"$@"
rc=$?
echo "end $(date)"
exit $rc
