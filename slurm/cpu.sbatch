#!/bin/bash
#SBATCH --partition=real
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=runs/slurm/%x-%j.out
# usage: sbatch -J NAME slurm/cpu.sbatch python -m npscale.realtext prepare_scale ...
# Submit from the repository root, or set NPSCALE_DIR.
source slurm/repo_root.sh
source .venv/bin/activate
export PYTHONPATH=$PWD
echo "host $(hostname) start $(date)"
"$@"
rc=$?
echo "end $(date)"
exit $rc
