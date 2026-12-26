#!/bin/bash
# Evaluation chain of one continual-pretraining pilot arm (npscale.qwen_pilot), as the from-scratch
# ladder: documents + 20M-token kNN averaging, kNN sweeps at 20M / 100M store tokens, tuned
# baselines, PopQA facts, zero-shot tasks, retrieval-aware SFT (a document in half the items) and
# the tasks with the fine-tuned reader.
#   bash scripts/qwen_pilot_jobs.sh RUN [sbatch dependency of the first jobs, e.g. afterok:123]
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
export NPSCALE_TOKENIZER=qwen3 NPSCALE_PROJECT_CAP_GB=${NPSCALE_PROJECT_CAP_GB:-250}
run=$1
dep=${2:+--dependency=$2}
d=runs/$run
lps=$d/knn_bma_dense_lps.npz
mkdir -p "$d"
excl=--exclude=${PILOT_EXCLUDE:-scigpu12,scigpu14,scigpu15,scigpu16}
sb() { sbatch --parsable $excl -J "$1" "${@:2}"; }

j_bma=$(sb "${run}_knn_bma" $dep slurm/job.sbatch python -u -m npscale.rt_evidence knn_bma --retriever dense \
  --run "$run" --out "$d/knn_bma_dense.json" --save_lps "$lps")
j_s20=$(sb "${run}_sweep_s20M" $dep slurm/job.sbatch python -u -m npscale.rt_sweep --run "$run" \
  --stores fineweb wikipedia --knn_store_tokens 2e7 --ivfpq_lists 4096 --nprobes 8 32 128 \
  --save "$d/sweep_s20M.npz" --out "$d/sweep_s20M.json")
j_s100=$(sb "${run}_sweep_s100M" $dep --mem=110G slurm/job.sbatch python -u -m npscale.rt_sweep --run "$run" \
  --stores fineweb --knn_store_tokens 1e8 --host_store --ivfpq_lists 16384 --nprobes 16 64 256 \
  --save "$d/sweep_s100M.npz" --out "$d/sweep_s100M.json")
j_b20=$(sb "${run}_baselines_s20M" --dependency=afterok:$j_bma:$j_s20 slurm/cpu.sbatch python -u -m npscale.rt_baselines \
  --sweep "$d/sweep_s20M.npz" --lps "$lps" --out "$d/baselines_s20M.json")
sb "${run}_baselines_s100M" --dependency=afterok:$j_bma:$j_s100 slurm/cpu.sbatch python -u -m npscale.rt_baselines \
  --sweep "$d/sweep_s100M.npz" --lps "$lps" --out "$d/baselines_s100M.json" >/dev/null
sb "${run}_facts" --dependency=afterok:$j_b20 slurm/job.sbatch python -u -m npscale.rt_facts --run "$run" \
  --baselines "$d/baselines_s20M.json" --bs 64 --doc_bs 8 --out "$d/facts.json" >/dev/null
sb "${run}_tasks" --dependency=afterok:$j_b20 slurm/job.sbatch python -u -m npscale.rt_tasks --run "$run" \
  --baselines "$d/baselines_s20M.json" --stores fineweb wikipedia --doc_bs 8 --train_corpus data/rt_qwen3/fineweb_train_1B.npz \
  --out "$d/tasks.json" >/dev/null
# the dense document keys are cached by the knn_bma job
j_sft=$(sb "${run}_sftdoc" --dependency=afterok:$j_bma slurm/job.sbatch python -u -m npscale.rt_sft --run "$run" \
  --name "${run}_sftdoc" --doc_prob 0.5 --micro 2 --n_per_task 5000 --epochs 1 --lr 1e-5 --eval_every 100)
sb "${run}_sftdoc_tasks" --dependency=afterok:$j_b20:$j_sft slurm/job.sbatch python -u -m npscale.rt_tasks --run "$run" \
  --lm_run "${run}_sftdoc" --baselines "$d/baselines_s20M.json" --stores fineweb wikipedia --fit_dev 300 --doc_bs 8 \
  --train_corpus data/rt_qwen3/fineweb_train_1B.npz --out "$d/tasks_sftdoc.json" >/dev/null
squeue -u "$USER" -o "%.8i %.40j %.10T %R" | grep "$run"
