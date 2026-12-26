#!/bin/bash
# Domain adaptation, store vs continual pretraining (npscale.qwen_pilot domains): Qwen3-1.7B-Base is
# up-trained on the 20M / 100M-token Wikipedia and code text, and every model is evaluated with that
# same text as its document + kNN store (knn_bma) on FineWeb, Wikipedia and code validation text.
#   bash scripts/domain_jobs.sh [cpt|eval|all]
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
export NPSCALE_TOKENIZER=qwen3 NPSCALE_PROJECT_CAP_GB=${NPSCALE_PROJECT_CAP_GB:-250}
what=${1:-all}
base=qwen3_1.7B_base
excl=--exclude=${DOMAIN_EXCLUDE:-scigpu15,scigpu16}
sb() { sbatch --parsable $excl -J "$1" "${@:2}"; }
declare -A cpt

for dom in wiki code; do
  for n in 20M 100M; do
    run=qwen3_1.7B_cpt_${dom}${n}
    warm=$([ $n = 20M ] && echo 10 || echo 20)
    queued=$(squeue -h -u "$USER" -n "$run" -o %i | head -1)
    if [ -n "$queued" ]; then
      cpt[$run]=$queued
    elif [ "$what" != eval ] && [ ! -f runs/$run/hf/config.json ]; then
      cpt[$run]=$(sb "$run" slurm/torchrun4.sbatch -m npscale.qwen_pilot cpt --name "$run" \
        --train_file ${dom}_extra_${n}.npz --global_bs 128 --micro 2 --lr 3e-5 --warmup $warm \
        --eval_every 50 --ckpt_every 100000)
    fi
  done
done

bma() {  # run size [dependency]
  local run=$1 n=$2
  local dep=${3:+--dependency=afterok:$3}
  local mem=$([ $n = 100M ] && echo --mem=120G || echo --mem=64G)
  local knn=$([ $n = 100M ] && echo "--knn_store_tokens 1e8 --host_store" || echo "--knn_store_tokens 2e7")
  sb "${run}_domain_s$n" $dep $mem slurm/job.sbatch python -u -m npscale.rt_evidence knn_bma --retriever dense \
    --run "$run" --stores wiki$n code$n --evals fineweb_val wikipedia_val code_val $knn \
    --out "runs/$run/domain_s$n.json" --save_lps "runs/$run/domain_s${n}_lps.npz" >/dev/null
}

if [ "$what" != cpt ]; then
  for n in 20M 100M; do bma $base $n; done
  bma qwen3_1.7B_cpt1B 20M
  for dom in wiki code; do
    for n in 20M 100M; do
      run=qwen3_1.7B_cpt_${dom}${n}
      bma "$run" 20M "${cpt[$run]:-}"
      [ $n = 100M ] && bma "$run" 100M "${cpt[$run]:-}"
    done
  done
fi
squeue -u "$USER" -o "%.8i %.40j %.10T %R" | grep -E "cpt_|domain_" || true
