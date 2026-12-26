#!/bin/bash
# Post-training pilot (npscale.qwen_post) of one base run: fine-tune without and with retrieved
# documents (doc_prob 0 / 0.5), then GSM8K and IFEval generations (alone, top document, MoRS) and
# held-out response NLL of each fine-tuned model.
#   bash scripts/qwen_post_jobs.sh BASE_RUN [sbatch dependency of the fine-tuning jobs] [node1,node2: one per fine-tuning job]
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
export NPSCALE_TOKENIZER=qwen3 NPSCALE_PROJECT_CAP_GB=${NPSCALE_PROJECT_CAP_GB:-250}
base=$1
dep=${2:+--dependency=$2}
IFS=, read -r -a nodes <<< "${3:-}"
excl=--exclude=${POST_EXCLUDE:-scigpu15,scigpu16}
sb() { sbatch --parsable $excl -J "$1" "${@:2}"; }
i=0
for v in it:0 itdoc:0.5; do
  run=${base}_${v%%:*}
  w=${nodes[$i]:+-w ${nodes[$i]}}
  i=$((i + 1))
  j=$(sb "$run" $dep $w slurm/torchrun4.sbatch -m npscale.qwen_post sft --base "$base" --name "$run" --doc_prob "${v##*:}")
  g() { sb "${run}_$1" --dependency=afterok:$j slurm/job.sbatch python -u -m npscale.qwen_post "${@:2}" --run "$run" >/dev/null; }
  g nll nll
  g gsm_none gen --task gsm8k --mode none --rows 64
  g ife_none gen --task ifeval --mode none --rows 32
  g gsm_top1m gen --task gsm8k --mode top1 --store math --rows 64
  g gsm_top1f gen --task gsm8k --mode top1 --store fineweb --rows 64
  g ife_top1f gen --task ifeval --mode top1 --store fineweb --rows 32
  for s in 0 1 2 3; do
    g gsm_morsm$s gen --task gsm8k --mode mors --store math --shard $s --n_shards 4
    g gsm_morsf$s gen --task gsm8k --mode mors --store fineweb --shard $s --n_shards 4
    g ife_morsf$s gen --task ifeval --mode mors --store fineweb --shard $s --n_shards 4
  done
done
squeue -u "$USER" -o "%.8i %.40j %.10T %R" | grep "$base"
