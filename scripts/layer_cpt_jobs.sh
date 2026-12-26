#!/bin/bash
# Layer-restricted continual pretraining: one pass over the 20M-token Wikipedia text with the full-CPT
# recipe of domain_jobs.sh, but training a single weight matrix (attention o_proj or MLP down_proj of one
# decoder layer) or one matrix type in every layer. A single linear layer's gradient step is exactly a
# memory read (keys: the layer's input activations, values: its back-propagated errors), so this bounds
# how much of continual pretraining's gain a one-layer memory could carry.
#   bash scripts/layer_cpt_jobs.sh            (results: runs/lcpt_*/metrics.jsonl)
set -euo pipefail
cd "$(dirname "$0")/.."
excl=--exclude=${LCPT_EXCLUDE:-scigpu15,scigpu16}
sub() {  # name regex lr
  [ -f runs/$1/metrics.jsonl ] && grep -q '"step": 76, "val"' runs/$1/metrics.jsonl && return
  [ -n "$(squeue -h -u "$USER" -n "$1" -o %i)" ] && return
  NPSCALE_DIR=$PWD NPSCALE_TOKENIZER=qwen3 NPSCALE_PROJECT_CAP_GB=250 NPROC=2 \
    sbatch --parsable $excl --gres=gpu:2 --cpus-per-task=8 --mem=100G -J "$1" slurm/torchrun4.sbatch \
    -m npscale.qwen_pilot cpt --name "$1" --train_file wiki_extra_20M.npz --global_bs 128 --micro 2 \
    --lr "$3" --warmup 10 --eval_every 100000 --ckpt_every 100000 --no_save --train_only "$2"
}
for lr in 3e-5 3e-4; do
  for l in 2 9 16 23 27; do
    sub lcpt_wiki20M_L${l}_o_lr$lr "layers\.$l\.self_attn\.o_proj\." $lr
    sub lcpt_wiki20M_L${l}_down_lr$lr "layers\.$l\.mlp\.down_proj\." $lr
  done
  sub lcpt_wiki20M_allo_lr$lr "self_attn\.o_proj\." $lr
  sub lcpt_wiki20M_alldown_lr$lr "mlp\.down_proj\." $lr
done
squeue -u "$USER" -o "%.8i %.40j %.10T %R" | grep lcpt_ || true
