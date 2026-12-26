"""Forgetting-aware continued pretraining baselines on Qwen3-1.7B-Base:
  1. LoRA CPT (rank r=16 or r=64 on all attention + MLP linear layers, single-GPU or DDP)
  2. Full-parameter CPT with lower LR (e.g., 1e-5, 3e-6) — traces the CPT Pareto curve
  3. Full-parameter CPT with FineWeb data replay (e.g., 25% or 50% replay mixed into every step)

Evaluates the finished model on the EXACT same 512 windows (256 tune / 256 test split, seed 0)
and prefix=64 as grad_memory_summary.py, saving per-token log-probs and paired bootstrap 95% CIs
against the frozen base model.

Examples (run with NPSCALE_TOKENIZER=qwen3):
  # LoRA r=16 on 1 GPU:
  python -m npscale.cpt_baselines lora --train_file wiki_extra_20M.npz --r 16 --lr 1e-4 \
      --evals wikipedia_val fineweb_val code_val --out runs/qwen3_1.7B_base/cpt_lora_r16_lr1e-4_wiki20M.json

  # Full CPT with lower LR or replay (4-GPU FSDP via torchrun):
  torchrun --nproc_per_node 4 -m npscale.cpt_baselines fsdp --train_file wiki_extra_20M.npz \
      --lr 1e-5 --evals wikipedia_val fineweb_val code_val --out runs/qwen3_1.7B_base/cpt_full_lr1e-5_wiki20M.json
  torchrun --nproc_per_node 4 -m npscale.cpt_baselines fsdp --train_file wiki_extra_20M.npz \
      --replay_file fineweb_train.npz --replay_frac 0.5 --lr 3e-5 \
      --evals wikipedia_val fineweb_val code_val --out runs/qwen3_1.7B_base/cpt_replay50_wiki20M.json
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .realtext import RT, _autocast, load_corpus
from .rt_evidence import EVAL_FILES, eval_windows_q, paired_ci
from .tok import BACKEND, QWEN_BASE


def window_nll(lp, rows):
    lp = lp[rows].astype(np.float64)
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0.0).sum(1) / m.sum(1)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        dx = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return y + dx.to(y.dtype)


def inject_lora(hf_model, r, alpha, targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    for p_ in hf_model.parameters():
        p_.requires_grad_(False)
    n_mod = 0
    for blk in hf_model.model.layers:
        for parent in (blk.self_attn, blk.mlp):
            for name in targets:
                if hasattr(parent, name):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha))
                    n_mod += 1
    n_train = sum(p_.numel() for p_ in hf_model.parameters() if p_.requires_grad)
    return n_mod, n_train


@torch.no_grad()
def eval_lps_hf(hf_model, eval_names, n=512, Q=257, prefix=64, bs=8, dev="cuda"):
    """Exact same 512 windows (Q=257, prefix=64) as grad_memory.py."""
    hf_model.eval()
    out = {}
    for e in eval_names:
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), n, Q)[0]
        lps = np.full((len(x), Q - 1), np.nan, np.float16)
        for s in range(0, len(x), bs):
            xb = torch.as_tensor(x[s:s + bs], device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = hf_model(input_ids=xb[:, :-1], use_cache=False).logits
            lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
            lp[:, :prefix - 1] = np.nan
            lps[s:s + len(xb)] = lp
        out[e] = lps
    hf_model.train()
    return out


def summarize_and_save(base_lps, final_lps, cfg, out_path, n=512):
    perm = np.random.default_rng(0).permutation(n)
    test = np.sort(perm[n // 2:])
    res = {"config": cfg, "plain_test": {}, "final": {}}
    for e in base_lps:
        pb = window_nll(base_lps[e], test)
        pf = window_nll(final_lps[e], test)
        res["plain_test"][e] = float(pb.mean())
        res["final"][e] = paired_ci(pf, pb)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1)
    np.savez(out_path.replace(".json", "_lps.npz"),
             **{f"{e}__plain": base_lps[e] for e in base_lps},
             **{f"{e}__final": final_lps[e] for e in final_lps})
    print("SUMMARY", out_path, " ".join(f"{e}:{res['final'][e]['diff']:+.4f}" for e in base_lps), flush=True)


def lora_main(argv):
    from transformers import AutoModelForCausalLM
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=QWEN_BASE)
    p.add_argument("--train_file", required=True)
    p.add_argument("--replay_file", default="")
    p.add_argument("--replay_frac", type=float, default=0.0, help="fraction of each batch from replay_file")
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=0.0, help="default 2*r")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--global_bs", type=int, default=128)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--evals", nargs="+", default=["wikipedia_val", "fineweb_val", "code_val"])
    p.add_argument("--save_lora", default="", help="optional path to save LoRA A/B weights")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if BACKEND != "qwen3":
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3")
    alpha = a.alpha or float(2 * a.r)
    dev = "cuda"
    torch.manual_seed(a.seed)

    hf = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev)
    hf.config.use_cache = False
    base_lps = eval_lps_hf(hf, a.evals, dev=dev)
    print("base:", " ".join(f"{e}={-np.nanmean(v.astype(np.float32)):.4f}" for e, v in base_lps.items()), flush=True)

    n_mod, n_train = inject_lora(hf, a.r, alpha)
    hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    hf.enable_input_require_grads()
    print(f"LoRA r={a.r} alpha={alpha} modules={n_mod} trainable={n_train:,}", flush=True)

    tokens = load_corpus(os.path.join(RT, a.train_file)).tokens
    n_seq = (len(tokens) - 1) // a.seq
    order = np.concatenate([np.random.default_rng(a.seed + 1000 * ep).permutation(n_seq) for ep in range(a.epochs)])
    n_dom_per_step = int(round(a.global_bs * (1.0 - a.replay_frac)))
    n_rep_per_step = a.global_bs - n_dom_per_step
    steps_per_epoch = n_seq // n_dom_per_step
    steps = steps_per_epoch * a.epochs
    rep_tokens = load_corpus(os.path.join(RT, a.replay_file)).tokens if (a.replay_file and n_rep_per_step > 0) else None
    rep_order = np.random.default_rng(a.seed + 100).permutation((len(rep_tokens) - 1) // a.seq) if rep_tokens is not None else None

    opt = torch.optim.AdamW([p_ for p_ in hf.parameters() if p_.requires_grad], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 14)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        f = min(1.0, (s - a.warmup) / max(1, steps - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f)))

    hf.train()
    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ep, s_in = divmod(step, steps_per_epoch)
        dom_idx = order[ep * n_seq + s_in * n_dom_per_step:ep * n_seq + (s_in + 1) * n_dom_per_step]
        seqs = [np.asarray(tokens[i * a.seq:(i + 1) * a.seq + 1], dtype=np.int64) for i in dom_idx]
        if n_rep_per_step > 0:
            r_idx = rep_order[(step * n_rep_per_step) % len(rep_order):]
            if len(r_idx) < n_rep_per_step:
                r_idx = np.concatenate([r_idx, rep_order[:n_rep_per_step - len(r_idx)]])
            seqs += [np.asarray(rep_tokens[i * a.seq:(i + 1) * a.seq + 1], dtype=np.int64) for i in r_idx[:n_rep_per_step]]
        tot = 0.0
        for s in range(0, len(seqs), a.micro):
            xb = torch.as_tensor(np.stack(seqs[s:s + a.micro]), device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = hf(input_ids=xb[:, :-1], use_cache=False).logits
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)) * (len(xb) / len(seqs))
            scaler.scale(loss).backward()
            tot += float(loss.detach())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p_ for p_ in hf.parameters() if p_.requires_grad], 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 10 == 0 or step + 1 == steps:
            print(f"LoRA step {step + 1}/{steps} loss={tot:.4f} lr={lr_at(step):.2e} elapsed={time.time() - t0:.0f}s",
                  flush=True)

    torch.cuda.synchronize()
    train_s = time.time() - t0
    hf.gradient_checkpointing_disable()
    final_lps = eval_lps_hf(hf, a.evals, dev=dev)
    if a.save_lora:
        os.makedirs(os.path.dirname(os.path.abspath(a.save_lora)), exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in hf.state_dict().items() if k.endswith((".A", ".B"))}
        torch.save({"r": a.r, "alpha": alpha, "state_dict": sd}, a.save_lora)
        print("saved lora to", a.save_lora, flush=True)
    summarize_and_save(base_lps, final_lps, dict(vars(a), mode="lora", alpha=alpha, n_train=n_train, steps=steps,
                                                 train_s=train_s, gpu_hours=train_s / 3600), a.out)


def fsdp_main(argv):
    """4-GPU (or 2-GPU) FSDP full-parameter CPT with optional replay and exact 512-window eval."""
    from functools import partial
    import torch.distributed as dist
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

    p = argparse.ArgumentParser()
    p.add_argument("--base", default=QWEN_BASE)
    p.add_argument("--train_file", required=True)
    p.add_argument("--replay_file", default="")
    p.add_argument("--replay_frac", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--global_bs", type=int, default=128)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--evals", nargs="+", default=["wikipedia_val", "fineweb_val", "code_val"])
    p.add_argument("--save_hf", default="", help="optional directory to save trained HF weights")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if BACKEND != "qwen3":
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3")

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    torch.manual_seed(a.seed)

    tokens = load_corpus(os.path.join(RT, a.train_file)).tokens
    n_seq = (len(tokens) - 1) // a.seq
    order = np.concatenate([np.random.default_rng(a.seed + 1000 * ep).permutation(n_seq) for ep in range(a.epochs)])
    n_dom_per_step = int(round(a.global_bs * (1.0 - a.replay_frac)))
    n_rep_per_step = a.global_bs - n_dom_per_step
    assert a.global_bs % world == 0
    per_rank = a.global_bs // world
    assert per_rank % a.micro == 0
    steps_per_epoch = n_seq // n_dom_per_step
    steps = steps_per_epoch * a.epochs
    rep_tokens = load_corpus(os.path.join(RT, a.replay_file)).tokens if (a.replay_file and n_rep_per_step > 0) else None
    rep_order = np.random.default_rng(a.seed + 100).permutation((len(rep_tokens) - 1) // a.seq) if rep_tokens is not None else None

    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    model = FSDP(model, auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer}),
                 mixed_precision=MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float32,
                                                buffer_dtype=torch.float32),
                 sharding_strategy=ShardingStrategy.SHARD_GRAD_OP, device_id=torch.cuda.current_device(),
                 use_orig_params=True, limit_all_gathers=True)
    apply_activation_checkpointing(model, checkpoint_wrapper_fn=partial(checkpoint_wrapper,
                                                                        checkpoint_impl=CheckpointImpl.NO_REENTRANT),
                                   check_fn=lambda m: isinstance(m, Qwen3DecoderLayer))
    named = [(n, p_) for n, p_ in model.named_parameters() if p_.requires_grad]
    decay = [p_ for n, p_ in named if p_.ndim >= 2 and "norm" not in n]
    no_decay = [p_ for n, p_ in named if not (p_.ndim >= 2 and "norm" not in n)]
    opt = torch.optim.AdamW([g for g in ({"params": decay, "weight_decay": a.wd},
                                         {"params": no_decay, "weight_decay": 0.0}) if g["params"]],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = ShardedGradScaler(init_scale=2.0 ** 14)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        f = min(1.0, (s - a.warmup) / max(1, steps - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f)))

    @torch.no_grad()
    def fsdp_eval_lps():
        model.eval()
        out = {}
        for e in a.evals:
            x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), 512, 257)[0]
            lps = np.full((len(x), 256), np.nan, np.float16)
            for s in range(0, len(x), 8):
                xb = torch.as_tensor(x[s:s + 8], device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=xb[:, :-1], use_cache=False).logits
                lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
                lp[:, :63] = np.nan
                lps[s:s + len(xb)] = lp
            out[e] = lps
        model.train()
        return out

    base_lps = fsdp_eval_lps()
    if rank == 0:
        print("FSDP base:", " ".join(f"{e}={-np.nanmean(v.astype(np.float32)):.4f}" for e, v in base_lps.items()),
              f"steps={steps}", flush=True)

    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ep, s_in = divmod(step, steps_per_epoch)
        dom_idx = order[ep * n_seq + s_in * n_dom_per_step:ep * n_seq + (s_in + 1) * n_dom_per_step]
        batch_seqs = [(0, int(i)) for i in dom_idx]
        if n_rep_per_step > 0:
            start_r = (step * n_rep_per_step) % len(rep_order)
            r_idx = rep_order[start_r:start_r + n_rep_per_step]
            if len(r_idx) < n_rep_per_step:
                r_idx = np.concatenate([r_idx, rep_order[:n_rep_per_step - len(r_idx)]])
            batch_seqs += [(1, int(i)) for i in r_idx]
        my_seqs = batch_seqs[rank * per_rank:(rank + 1) * per_rank]
        tot = torch.zeros((), device="cuda")
        for s in range(0, per_rank, a.micro):
            arr = []
            for src_id, idx_i in my_seqs[s:s + a.micro]:
                tk = tokens if src_id == 0 else rep_tokens
                arr.append(np.asarray(tk[idx_i * a.seq:(idx_i + 1) * a.seq + 1], dtype=np.int64))
            xb = torch.as_tensor(np.stack(arr), device="cuda")
            with contextlib.nullcontext() if s + a.micro >= per_rank else model.no_sync():
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=xb[:, :-1], use_cache=False).logits
                loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)) * (a.micro / per_rank)
                scaler.scale(loss).backward()
            tot += loss.detach()
        scaler.unscale_(opt)
        model.clip_grad_norm_(1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 10 == 0 or step + 1 == steps:
            dist.all_reduce(tot)
            if rank == 0:
                print(f"FSDP step {step + 1}/{steps} loss={float(tot) / world:.4f} lr={lr_at(step):.2e} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
        if a.epochs > 1 and (step + 1) % steps_per_epoch == 0 and step + 1 < steps:
            ep_lps = fsdp_eval_lps()
            if rank == 0:
                summarize_and_save(base_lps, ep_lps, dict(vars(a), mode="fsdp", steps=step + 1, world=world,
                                                          train_s=time.time() - t0),
                                   a.out.replace(".json", f"_ep{(step + 1) // steps_per_epoch}.json"))

    torch.cuda.synchronize()
    train_s = time.time() - t0
    final_lps = fsdp_eval_lps()
    if rank == 0:
        summarize_and_save(base_lps, final_lps, dict(vars(a), mode="fsdp", steps=steps, world=world,
                                                     train_s=train_s, gpu_hours=train_s * world / 3600), a.out)
    if a.save_hf:
        sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if rank == 0:
            hf = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
            hf.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=False)
            os.makedirs(a.save_hf, exist_ok=True)
            hf.save_pretrained(a.save_hf, safe_serialization=True)
            print("saved hf to", a.save_hf, flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"lora": lora_main, "fsdp": fsdp_main}[cmd](rest)
