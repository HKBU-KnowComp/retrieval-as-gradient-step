"""Continual-pretraining pilot on a pretrained 2B-class base model (Qwen3-1.7B-Base).

Arms: C = the frozen base model; A = the base model up-trained with plain next-token loss on the
first ~1B (Qwen) tokens of the 2B-token FineWeb-Edu training corpus, which contains the 400M-token
FineWeb store. Both arms are then evaluated with the retrieval strategies and the averaging of the
from-scratch ladder, and fine-tuned on the task training splits (rt_sft) for the zero-shot tasks.
Run every command with NPSCALE_TOKENIZER=qwen3 (corpora under data/rt_qwen3).

    prepare   re-tokenize the data/rt corpora document by document into data/rt_qwen3
    domains   new Wikipedia / code text (disjoint from the stores and validation sets) for the
              domain-adaptation comparison: the same text is up-trained on or used as the store
    init      write runs/NAME/config.json for a hub model, so load_rt_model(NAME) loads it
    cpt       continual pretraining with FSDP (torchrun), saving runs/NAME/hf

    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen_pilot prepare
    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen_pilot init --name qwen3_1.7B_base
    NPSCALE_TOKENIZER=qwen3 torchrun --nproc_per_node 4 -m npscale.qwen_pilot cpt --name qwen3_1.7B_cpt1B
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np

from .disk_guard import check_disk
from .realtext import ROOT, RT, SP, TOKEN_DTYPE, VOCAB, Corpus, load_corpus, save_corpus
from .tok import BACKEND, QWEN_BASE

SRC = os.path.join(ROOT, "data", "rt")
COPY = ("fineweb_val.npz", "wiki_store.npz", "wiki_val.npz", "code_store.npz", "code_val.npz")


def retokenize(src, out_paths, limits=None, chunk=4096):
    """Re-tokenize the documents of GPT-2 corpus ``src`` in order. ``out_paths[i]`` receives the
    shortest prefix of documents with at least ``limits[i]`` tokens (all documents when None)."""
    from .tok import gpt2_to_backend
    c = load_corpus(src)
    limits = limits or [None] * len(out_paths)
    docs, total = [], 0
    pending = list(zip(out_paths, limits))
    t0 = time.time()
    for s in range(0, c.n_docs, chunk):
        rows = [np.asarray(c.tokens[c.offsets[d]:c.offsets[d + 1]]) for d in range(s, min(s + chunk, c.n_docs))]
        for d in gpt2_to_backend(rows):
            docs.append(np.asarray(d, dtype=TOKEN_DTYPE))
            total += len(d) + 2
            while pending and pending[0][1] and total >= pending[0][1]:
                _write(docs, pending.pop(0)[0])
        if (s // chunk) % 50 == 0:
            print(f"{os.path.basename(src)}: {s + len(rows)}/{c.n_docs} docs, {total / 1e6:.0f}M tokens, "
                  f"{time.time() - t0:.0f}s", flush=True)
        if not pending:
            return
    for path, _ in pending:
        _write(docs, path)


def _write(docs, path):
    seqs = [np.concatenate([[SP["bos"]], d, [SP["eos"]]]).astype(TOKEN_DTYPE) for d in docs]
    lens = [len(s) for s in seqs]
    c = Corpus(np.concatenate(seqs), np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
               np.zeros(len(seqs), np.int32), VOCAB)
    check_disk(c.tokens.nbytes)
    save_corpus(c, path)
    print("wrote", path, len(docs), "docs", len(c.tokens), "tokens", flush=True)


def prepare_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--train_tokens", type=float, default=1e9)
    a = p.parse_args(argv)
    if BACKEND == "gpt2":
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3")
    os.makedirs(RT, exist_ok=True)
    for f in COPY:
        if not os.path.exists(os.path.join(RT, f)):
            retokenize(os.path.join(SRC, f), [os.path.join(RT, f)])
    n400 = load_corpus(os.path.join(SRC, "fineweb_train.npz")).n_docs
    out1b = os.path.join(RT, f"fineweb_train_{a.train_tokens / 1e9:g}B.npz")
    if not os.path.exists(out1b):
        retokenize(os.path.join(SRC, "fineweb_train_2B.npz"), [out1b], [a.train_tokens])
    if not os.path.exists(os.path.join(RT, "fineweb_train.npz")):
        # the 400M store is a prefix of the 2B corpus, so its documents are the first n400 of the up-training text
        c = load_corpus(out1b)
        if c.n_docs < n400:
            raise ValueError("up-training corpus is shorter than the 400M-token store")
        sub = Corpus(np.asarray(c.tokens[:c.offsets[n400]]), c.offsets[:n400 + 1].copy(), np.zeros(n400, np.int32), VOCAB)
        save_corpus(sub, os.path.join(RT, "fineweb_train.npz"))
        print("wrote fineweb_train.npz", n400, "docs", len(sub.tokens), "tokens", flush=True)
    print("prepared", RT)


DOMAINS = {  # hub dataset, config, text field, GPT-2 corpora under data/rt whose documents are excluded
    "wiki": ("wikimedia/wikipedia", "20231101.en", "text", ("wiki_store.npz", "wiki_val.npz")),
    "code": ("codeparrot/codeparrot-clean", None, "content", ("code_store.npz", "code_val.npz")),
}


def _gpt2_texts(paths):
    import tiktoken
    g = tiktoken.get_encoding("gpt2")
    out = []
    for f in paths:
        c = load_corpus(os.path.join(SRC, f))
        rows = [np.asarray(c.tokens[c.offsets[d]:c.offsets[d + 1]]) for d in range(c.n_docs)]
        out += g.decode_batch([(r[(r >= 1) & (r <= 50257)].astype(np.int64) - 1).tolist() for r in rows])
    return out


def domains_main(argv):
    """Domain-adaptation text for the store-vs-continual-pretraining comparison: per domain, the first
    documents after (Wikipedia) or apart from (code: exact-duplicate filter) the documents of the
    existing store and validation set, written as nested prefixes of ``--tokens`` tokens
    (``{domain}_extra_{n}M.npz``). The same file is the continual-pretraining text and the store."""
    from datasets import load_dataset
    from .tok import encode_batch
    p = argparse.ArgumentParser()
    p.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=list(DOMAINS))
    p.add_argument("--tokens", type=float, nargs="+", default=[2e7, 1e8])
    a = p.parse_args(argv)
    if BACKEND == "gpt2":
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3")
    limits = sorted(int(t) for t in a.tokens)
    for dom in a.domains:
        name, cfg, key, used = DOMAINS[dom]
        pending = [(os.path.join(RT, f"{dom}_extra_{n / 1e6:g}M.npz"), n) for n in limits]
        pending = [(f, n) for f, n in pending if not os.path.exists(f)]
        if not pending:
            continue
        used_texts = _gpt2_texts(used)
        skip = len(used_texts) if dom == "wiki" else 0
        seen = {hash(t) for t in used_texts} if dom == "code" else set()
        ds = load_dataset(name, cfg, split="train", streaming=True)
        docs, total, buf, n_dup = [], 0, [], 0
        t0 = time.time()
        for i, ex in enumerate(ds):
            if i < skip:
                continue
            t = ex[key]
            if seen:
                if hash(t) in seen:
                    n_dup += 1
                    continue
            buf.append(t)
            if len(buf) < 1024:
                continue
            for ids in encode_batch(buf):
                docs.append(np.asarray(ids, dtype=TOKEN_DTYPE))
                total += len(ids) + 2
                while pending and total >= pending[0][1]:
                    _write(docs, pending.pop(0)[0])
                if not pending:
                    break
            buf = []
            print(f"{dom}: {total / 1e6:.1f}M tokens, {len(docs)} docs, {n_dup} duplicates, "
                  f"{time.time() - t0:.0f}s", flush=True)
            if not pending:
                break
        json.dump({"dataset": name, "config": cfg, "skipped_docs": skip, "excluded_duplicates": n_dup,
                   "docs": len(docs), "tokens": total},
                  open(os.path.join(RT, f"{dom}_extra.json"), "w"), indent=1)


def init_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--hf", default=QWEN_BASE)
    a = p.parse_args(argv)
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    json.dump({"hf": a.hf, "tokenizer": BACKEND}, open(os.path.join(out, "config.json"), "w"), indent=1)


def _val_windows(n=256):
    from .realtext import eval_windows
    return {e: eval_windows(load_corpus(os.path.join(RT, f)), n, 0)[0]
            for e, f in (("fineweb_val", "fineweb_val.npz"), ("wikipedia_val", "wiki_val.npz"),
                         ("code_val", "code_val.npz"))}


def _val_nll(model, windows, rank, world, micro):
    """Mean NLL per evaluation set over all ranks (every rank must call it: FSDP forwards are collective)."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    model.eval()
    out = {}
    with torch.no_grad():
        for e, x in windows.items():
            part = x[rank::world]
            tot = torch.zeros(2, device="cuda", dtype=torch.float64)
            for s in range(0, len(part), micro):
                xb = torch.as_tensor(part[s:s + micro], device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=xb[:, :-1], use_cache=False).logits
                nll = F.cross_entropy(lg.float().transpose(1, 2), xb[:, 1:], reduction="none")
                tot += torch.stack([nll.sum().double(), torch.tensor(nll.numel(), device="cuda", dtype=torch.float64)])
            dist.all_reduce(tot)
            out[e] = float(tot[0] / tot[1])
    model.train()
    return out


def cpt_main(argv):
    """Continual pretraining, one pass over shuffled ``--seq``-token windows of ``--train_file``.

    FSDP full sharding (fp32 master weights, fp16 compute with a sharded gradient scaler: V100s have no
    bf16), activation checkpointing per decoder layer. Sharded model + optimizer checkpoints go to
    ``--ckpt_dir`` (node-local by default, so a restarted job must land on the same node to resume).
    """
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    import torch.nn.functional as F
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)
    from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict, get_state_dict,
                                                         set_state_dict)
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from functools import partial
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--base", default=QWEN_BASE)
    p.add_argument("--train_file", default="fineweb_train_1B.npz")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--global_bs", type=int, default=256, help="sequences per optimizer step")
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (0: one pass)")
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--ckpt_every", type=int, default=250)
    p.add_argument("--ckpt_dir", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sharding", default="SHARD_GRAD_OP", choices=["SHARD_GRAD_OP", "FULL_SHARD"],
                   help="SHARD_GRAD_OP keeps fp16 weights gathered within a step: over PCIe, re-gathering "
                        "them for every micro-batch costs more than the compute")
    p.add_argument("--train_only", nargs="+", default=None,
                   help="regexes over parameter names: only matching parameters are trained, the rest frozen")
    p.add_argument("--no_save", action="store_true", help="keep only the metrics, not runs/NAME/hf")
    a = p.parse_args(argv)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    torch.manual_seed(a.seed)
    out = os.path.join(ROOT, "runs", a.name)
    ckpt_dir = a.ckpt_dir or f"/tmp/{os.environ.get('USER', 'npscale')}/{a.name}"
    if rank == 0:
        os.makedirs(out, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    tokens = load_corpus(os.path.join(RT, a.train_file)).tokens
    n_seq = (len(tokens) - 1) // a.seq
    order = np.random.default_rng(a.seed).permutation(n_seq)
    steps = n_seq // a.global_bs
    if a.max_steps:
        steps = min(steps, a.max_steps)
    per_rank = a.global_bs // world
    assert per_rank * world == a.global_bs and per_rank % a.micro == 0

    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    n_train = sum(p_.numel() for p_ in model.parameters())
    if a.train_only:
        import re
        for n, p_ in model.named_parameters():
            p_.requires_grad_(any(re.search(r, n) for r in a.train_only))
        n_train = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        assert n_train, a.train_only
    model = FSDP(model, auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer}),
                 mixed_precision=MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float32,
                                                buffer_dtype=torch.float32),
                 sharding_strategy=getattr(ShardingStrategy, a.sharding), device_id=torch.cuda.current_device(),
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
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * f)))

    start = 0
    meta = os.path.join(ckpt_dir, "meta.json")
    if os.path.exists(meta):
        m = json.load(open(meta))
        hyper = [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]
        msd, osd = get_state_dict(model, opt)
        state = {"model": msd, "optim": osd}
        dcp.load(state, checkpoint_id=os.path.join(ckpt_dir, "state"))
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
        # the loaded param groups can come back without their non-tensor hyperparameters (betas, eps, ...)
        for g, h in zip(opt.param_groups, hyper):
            for k, v in h.items():
                g.setdefault(k, v)
        scaler.load_state_dict(m["scaler"])
        start = m["step"]
        if rank == 0:
            print("resumed at step", start, flush=True)

    val = _val_windows()
    log = open(os.path.join(out, "metrics.jsonl"), "a") if rank == 0 else None

    def record(d):
        if rank == 0:
            log.write(json.dumps(d) + "\n")
            log.flush()
            print(json.dumps(d), flush=True)

    if rank == 0 and start == 0:
        json.dump(dict(vars(a), hf=a.base, tokenizer=BACKEND, steps=steps, n_seq=n_seq, world=world, n_train=n_train,
                       tokens=steps * a.global_bs * a.seq), open(os.path.join(out, "train_config.json"), "w"), indent=1)
    if start == 0:
        record({"step": 0, "val": _val_nll(model, val, rank, world, 4)})
    model.train()
    t0, tok0 = time.time(), 0
    for step in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = order[step * a.global_bs + rank * per_rank: step * a.global_bs + (rank + 1) * per_rank]
        tot = torch.zeros((), device="cuda")
        for s in range(0, per_rank, a.micro):
            xb = torch.as_tensor(np.stack([np.asarray(tokens[i * a.seq:(i + 1) * a.seq + 1]) for i in idx[s:s + a.micro]])
                                 .astype(np.int64), device="cuda")
            # gradients are reduced only after the last micro-batch of the step
            with contextlib.nullcontext() if s + a.micro >= per_rank else model.no_sync():
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=xb[:, :-1], use_cache=False).logits
                loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)) * (a.micro / per_rank)
                scaler.scale(loss).backward()
            tot += loss.detach()
        scaler.unscale_(opt)
        gnorm = model.clip_grad_norm_(1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        tok0 += a.global_bs * a.seq
        if (step + 1) % 10 == 0:
            dist.all_reduce(tot)
            el = time.time() - t0
            record({"step": step + 1, "loss": float(tot) / world, "gnorm": float(gnorm), "lr": lr_at(step),
                    "scale": float(scaler.get_scale()), "tok_per_s": tok0 / el,
                    "eta_h": (steps - step - 1) * a.global_bs * a.seq / (tok0 / el) / 3600})
        if (step + 1) % a.eval_every == 0 or step + 1 == steps:
            record({"step": step + 1, "val": _val_nll(model, val, rank, world, 4)})
        if (step + 1) % a.ckpt_every == 0 and step + 1 < steps:
            msd, osd = get_state_dict(model, opt)
            dcp.save({"model": msd, "optim": osd}, checkpoint_id=os.path.join(ckpt_dir, "state"))
            dist.barrier()
            if rank == 0:
                json.dump({"step": step + 1, "scaler": scaler.state_dict()}, open(meta + ".tmp", "w"))
                os.replace(meta + ".tmp", meta)

    if a.no_save:
        dist.barrier()
        dist.destroy_process_group()
        return
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        check_disk(4 * 1024 ** 3)
        hf = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
        missing, unexpected = hf.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=False)
        assert not unexpected and all("lm_head" in k for k in missing), (missing, unexpected)
        hf.save_pretrained(os.path.join(out, "hf"), safe_serialization=True)
        AutoTokenizer.from_pretrained(a.base).save_pretrained(os.path.join(out, "hf"))
        json.dump({"hf": a.base, "tokenizer": BACKEND, "cpt": a.train_file, "steps": steps},
                  open(os.path.join(out, "config.json"), "w"), indent=1)
        print("saved", os.path.join(out, "hf"), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"prepare": prepare_main, "domains": domains_main, "init": init_main, "cpt": cpt_main}[cmd](rest)
