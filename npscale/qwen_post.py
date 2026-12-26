"""Post-training pilot: does retrieval still help after instruction / reasoning fine-tuning?

Qwen3-1.7B (the frozen base, arm C, or the continually pretrained arm A) is fine-tuned on a mix of
math reasoning (MetaMathQA) and instruction following (Tulu-3 SFT) in ChatML, with or without a
retrieved document in the first user turn, then evaluated on GSM8K (greedy, exact match), IFEval
(strict / loose accuracy) and the NLL of held-out responses, each three ways:

    none    the fine-tuned model alone
    top1    the top retrieved document in the user turn (in-context RAG)
    mors    MoRS over {model alone, each of the 16 retrieved documents in the user turn}: fixed-share
            weights start from the prior (1/2 on the model alone), are updated on the user turn and
            then on every generated token; each token is the argmax of the mixture

Stores: ``math`` = MetaMathQA items whose original question is in the half *not* used for
fine-tuning, so no store item is a paraphrase of a fine-tuning or held-out question (GSM8K test is
removed by 13-gram overlap); ``fineweb`` = the 400M-token FineWeb store of the pilot.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen_post data
    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen_post retrieve
    NPSCALE_TOKENIZER=qwen3 torchrun --nproc_per_node 4 -m npscale.qwen_post sft --base qwen3_1.7B_base --name NAME
    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen_post gen --run NAME --task gsm8k --mode mors --store math
    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen_post nll --run NAME
    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen_post score --runs NAME ...
"""
import argparse
import contextlib
import glob
import json
import math
import os
import re
import sys
import time
import zlib

import numpy as np

from .disk_guard import check_disk
from .realtext import ROOT, RT, SP, TOKEN_DTYPE, VOCAB, Corpus, save_corpus
from .tok import BACKEND, QWEN_BASE

POST = os.path.join(ROOT, "data", "post")
STORES = {"math": ("math_store.npz", 384), "fineweb": ("fineweb_train.npz", 256)}
K_DOCS = 16
N_MATH, N_TULU, N_HELD = 40000, 40000, 500
MAX_LEN = 2048


def _jsonl(path, rows=None):
    if rows is None:
        return [json.loads(l) for l in open(path)]
    with open(path + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(text, n=13):
    w = _words(text)
    return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


def data_main(argv):
    """Fine-tuning mix, held-out responses, evaluation sets and the math store, decontaminated."""
    from datasets import load_dataset
    from .tok import encode_batch
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    os.makedirs(POST, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_rows = [{"id": f"gsm8k_{i}", "question": r["question"], "gold": r["answer"].split("####")[-1].strip()}
                for i, r in enumerate(gsm)]
    ife = load_dataset("google/IFEval", split="train")
    ife_rows = [{"id": f"ifeval_{r['key']}", "key": r["key"], "question": r["prompt"],
                 "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]} for r in ife]
    _jsonl(os.path.join(POST, "gsm8k.jsonl"), gsm_rows)
    _jsonl(os.path.join(POST, "ifeval.jsonl"), ife_rows)
    test_ng = set()
    for r in gsm:
        test_ng |= _ngrams(r["question"] + " " + r["answer"])
    for r in ife_rows:
        test_ng |= _ngrams(r["question"])
    clean = lambda text: not (_ngrams(text) & test_ng)

    # MetaMathQA: split by original question; half for fine-tuning (+ held-out), half for the store
    mm = load_dataset("meta-math/MetaMathQA", split="train")
    half = np.array([zlib.crc32(q.encode()) % 2 for q in mm["original_question"]])
    tune_idx = rng.permutation(np.flatnonzero(half == 0))
    store_idx = np.flatnonzero(half == 1)
    math_rows, held_math = [], []
    for i in tune_idx:
        r = mm[int(i)]
        if not clean(r["query"] + " " + r["response"]):
            continue
        row = {"id": f"mm_{i}", "src": "math", "type": r["type"], "query": r["query"],
               "messages": [{"role": "user", "content": r["query"]}, {"role": "assistant", "content": r["response"]}]}
        (held_math if len(held_math) < N_HELD else math_rows).append(row)
        if len(math_rows) >= N_MATH:
            break
    store_texts, dropped = [], 0
    for i in store_idx:
        r = mm[int(i)]
        text = f"Question: {r['query']}\nAnswer: {r['response']}"
        if clean(text):
            store_texts.append(text)
        else:
            dropped += 1
    print("math store", len(store_texts), "items,", dropped, "dropped by 13-gram overlap", flush=True)
    toks = []
    for s in range(0, len(store_texts), 20000):
        toks += encode_batch(store_texts[s:s + 20000])
    seqs = [np.concatenate([[SP["bos"]], t, [SP["eos"]]]).astype(TOKEN_DTYPE) for t in toks]
    c = Corpus(np.concatenate(seqs), np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64),
               np.zeros(len(seqs), np.int32), VOCAB)
    check_disk(c.tokens.nbytes)
    save_corpus(c, os.path.join(RT, STORES["math"][0]))
    print("math store", len(c.tokens), "tokens", flush=True)

    # Tulu-3 SFT mixture: a uniform sample of conversations that fit, decontaminated
    tulu = load_dataset("allenai/tulu-3-sft-mixture", split="train")
    order = rng.permutation(len(tulu))
    tulu_rows, held_tulu = [], []
    for i in order:
        r = tulu[int(i)]
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        users = [m for m in msgs if m["role"] == "user"]
        if not users or msgs[-1]["role"] != "assistant" or any(m["role"] not in ("system", "user", "assistant") for m in msgs):
            continue
        text = " ".join(m["content"] for m in msgs)
        if len(text) > 6 * MAX_LEN or not clean(text):
            continue
        row = {"id": r["id"], "src": "tulu", "type": r["source"], "query": users[0]["content"], "messages": msgs}
        (held_tulu if len(held_tulu) < N_HELD else tulu_rows).append(row)
        if len(tulu_rows) >= N_TULU:
            break
    train = math_rows + tulu_rows
    train = [train[i] for i in rng.permutation(len(train))]
    _jsonl(os.path.join(POST, "sft_train.jsonl"), train)
    _jsonl(os.path.join(POST, "heldout.jsonl"), held_math + held_tulu)
    print("sft", len(math_rows), "math +", len(tulu_rows), "tulu; held-out", len(held_math), "+", len(held_tulu), flush=True)


SETS = ("sft_train", "heldout", "gsm8k", "ifeval")


def _query(r):
    return r.get("query", r.get("question"))


def retrieve_main(argv):
    """Top-K_DOCS dense (MiniLM) store windows for every query of every set, from both stores."""
    import torch
    from .rt_retrieval import DenseEncoder, DocRetriever
    p = argparse.ArgumentParser()
    p.add_argument("--stores", nargs="+", default=list(STORES))
    a = p.parse_args(argv)
    enc = DenseEncoder("cuda")
    for st in a.stores:
        f, L = STORES[st]
        ret = DocRetriever(f, enc, value_len=L)
        for s in SETS:
            out = os.path.join(POST, f"ret_{s}_{st}.npy")
            if os.path.exists(out):
                continue
            q = [_query(r) for r in _jsonl(os.path.join(POST, f"{s}.jsonl"))]
            ids = np.concatenate([ret.search(enc(q[i:i + 4096], keep_end=True), K_DOCS) for i in range(0, len(q), 4096)])
            np.save(out, ids.astype(np.int64))
            print(st, s, ids.shape, flush=True)
        ret.release()
        torch.cuda.empty_cache()


class Docs:
    """Token ids of retrieved store windows (BOS / EOS / padding stripped)."""

    def __init__(self, store):
        from .realtext import load_corpus
        f, self.L = STORES[store]
        self.ix = _WindowTable(load_corpus(os.path.join(RT, f)))

    def get(self, wid):
        return [t for t in self.ix.window(int(wid), self.L) if t < VOCAB and t != SP["bos"]]


class _WindowTable:
    """DocIndex's window layout (SEQ-token windows inside each document) without building keys."""

    def __init__(self, corpus, key_len=512, stride=512):
        self.c = corpus
        lengths = np.diff(corpus.offsets).astype(np.int64)
        min_tail = max(1, key_len // 4)
        counts = np.where(lengths >= min_tail, (lengths - min_tail) // stride + 1, 1)
        doc = np.repeat(np.arange(corpus.n_docs), counts)
        first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.start = corpus.offsets[doc] + (np.arange(len(doc)) - first[doc]) * stride
        self.doc_end = corpus.offsets[doc + 1]

    def window(self, w, length):
        lo = int(self.start[w])
        hi = min(lo + length, int(self.doc_end[w]))
        return np.asarray(self.c.tokens[lo:hi]).astype(np.int64).tolist()


class Chat:
    """ChatML token ids. The document goes at the start of the first user turn, so every strategy of
    one item ends with the same tokens (the question and the assistant header)."""

    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(QWEN_BASE)
        self.ims, self.ime = self.tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
        e = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        self.e = e
        self.nl = e("\n")
        self.head = {r: [self.ims] + e(f"{r}\n") for r in ("system", "user", "assistant")}
        self.doc_pre, self.doc_post = e("Reference document:\n"), e("\n\n")

    def encode(self, messages, doc=None, train=True):
        """-> (ids, loss mask). With train=False the last assistant turn is left open (generation prompt)."""
        ids, mask = [], []
        first_user = True
        for m in messages:
            body = self.e(m["content"])
            if m["role"] == "user" and first_user:
                if doc:
                    body = self.doc_pre + doc + self.doc_post + body
                first_user = False
            seg = self.head[m["role"]] + body + [self.ime] + self.nl
            ids += seg
            on = m["role"] == "assistant"
            mask += [0] * len(self.head[m["role"]]) + [int(on)] * (len(body) + 1) + [0] * len(self.nl)
        if not train:
            ids += self.head["assistant"]
            mask += [0] * len(self.head["assistant"])
        return ids, mask


def _sft_examples(chat, rows, docs_by_store, ret, doc_prob, rng):
    out = []
    for i, r in enumerate(rows):
        doc = None
        if doc_prob > 0 and rng.random() < doc_prob:
            st = "math" if r["src"] == "math" else "fineweb"
            doc = docs_by_store[st].get(ret[st][i, rng.integers(4)])
        ids, mask = chat.encode(r["messages"], doc)
        if len(ids) <= MAX_LEN + STORES["math"][1]:
            out.append((ids, mask))
    return out


def sft_main(argv):
    """Full fine-tuning with FSDP (fp16 compute, fp32 master weights), loss on assistant tokens only.
    Each item gets a document (one of its top 4, from the math store for math items and the FineWeb
    store otherwise) with probability ``--doc_prob``."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from functools import partial
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="run name whose weights are fine-tuned (runs/BASE)")
    p.add_argument("--name", required=True)
    p.add_argument("--doc_prob", type=float, default=0.0)
    p.add_argument("--global_bs", type=int, default=64)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=0)
    a = p.parse_args(argv)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(a.seed)
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    base = _weights(a.base)

    chat = Chat()
    rows = _jsonl(os.path.join(POST, "sft_train.jsonl"))
    docs = {st: Docs(st) for st in STORES} if a.doc_prob > 0 else None
    ret = {st: np.load(os.path.join(POST, f"ret_sft_train_{st}.npy")) for st in STORES} if a.doc_prob > 0 else None
    data = []
    for ep in range(a.epochs):
        rng = np.random.default_rng([a.seed, ep])
        ex = _sft_examples(chat, rows, docs, ret, a.doc_prob, rng)
        data += [ex[i] for i in rng.permutation(len(ex))]
    steps = len(data) // a.global_bs
    if a.max_steps:
        steps = min(steps, a.max_steps)
    per_rank = a.global_bs // world
    assert per_rank * world == a.global_bs and per_rank % a.micro == 0

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    model = FSDP(model, auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer}),
                 mixed_precision=MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float32,
                                                buffer_dtype=torch.float32),
                 sharding_strategy=ShardingStrategy.SHARD_GRAD_OP, device_id=torch.cuda.current_device(),
                 use_orig_params=True, limit_all_gathers=True)
    apply_activation_checkpointing(model, checkpoint_wrapper_fn=partial(checkpoint_wrapper,
                                                                        checkpoint_impl=CheckpointImpl.NO_REENTRANT),
                                   check_fn=lambda m: isinstance(m, Qwen3DecoderLayer))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    scaler = ShardedGradScaler(init_scale=2.0 ** 14)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        f = min(1.0, (s - a.warmup) / max(1, steps - a.warmup))
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * f)))

    log = open(os.path.join(out, "metrics.jsonl"), "a") if rank == 0 else None
    if rank == 0:
        json.dump(dict(vars(a), base_weights=base, steps=steps, n_examples=len(data), world=world),
                  open(os.path.join(out, "train_config.json"), "w"), indent=1)
    pad = SP["eos"]
    model.train()
    t0, ntok = time.time(), 0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        batch = data[step * a.global_bs:(step + 1) * a.global_bs]
        n_target = sum(sum(m[1:]) for _, m in batch)
        # similar lengths share a micro-batch; ranks take interleaved slices of the sorted batch
        batch = sorted(batch, key=lambda e: len(e[0]))[rank::world]
        tot = torch.zeros((), device="cuda")
        for s in range(0, per_rank, a.micro):
            mb = batch[s:s + a.micro]
            T = max(len(i) for i, _ in mb)
            x = torch.full((len(mb), T), pad, dtype=torch.long)
            m = torch.zeros((len(mb), T), dtype=torch.long)
            tm = torch.zeros((len(mb), T), dtype=torch.float32)
            for b, (ids, mask) in enumerate(mb):
                x[b, :len(ids)] = torch.tensor(ids)
                m[b, :len(ids)] = 1
                tm[b, :len(ids)] = torch.tensor(mask, dtype=torch.float32)
            x, m, tm = x.cuda(), m.cuda(), tm.cuda()
            with contextlib.nullcontext() if s + a.micro >= per_rank else model.no_sync():
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=x[:, :-1], attention_mask=m[:, :-1], use_cache=False).logits
                nll = F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction="none")
                # FSDP averages gradients over ranks, so scale by world to get the global token mean
                loss = (nll * tm[:, 1:]).sum() * world / n_target
                scaler.scale(loss).backward()
            tot += loss.detach() / world
            ntok += int(m.sum())
        scaler.unscale_(opt)
        gnorm = model.clip_grad_norm_(1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 10 == 0:
            dist.all_reduce(tot)
            el = time.time() - t0
            d = {"step": step + 1, "loss": float(tot), "gnorm": float(gnorm), "lr": lr_at(step),
                 "scale": float(scaler.get_scale()), "tok_per_s_rank": ntok / el,
                 "eta_h": (steps - step - 1) * el / (step + 1) / 3600}
            if rank == 0:
                log.write(json.dumps(d) + "\n")
                log.flush()
                print(json.dumps(d), flush=True)

    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        check_disk(4 * 1024 ** 3)
        hf = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
        missing, unexpected = hf.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=False)
        assert not unexpected and all("lm_head" in k for k in missing), (missing, unexpected)
        hf.save_pretrained(os.path.join(out, "hf"), safe_serialization=True)
        AutoTokenizer.from_pretrained(QWEN_BASE).save_pretrained(os.path.join(out, "hf"))
        json.dump({"hf": os.path.join(out, "hf"), "tokenizer": BACKEND, "sft_from": a.base, "doc_prob": a.doc_prob},
                  open(os.path.join(out, "config.json"), "w"), indent=1)
        print("saved", os.path.join(out, "hf"), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def _weights(run):
    d = os.path.join(ROOT, "runs", run)
    if os.path.isdir(os.path.join(d, "hf")):
        return os.path.join(d, "hf")
    return json.load(open(os.path.join(d, "config.json")))["hf"]


def _load(run):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(_weights(run), torch_dtype=torch.float16, attn_implementation="sdpa")
    return m.cuda().eval()


def _strategy_prompts(chat, r, docs, ret_row, mode, train=False):
    """Prompt ids per strategy: [model alone] (none), [top document] (top1), or both + all K docs (mors)."""
    msgs = r["messages"] if "messages" in r else [{"role": "user", "content": r["question"]}]
    if not train:
        msgs = msgs[:-1] if msgs[-1]["role"] == "assistant" else msgs
    plain = chat.encode(msgs, None, train=train)
    if mode == "none":
        return [plain]
    with_doc = [chat.encode(msgs, docs.get(w), train=train) for w in ret_row[:K_DOCS if mode == "mors" else 1]]
    return with_doc if mode == "top1" else [plain] + with_doc


def _shared_suffix(chat, messages, train):
    """Number of trailing tokens every strategy's prompt shares: everything after the first user header."""
    k = next(i for i, m in enumerate(messages) if m["role"] == "user")
    before = len(chat.encode(messages[:k], None, train=True)[0])
    return len(chat.encode(messages, None, train=train)[0]) - before - len(chat.head["user"])


def _left_pad(rows, pad):
    import torch
    T = max(len(r) for r in rows)
    x = torch.full((len(rows), T), pad, dtype=torch.long)
    m = torch.zeros((len(rows), T), dtype=torch.long)
    for b, r in enumerate(rows):
        x[b, T - len(r):] = torch.tensor(r)
        m[b, T - len(r):] = 1
    return x.cuda(), m.cuda()


def _span_logprobs(model, x, m, span, chunk=4):
    """log p(x_t) of every row at its last ``span`` positions -> (rows, span) float32."""
    import torch
    out = []
    pos = (m.cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        for s in range(0, len(x), chunk):
            h = model.model(input_ids=x[s:s + chunk], attention_mask=m[s:s + chunk], position_ids=pos[s:s + chunk],
                            use_cache=False).last_hidden_state[:, -span - 1:-1]
            lp = torch.log_softmax(model.lm_head(h).float(), -1)
            out.append(lp.gather(2, x[s:s + chunk, -span:, None]).squeeze(2))
    return torch.cat(out)


def _prior(G):
    import torch
    p = torch.full((G,), 0.5 / (G - 1), device="cuda")
    p[0] = 0.5
    return p.log()


def _fixed_share(logw, obs, log_prior, alpha):
    """One fixed-share step for every group: logw, obs (B, G) -> logw (B, G)."""
    import torch
    post = logw + obs
    post = post - torch.logsumexp(post, 1, keepdim=True)
    return torch.logaddexp(post + math.log1p(-alpha), log_prior[None] + math.log(alpha))


def gen_main(argv):
    """Greedy generations for GSM8K or IFEval with one retrieval mode, one shard of the items."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--task", choices=["gsm8k", "ifeval"], required=True)
    p.add_argument("--mode", choices=["none", "top1", "mors"], required=True)
    p.add_argument("--store", choices=list(STORES), default="fineweb")
    p.add_argument("--rows", type=int, default=34, help="sequences per generate call")
    p.add_argument("--max_new", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    max_new = a.max_new or (512 if a.task == "gsm8k" else 1024)
    tag = a.mode if a.mode == "none" else f"{a.mode}_{a.store}"
    out = os.path.join(ROOT, "runs", a.run, "post", f"{a.task}_{tag}.{a.shard}of{a.n_shards}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    chat = Chat()
    rows = _jsonl(os.path.join(POST, f"{a.task}.jsonl"))
    ret = np.load(os.path.join(POST, f"ret_{a.task}_{a.store}.npy"))
    idx = np.arange(len(rows))[a.shard::a.n_shards]
    if a.limit:
        idx = idx[:a.limit]
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    idx = [i for i in idx if rows[i]["id"] not in done]
    docs = Docs(a.store) if a.mode != "none" else None
    model = _load(a.run)
    G = 1 + K_DOCS if a.mode == "mors" else 1
    B = max(1, a.rows // G)
    log_prior = _prior(G) if G > 1 else None
    eos = [chat.ime, SP["eos"]]

    class MoRS(LogitsProcessor):
        def __init__(self, logw):
            self.logw = logw
            self.plain = []

        def __call__(self, input_ids, scores):
            n = self.logw.shape[0]
            lp = torch.log_softmax(scores.float(), -1).view(n, G, -1)
            t = torch.logsumexp(self.logw[..., None] + lp, 1).argmax(-1)
            obs = lp.gather(2, t[:, None, None].expand(n, G, 1)).squeeze(2)
            self.logw = _fixed_share(self.logw, obs, log_prior, a.alpha)
            self.plain.append(self.logw[:, 0].exp())
            forced = torch.full_like(scores, -float("inf"))
            forced.scatter_(1, t.repeat_interleave(G)[:, None], 0.0)
            return forced

    # longest prompts first, so memory problems surface at once
    lens = [len(_query(rows[i])) for i in idx]
    idx = [idx[j] for j in np.argsort(lens)[::-1]]
    t0 = time.time()
    with open(out, "a") as f:
        for s in range(0, len(idx), B):
            items = [rows[i] for i in idx[s:s + B]]
            prompts = []
            for i, r in zip(idx[s:s + B], items):
                prompts += [ids for ids, _ in _strategy_prompts(chat, r, docs, ret[i], a.mode)]
            x, m = _left_pad(prompts, SP["eos"])
            kw = {}
            if G > 1:
                # every strategy of an item ends with its question and the assistant header; score the
                # shortest such suffix of the batch
                span = min(_shared_suffix(chat, [{"role": "user", "content": _query(r)}], False) for r in items)
                lp = _span_logprobs(model, x, m, span).view(len(items), G, span)
                logw = log_prior[None].expand(len(items), G).clone()
                for t in range(span):
                    logw = _fixed_share(logw, lp[:, :, t], log_prior, a.alpha)
                proc = MoRS(logw)
                w0 = logw.exp()
                kw["logits_processor"] = LogitsProcessorList([proc])
            with torch.no_grad():
                y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=max_new, do_sample=False,
                                   temperature=None, top_p=None, top_k=None, eos_token_id=eos,
                                   pad_token_id=SP["eos"], **kw)
            y = y[:, x.shape[1]:].cpu().numpy()
            for b, r in enumerate(items):
                ids = y[b * G]
                stop = np.flatnonzero(np.isin(ids, eos))
                ids = ids[:stop[0]] if len(stop) else ids
                rec = {"id": r["id"], "response": chat.tok.decode(ids.tolist()), "n_tokens": int(len(ids)),
                       "truncated": not len(stop)}
                if G > 1:
                    pw = torch.stack(proc.plain)[:len(ids) + 1, b] if proc.plain else torch.zeros(1)
                    rec.update({"w_plain_prompt": float(w0[b, 0]), "w_plain_mean_gen": float(pw.mean()),
                                "w_docs_prompt": w0[b, 1:].tolist()})
                f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{a.task} {tag} {s + len(items)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)


def nll_main(argv):
    """Held-out response NLL (assistant tokens of the last turn) alone, with the top document and with MoRS."""
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--limit", type=int, default=0, help="items per source (0: all)")
    a = p.parse_args(argv)
    chat = Chat()
    rows = _jsonl(os.path.join(POST, "heldout.jsonl"))
    model = _load(a.run)
    res = {}
    for src, st in (("math", "math"), ("tulu", "fineweb")):
        docs = Docs(st)
        ret = np.load(os.path.join(POST, f"ret_heldout_{st}.npy"))
        G = 1 + K_DOCS
        log_prior = _prior(G)
        tot = {"none": [], "top1": [], "mors": []}
        for i, r in enumerate(rows):
            if r["src"] != src or (a.limit and len(tot["none"]) >= a.limit):
                continue
            enc = _strategy_prompts(chat, r, docs, ret[i], "mors", train=True)
            span = _shared_suffix(chat, r["messages"], True)
            x, m = _left_pad([e[0] for e in enc], SP["eos"])
            if x.shape[1] > MAX_LEN + STORES["math"][1]:
                continue
            lp = _span_logprobs(model, x, m, span)
            tm = torch.as_tensor(enc[0][1][-span:], device="cuda").bool()
            logw = log_prior[None].clone()
            mix = torch.empty(span, device="cuda")
            for t in range(span):
                mix[t] = torch.logsumexp(logw[0] + lp[:, t], 0)
                logw = _fixed_share(logw, lp[None, :, t], log_prior, a.alpha)
            n = float(tm.sum())
            tot["none"].append((float(-(lp[0] * tm).sum()), n))
            tot["top1"].append((float(-(lp[1] * tm).sum()), n))
            tot["mors"].append((float(-(mix * tm).sum()), n))
        res[src] = {k: sum(s for s, _ in v) / sum(n for _, n in v) for k, v in tot.items()}
        res[src]["n_items"] = len(tot["none"])
        res[src]["store"] = st
        print(a.run, src, json.dumps(res[src]), flush=True)
    out = os.path.join(ROOT, "runs", a.run, "post", "heldout_nll.json" if not a.limit else "heldout_nll_smoke.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


def _ifeval_utils():
    import importlib
    import importlib.util
    import types
    root = os.path.dirname(importlib.util.find_spec("lm_eval").origin)
    for name, sub in (("lm_eval", ""), ("lm_eval.tasks", "tasks"), ("lm_eval.tasks.ifeval", "tasks/ifeval")):
        if name not in sys.modules or not hasattr(sys.modules[name], "__path__"):
            mod = types.ModuleType(name)
            mod.__path__ = [os.path.join(root, sub)]
            sys.modules[name] = mod
    import langdetect
    langdetect.DetectorFactory.seed = 0
    return importlib.import_module("lm_eval.tasks.ifeval.utils")


def _num(s):
    s = s.replace(",", "").replace("$", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def gsm8k_correct(response, gold):
    m = re.findall(r"The answer is:?\s*(.+)", response)
    pred = _num(m[-1]) if m else _num(response)
    return pred is not None and abs(pred - float(gold.replace(",", ""))) < 1e-6


def _boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def score_main(argv):
    """Accuracy per run, task and mode (with paired bootstrap CIs against ``none``) -> runs/RUN/post/scores.json."""
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args(argv)
    gold = {r["id"]: r for t in ("gsm8k", "ifeval") for r in _jsonl(os.path.join(POST, f"{t}.jsonl"))}
    ife = _ifeval_utils()
    for run in a.runs:
        d = os.path.join(ROOT, "runs", run, "post")
        res = {}
        for task in ("gsm8k", "ifeval"):
            per = {}
            for f in sorted(glob.glob(os.path.join(d, f"{task}_*.jsonl"))):
                tag = os.path.basename(f)[len(task) + 1:].split(".")[0]
                for l in open(f):
                    r = json.loads(l)
                    g = gold[r["id"]]
                    if task == "gsm8k":
                        sc = {"acc": float(gsm8k_correct(r["response"], g["gold"]))}
                    else:
                        o = ife.process_results({"key": g["key"], "instruction_id_list": g["instruction_id_list"],
                                                 "prompt": g["question"], "kwargs": g["kwargs"]}, [r["response"]])
                        sc = {"strict": float(o["prompt_level_strict_acc"]), "loose": float(o["prompt_level_loose_acc"])}
                    sc.update({k: r[k] for k in ("n_tokens", "truncated", "w_plain_prompt", "w_plain_mean_gen") if k in r})
                    per.setdefault(tag, {})[r["id"]] = sc
            n_all = len([g for g in gold if g.startswith(task)])
            out = {}
            for tag, items in per.items():
                metrics = ["acc"] if task == "gsm8k" else ["strict", "loose"]
                o = {"n": len(items), "complete": len(items) == n_all,
                     "truncated": float(np.mean([v["truncated"] for v in items.values()]))}
                for k in ("w_plain_prompt", "w_plain_mean_gen"):
                    if any(k in v for v in items.values()):
                        o[k] = float(np.mean([v[k] for v in items.values() if k in v]))
                for mname in metrics:
                    o[mname] = float(np.mean([v[mname] for v in items.values()]))
                    if tag != "none" and "none" in per:
                        common = sorted(set(items) & set(per["none"]))
                        diff = [items[i][mname] - per["none"][i][mname] for i in common]
                        o[f"{mname}_vs_none"] = float(np.mean(diff))
                        o[f"{mname}_vs_none_ci95"] = _boot(diff)
                out[tag] = o
            res[task] = out
        nll = os.path.join(d, "heldout_nll.json")
        if os.path.exists(nll):
            res["heldout_nll"] = json.load(open(nll))
        json.dump(res, open(os.path.join(d, "scores.json"), "w"), indent=1)
        print(run, json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"data": data_main, "retrieve": retrieve_main, "sft": sft_main, "gen": gen_main, "nll": nll_main,
     "score": score_main}[cmd](rest)
