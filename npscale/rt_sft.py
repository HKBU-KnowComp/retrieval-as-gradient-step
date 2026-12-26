"""Multi-task fine-tuning (SFT) of a pretrained GPT on the training splits of the rt_tasks benchmarks,
so that retrieval can be evaluated on models that know the task format (``rt_tasks --lm_run``).

Every item is a multiple-choice question in the rt_tasks format. The loss is cross-entropy over the
candidates' scores, with the score of the evaluation (summed log-prob of the continuation; for the
length-normalized tasks the per-character log-prob, rescaled by the item's mean candidate length),
plus the per-token NLL of the gold continuation. With ``--doc_prob p`` a retrieved FineWeb document
(one of the query's top 4, as the in-context strategies see them at evaluation) is prepended to an
item with probability p, so the model also learns to answer with a document in context.

Checkpoints are selected by macro accuracy on a held-out part of the training splits; the
evaluation splits of rt_tasks are never used.

    python -m npscale.rt_sft --run rt2B_r20M_s0 --name rt2B_r20M_s0_sft
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .realtext import RT, ROOT, SP, DocIndex, _autocast, load_corpus
from .rt_evidence import left_pack
from .rt_tasks import NORM, TRAIN_SPLIT, encode, task_items


def split_train_dev(n_per_task=10000, n_dev=300, seed=0):
    """Fine-tuning items and the held-out training items used for checkpoint selection (and, in
    rt_tasks, for fitting strategy weights), per task."""
    rng = np.random.default_rng(seed)
    train, dev = {}, {}
    for name in TRAIN_SPLIT:
        items = encode(task_items(name, n_per_task + n_dev, seed, train=True))
        perm = rng.permutation(len(items))
        dev[name] = [items[i] for i in perm[:n_dev]]
        train[name] = [items[i] for i in perm[n_dev:]]
    return train, dev


def batch_rows(items, docs=None):
    """Right-padded rows of the items' candidates, optionally after a left-packed document; returns
    tokens (rows, W + 1), the continuation mask (rows, W) and row -> item."""
    rows, conts, owner = [], [], []
    for i, it in enumerate(items):
        pre = [] if docs is None or docs[i] is None else list(docs[i])
        for p, c in it["ids"]:
            rows.append(pre + p + c)
            conts.append((len(pre) + len(p) - 1, len(c)))
            owner.append(i)
    width = max(map(len, rows))
    x = np.full((len(rows), width), SP["pad"], np.int64)
    m = np.zeros((len(rows), width - 1), bool)
    for r, (row, (s, n)) in enumerate(zip(rows, conts)):
        x[r, :len(row)] = row
        m[r, s:s + n] = True
    return x, m, np.array(owner)


def item_loss(model, items, names, docs, dev, lm_weight, train=True):
    x, m, owner = batch_rows(items, docs)
    xt = torch.as_tensor(x, device=dev)
    mt = torch.as_tensor(m, device=dev)
    with _autocast(dev):
        lg = model(xt[:, :-1])
    lp = -F.cross_entropy(lg.float().transpose(1, 2), xt[:, 1:], reduction="none")
    tot = (lp * mt).sum(1)
    losses, correct = [], []
    for i, it in enumerate(items):
        r = np.nonzero(owner == i)[0]
        s = tot[r]
        if names[i] in NORM:
            chars = torch.tensor([max(1, len(c)) for _, c in it["rows"]], device=dev, dtype=torch.float32)
            s = s / chars * chars.mean()
        g = it["gold"]
        correct.append(float(s.argmax().item() == g))
        if train:
            gold = r[g]
            nll = -(lp[gold] * mt[gold]).sum() / mt[gold].sum().clamp(min=1)
            losses.append(F.cross_entropy(s[None], torch.tensor([g], device=dev)) + lm_weight * nll)
    return (torch.stack(losses).mean() if train else None), correct


def retrieve_docs(items_by_task, L, top, dev):
    from .rt_retrieval import DenseEncoder, dense_keys, dense_search
    corpus = load_corpus(os.path.join(RT, "fineweb_train.npz"))
    index = DocIndex(corpus, value_len=L, dim=256, device=dev)
    encoder = DenseEncoder(dev)
    dk = dense_keys(index, encoder, os.path.join(RT, "dense_minilm_fineweb_train.npy"))
    out = {}
    for name, items in items_by_task.items():
        ids = dense_search(dk, encoder([it["query"] for it in items], keep_end=True), top)
        out[name] = np.stack([left_pack(index._windows(ids[:, k], L)) for k in range(top)], 1)
    index.release()
    del dk, encoder
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def evaluate(model, dev_sets, dev, micro):
    model.eval()
    acc = {}
    for name, items in dev_sets.items():
        c = []
        for s in range(0, len(items), micro):
            _, ok = item_loss(model, items[s:s + micro], [name] * len(items[s:s + micro]), None, dev, 0, train=False)
            c += ok
        acc[name] = float(np.mean(c))
    model.train()
    return acc


def main(argv=None):
    from .model import GPT, GPTConfig
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--n_per_task", type=int, default=10000)
    p.add_argument("--n_dev", type=int, default=300, help="held-out training items per task for selection")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--bs", type=int, default=32, help="items per optimizer step")
    p.add_argument("--micro", type=int, default=8, help="items per forward pass")
    p.add_argument("--lm_weight", type=float, default=1.0)
    p.add_argument("--doc_prob", type=float, default=0.0)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    dev = "cuda"
    torch.manual_seed(a.seed)
    out_dir = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out_dir, exist_ok=True)

    train, dev_sets = split_train_dev(a.n_per_task, a.n_dev, a.seed)
    rng = np.random.default_rng(a.seed + 1)
    for name in TRAIN_SPLIT:
        print(name, "train", len(train[name]), "dev", len(dev_sets[name]), flush=True)
    docs = retrieve_docs(train, a.L, 4, dev) if a.doc_prob > 0 else None
    pool = [(name, i) for name, its in train.items() for i in range(len(its))]

    run_cfg_path = os.path.join(ROOT, "runs", a.run, "config.json")
    hf_run = "hf" in (json.load(open(run_cfg_path)) if os.path.exists(run_cfg_path) else {})
    if hf_run:
        # pretrained HF models: fp32 weights with 8-bit Adam states and gradient checkpointing fit one 32GB GPU
        import bitsandbytes as bnb
        from .realtext import load_rt_model
        model = load_rt_model(a.run, dev)
        model.hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.hf.config.use_cache = False
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    else:
        st = torch.load(os.path.join(ROOT, "runs", a.run, "model_fp16.pt"), map_location=dev)
        model = GPT(GPTConfig(**st["cfg"])).to(dev)
        model.load_state_dict({k: v.float() for k, v in st["model"].items()})
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    model.train()

    def snapshot():
        if hf_run:
            return {k: v.detach().to("cpu", torch.bfloat16, copy=True) for k, v in model.state_dict().items()}
        return copy.deepcopy(model.state_dict())
    scaler = torch.amp.GradScaler("cuda")
    steps = int(a.epochs * len(pool) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))

    acc0 = evaluate(model, dev_sets, dev, a.micro)
    curve = [{"step": 0, "dev": acc0, "macro": float(np.mean(list(acc0.values())))}]
    print("step 0", json.dumps(curve[-1]), flush=True)
    best, best_state = curve[-1]["macro"], snapshot()
    order = np.concatenate([rng.permutation(len(pool)) for _ in range(int(np.ceil(a.epochs)) + 1)])
    k = 0
    for step in range(1, steps + 1):
        sel = [pool[j] for j in order[k:k + a.bs]]
        k += a.bs
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for s in range(0, len(sel), a.micro):
            chunk = sel[s:s + a.micro]
            its = [train[n][i] for n, i in chunk]
            d = None
            if docs is not None:
                d = [docs[n][i, rng.integers(4)] if rng.random() < a.doc_prob else None for n, i in chunk]
            loss, _ = item_loss(model, its, [n for n, _ in chunk], d, dev, a.lm_weight)
            scaler.scale(loss * len(chunk) / len(sel)).backward()
            tot += float(loss) * len(chunk) / len(sel)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0:
            print(f"step {step}/{steps} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
        if step % a.eval_every == 0 or step == steps:
            acc = evaluate(model, dev_sets, dev, a.micro)
            curve.append({"step": step, "loss": tot, "dev": acc, "macro": float(np.mean(list(acc.values())))})
            print(f"step {step}", json.dumps(curve[-1]), flush=True)
            if curve[-1]["macro"] > best:
                best, best_state = curve[-1]["macro"], snapshot()
    if hf_run:
        from .disk_guard import check_disk
        check_disk(4 * 1024 ** 3)
        model.load_state_dict({k: v.float() for k, v in best_state.items()})
        model.hf.to(torch.bfloat16).save_pretrained(os.path.join(out_dir, "hf"), safe_serialization=True)
        base = json.load(open(run_cfg_path))
        json.dump({"hf": base["hf"], "tokenizer": base.get("tokenizer"), "sft_of": a.run},
                  open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    else:
        torch.save({"cfg": st["cfg"], "model": {k: v.half() for k, v in best_state.items()}},
                   os.path.join(out_dir, "model_fp16.pt"))
    best_step = max(curve, key=lambda c: c["macro"])
    json.dump({"base": a.run, "config": vars(a), "curve": curve, "best": best_step},
              open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    print("best", json.dumps(best_step), flush=True)


if __name__ == "__main__":
    main()
