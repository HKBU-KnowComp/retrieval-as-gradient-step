"""Train one arm on one CFG corpus and evaluate it.

Arms:
    param   plain GPT-2 style LM (no retrieval). --pos abs|rope gives the two ladder variants.
    cca     decoder with chunked cross-attention to retrieved neighbors. RETRO-style (arm D) is
            --leak L0 --set_mode concat; PFN-LM (arm E) is --leak L2/L3 --set_mode set + augmentation.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import get_corpus, fresh_docs, make_batch, random_grammars, _sample_docs
from .datastore import ChunkIndex, NgramFeaturizer, retrieve_for_batch
from .evaluate import score_docs, kl_per_token, completion_accuracy, boundary_probe, neighbor_state_precision
from .model import GPT, GPTConfig
from .disk_guard import check_disk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIZES = {  # name: (n_layer, n_head, d_head)
    "0.1M": (2, 4, 16), "0.4M": (4, 4, 24), "1.3M": (6, 4, 32),
    "6M": (8, 8, 32), "18M": (10, 8, 48), "86M": (12, 12, 64),
}


def default_lr(d_model):
    return 1e-3 if d_model <= 256 else (6e-4 if d_model <= 448 else 3e-4)


def cca_layers_for(n_layer):
    return sorted({n_layer // 2, n_layer - 1})


def flops_per_token(model, T, k=0, Lv=0, chunk=32):
    """Forward FLOPs per predicted token (2 x matmul params + attention); training is 3x."""
    cfg = model.cfg
    d = cfg.d_model
    blk = 12 * d * d
    f = 2 * cfg.n_layer * blk + 2 * cfg.n_layer * T * d + 2 * cfg.vocab_size * d
    if cfg.cca_layers and k:
        n_cca = len(cfg.cca_layers)
        f += n_cca * (2 * 4 * d * d + 4 * d * k * Lv)                   # q/out proj + attention
        per_tok_neigh = k * Lv / chunk
        Lenc = Lv if cfg.set_mode == "set" else k * Lv
        f += per_tok_neigh * (2 * cfg.n_enc_layer * blk + 2 * cfg.n_enc_layer * Lenc * d + n_cca * 2 * 2 * d * d)
    return f


def augment(neigh, rng_t, kmin, ndrop, noise, index, gen):
    """PFN-style robustness: variable k, neighbor dropout, random-chunk noise (block-level)."""
    B, nb, K, Lv = neigh.shape
    pad = index.pad
    live = (neigh != pad).any(-1)
    drop = torch.zeros(B, nb, K, dtype=torch.bool, device=neigh.device)
    if kmin < K:
        kk = torch.randint(kmin, K + 1, (B, nb, 1), device=neigh.device, generator=gen)
        drop |= torch.arange(K, device=neigh.device)[None, None] >= kk
    if ndrop > 0:
        drop |= torch.rand(B, nb, K, device=neigh.device, generator=gen) < ndrop
    neigh = neigh.masked_fill(drop[..., None], pad)
    if noise > 0:
        swap = (torch.rand(B, nb, K, device=neigh.device, generator=gen) < noise) & live & ~drop
        n = int(swap.sum())
        if n:
            rid = torch.randint(0, index.n, (n, 1), device=neigh.device, generator=gen)
            neigh[swap] = index.values(rid)[:, 0]
    return neigh


def build_model(args, vocab_size, pad_id):
    L, H, Dh = SIZES[args.size]
    cfg = GPTConfig(vocab_size=vocab_size, n_layer=L, n_head=H, d_head=Dh, pos=args.pos,
                    cca_layers=cca_layers_for(L) if args.arm == "cca" else [],
                    n_enc_layer=args.n_enc_layer, chunk=args.chunk, set_mode=args.set_mode, pad_id=pad_id)
    return GPT(cfg)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--spec", default="single:cfg3f")
    p.add_argument("--n_docs", type=int, default=100000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arm", default="param", choices=["param", "cca"])
    p.add_argument("--size", default="1.3M", choices=list(SIZES))
    p.add_argument("--pos", default="rope", choices=["rope", "abs"])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=96)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup", type=int, default=200)
    # retrieval
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--kmin", type=int, default=None)
    p.add_argument("--ndrop", type=float, default=0.0)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--leak", default="L2", choices=["L0", "L1", "L2", "L3"])
    p.add_argument("--mode", default="sim", choices=["sim", "oracle", "random"])
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--value_len", type=int, default=64)
    p.add_argument("--set_mode", default="set", choices=["set", "concat"])
    p.add_argument("--n_enc_layer", type=int, default=1)
    # evaluation
    p.add_argument("--n_eval", type=int, default=1000)
    p.add_argument("--n_gen", type=int, default=512)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--key_model", default="", help="run name of a frozen param model: contextual LM-state keys")
    p.add_argument("--unseen_K", type=int, default=64)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--out", default=os.path.join(ROOT, "runs"))
    args = p.parse_args(argv)
    if args.kmin is None:
        args.kmin = args.k

    out = os.path.join(args.out, args.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "results.json")):
        print("already done", out)
        return
    check_disk(200 * 1024 ** 2)
    dev = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    corpus = get_corpus(args.spec, args.n_docs, seed=0)
    sp = corpus.sp
    model = build_model(args, sp["n_tokens"], sp["pad"]).to(dev)
    lr = args.lr or default_lr(model.cfg.d_model)
    index = None
    if args.arm == "cca":
        km = None
        if args.key_model:
            from .diagnose import load_run
            km = load_run(args.key_model, dev)[0]
            for q in km.parameters():
                q.requires_grad_(False)
        index = ChunkIndex(corpus, key_len=args.chunk, stride=args.chunk // 2, value_len=args.value_len,
                           featurizer=NgramFeaturizer(pad_id=sp["pad"]), device=dev, ctx_model=km)
    n_params = model.n_params()
    mean_T = float(corpus.lengths().mean())
    fpt = flops_per_token(model, mean_T, args.k if index else 0, args.value_len, args.chunk)
    cfg_dump = dict(vars(args), lr=lr, n_params=n_params, model=model.cfg.to_dict(), flops_per_token=fpt,
                    corpus_tokens=int(len(corpus.tokens)), corpus_docs=int(corpus.n_docs),
                    index_bytes=int(index.key_bytes()) if index else 0,
                    key_model_params=int(index.ctx_model.n_params()) if index is not None and index.ctx_model else 0)
    json.dump(cfg_dump, open(os.path.join(out, "config.json"), "w"), indent=1)
    print(json.dumps({k: cfg_dump[k] for k in ["name", "spec", "arm", "size", "n_params", "lr", "flops_per_token"]}))

    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (decay if p_.dim() >= 2 and "wte" not in n_ else no_decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.98), eps=1e-6)
    scaler = torch.cuda.amp.GradScaler()
    step0 = 0
    best_val, best_step = float("inf"), 0
    ck = os.path.join(out, "latest.pt")
    best_ck = os.path.join(out, "best_fp16.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step0 = st["step"]
        best_val, best_step = st.get("best_val", best_val), st.get("best_step", best_step)
        rng = np.random.default_rng([args.seed, step0])
        print("resumed at", step0)

    heldout = fresh_docs(corpus, args.n_eval, seed=1234)
    # model selection (early stopping: the corpus is repeated ~19x) uses its own fresh docs, not the eval set
    select = fresh_docs(corpus, 300, seed=4321)
    mon_ids = np.arange(select.n_docs)
    test_retr = {"index": index, "k": args.k, "level": "L0", "mode": args.mode} if index else None
    log = open(os.path.join(out, "metrics.jsonl"), "a")
    t0 = time.time()
    tokens_seen = 0
    pad = sp["pad"]
    for step in range(step0, args.steps):
        model.train()
        lr_t = lr * min(1.0, (step + 1) / args.warmup) * max(0.0, 1 - step / args.steps)
        for g in opt.param_groups:
            g["lr"] = lr_t
        ids = rng.integers(0, corpus.n_docs, args.bs)
        x, off, gid = make_batch(corpus, ids, dev, args.chunk)
        neigh = None
        if index is not None:
            neigh, _ = retrieve_for_batch(index, x[:, :-1], args.k, args.leak, args.chunk,
                                          q_doc=torch.as_tensor(ids, device=dev), q_off=off, q_gid=gid,
                                          mode=args.mode, rng=rng)
            neigh = augment(neigh, rng, args.kmin, args.ndrop, args.noise, index, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x[:, :-1], neighbors=neigh)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), ignore_index=pad)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tokens_seen += int((x[:, 1:] != pad).sum())
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "loss": loss.item(), "lr": lr_t, "tok_per_s": tokens_seen / (time.time() - t0)}
            if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
                _, s_open = score_docs(model, select, mon_ids, retr=test_retr)
                rec["val_nll"] = s_open["nll"]
                if index is not None:
                    _, s_closed = score_docs(model, select, mon_ids, retr=None)
                    rec["val_nll_closed"] = s_closed["nll"]
                if rec["val_nll"] < best_val:
                    best_val, best_step = rec["val_nll"], step + 1
                    torch.save({k: v.half() for k, v in model.state_dict().items()}, best_ck)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "step": step + 1, "best_val": best_val, "best_step": best_step}, ck)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if (step + 1) % 1000 == 0:
                print(rec, flush=True)

    train_time = time.time() - t0
    final_val = rec.get("val_nll") if step0 < args.steps else None
    best_sd = torch.load(best_ck, map_location=dev)
    model.load_state_dict({k: v.float() for k, v in best_sd.items()})
    torch.save({"model": best_sd, "cfg": model.cfg.to_dict()}, os.path.join(out, "model_fp16.pt"))
    os.remove(best_ck)
    res = {"train_time_s": train_time, "n_params": n_params, "flops_per_token": fpt,
           "train_flops": 3 * fpt * best_step * args.bs * mean_T, "best_step": best_step,
           "best_val_nll": best_val, "final_val_nll": final_val}
    res.update(evaluate_run(model, corpus, heldout, index, args, dev))
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    print(json.dumps(res))


def evaluate_run(model, corpus, heldout, index, args, dev):
    res = {}
    ev = np.arange(heldout.n_docs)
    gen_ids = ev[:args.n_gen]
    retr = {"index": index, "k": args.k, "level": "L0", "mode": args.mode} if index is not None else None
    logq, s = score_docs(model, heldout, ev, retr=retr)
    res["gen_nll"], res["gen_nll_b1"] = s["nll"], s["nll_b1"]
    res["gen_kl"], res["true_entropy"] = kl_per_token(heldout, logq)
    res["gen_acc"], _ = completion_accuracy(model, heldout, gen_ids, retr=retr)
    if index is not None:
        lq0, s0 = score_docs(model, heldout, ev, retr=None)
        res["gen_nll_noretr"] = s0["nll"]
        res["gen_kl_noretr"], _ = kl_per_token(heldout, lq0)
        res["d1"] = neighbor_state_precision(index, heldout, ev[:300], args.k, args.chunk)
    mem_ids = np.random.default_rng(5).choice(corpus.n_docs, min(500, corpus.n_docs), replace=False)
    mem_c = corpus.subset(mem_ids)
    mem_c.grammars = corpus.grammars
    for lvl in (["L0", "L2"] if index is not None else ["none"]):
        r = None if index is None else {"index": index, "k": args.k, "level": lvl, "mode": args.mode,
                                         "in_index": True, "doc_ids": mem_ids}
        lq, sm = score_docs(model, mem_c, np.arange(mem_c.n_docs), retr=r)
        res[f"mem_nll_{lvl}"] = sm["nll"]
        res[f"mem_kl_{lvl}"], _ = kl_per_token(mem_c, lq)
    if args.spec.startswith("meta") or args.spec.startswith("mix"):
        res.update(unseen_grammar_eval(model, corpus, index, args, dev))
    if args.probe:
        res["probe"] = boundary_probe(model, heldout, ev[:400], retr=retr)
    return res


def unseen_grammar_eval(model, corpus, index, args, dev):
    """Datastore swap: unseen grammars are added to the datastore only (weights unchanged)."""
    K_u = args.unseen_K
    M = min(int(args.spec.split(":")[2]), 200) if args.spec.startswith("meta") else 64
    seed = int(args.spec.split(":")[-1])
    gr = random_grammars(K_u, seed=seed + 1000)
    rng = np.random.default_rng([seed, 4242])
    store_new = _sample_docs(gr, np.repeat(np.arange(K_u), M), rng)
    store_new.grammars = gr
    query = _sample_docs(gr, np.repeat(np.arange(K_u), 4), rng)
    query.grammars = gr
    res = {}
    if index is not None:
        swapped = corpus.concat(store_new)
        idx2 = ChunkIndex(swapped, key_len=index.key_len, stride=index.stride, value_len=index.value_len,
                          featurizer=index.feat, device=dev, build_dups=False, ctx_model=index.ctx_model)
        retr = {"index": idx2, "k": args.k, "level": "L0", "mode": args.mode, "gid_offset": len(corpus.grammars)}
        lq, s = score_docs(model, query, np.arange(query.n_docs), retr=retr)
        res["unseen_nll"] = s["nll"]
        res["unseen_kl"], _ = kl_per_token(query, lq)
        res["unseen_acc"], _ = completion_accuracy(model, query, np.arange(min(args.n_gen, query.n_docs)), retr=retr)
        lq0, s0 = score_docs(model, query, np.arange(query.n_docs), retr=None)
        res["unseen_nll_noretr"] = s0["nll"]
        res["unseen_d1"] = neighbor_state_precision(idx2, query, np.arange(min(200, query.n_docs)), args.k, args.chunk)
        del idx2
    else:
        lq, s = score_docs(model, query, np.arange(query.n_docs))
        res["unseen_nll"] = s["nll"]
        res["unseen_kl"], _ = kl_per_token(query, lq)
        res["unseen_acc"], _ = completion_accuracy(model, query, np.arange(min(args.n_gen, query.n_docs)))
    return res


if __name__ == "__main__":
    main()
