"""PFN-style trained in-context reader: fine-tune a plain GPT on queries preceded by one evidence
document drawn from a prior over evidence quality, then use it for the document hypotheses of the
retrieval-strategy average.

Per training query the evidence slot holds, with probabilities ``--p_same / --p_ret / --p_rand``:
    same      a 256-token chunk of the query's own document outside the scored window (informative)
    ret       one of the top ``--ret_k`` dense-retrieved store windows, the query's document excluded
    rand      a random store window (uninformative)
The loss is on query targets after the retrieval prefix, exactly the tokens the average scores.
Training queries avoid the leading ``--in_store_tokens`` of the store, from which the in-store
(memorization) evaluation windows are drawn.

    train   fine-tune ``--init`` and save runs/NAME/model_fp16.pt
    docs    recompute the document hypotheses of a ``knn_bma --save_lps`` file with a reader run,
            keeping its base and kNN log-probs, so rt_baselines scores the trained reader unchanged
    probe   evidence sensitivity: same-document, retrieved and random evidence against none

    python -m npscale.rt_reader train --name rd_r20M --init rt2B_r20M_s0 --tokens 1e8
    python -m npscale.rt_reader docs --run rd_r20M --lps runs/rt2B_r20M_s0/knn_bma_dense_lps.npz \
        --out runs/rd_r20M/knn_bma_dense_lps.npz
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .realtext import ROOT, RT, SP, DocIndex, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q, in_context_lp, left_pack, paired_ci, store_windows

STORE_PATHS = {"fineweb": "fineweb_train.npz", "wikipedia": "wiki_store.npz", "code": "code_store.npz"}


class DenseStore:
    """DocIndex windows of a store with their cached MiniLM keys, for dense retrieval with
    source-document exclusion."""

    def __init__(self, name, L=256, device="cuda"):
        from .rt_retrieval import DenseEncoder, dense_keys
        self.corpus = load_corpus(os.path.join(RT, STORE_PATHS[name]))
        self.index = DocIndex(self.corpus, value_len=L, dim=256, device=device)
        self.index.release()
        self.encoder = DenseEncoder(device)
        self.keys = dense_keys(self.index, self.encoder,
                               os.path.join(RT, f"dense_minilm_{STORE_PATHS[name].replace('.npz', '')}.npy"))
        self.cdoc = torch.as_tensor(self.index.cdoc.astype(np.int64), device=device)
        self.L, self.device = L, device

    @torch.no_grad()
    def search(self, prefixes, k, exclude_doc=None, chunk=262144):
        from .rt_retrieval import decode
        q = self.encoder(decode(prefixes), keep_end=True)
        ex = None if exclude_doc is None else torch.as_tensor(np.asarray(exclude_doc), device=self.device)
        best_s = best_i = None
        for s in range(0, len(self.keys), chunk):
            sc = (q @ self.keys[s:s + chunk].T).float()
            if ex is not None:
                sc[self.cdoc[s:s + chunk][None] == ex[:, None]] = -float("inf")
            v, i = sc.topk(min(k, sc.shape[1]), dim=1)
            i += s
            if best_s is not None:
                v, o = torch.cat([best_s, v], 1).topk(k, dim=1)
                i = torch.cat([best_i, i], 1).gather(1, o)
            best_s, best_i = v, i
        return best_i.cpu().numpy()

    def windows(self, ids):
        return self.index._windows(np.asarray(ids).reshape(-1), self.L).reshape(*np.shape(ids), self.L)


def sample_queries(corpus, n, Q, rng, min_extra, min_offset):
    """Q-token windows inside documents that start after ``min_offset`` and have ``min_extra`` tokens
    outside the window; returns tokens, start offsets and document ids."""
    lens = np.diff(corpus.offsets)
    ok = (corpus.offsets[:-1] >= min_offset) & (lens >= Q + min_extra)
    counts = np.where(ok, lens - Q + 1, 0).astype(np.int64)
    cum = np.cumsum(counts)
    pick = rng.integers(0, cum[-1], n)
    docs = np.searchsorted(cum, pick, side="right")
    starts = corpus.offsets[docs] + pick - np.where(docs > 0, cum[docs - 1], 0)
    return np.stack([corpus.tokens[s:s + Q] for s in starts]).astype(np.int64), starts, docs


def same_doc_chunk(corpus, doc, q_start, Q, L, rng, pad=SP["pad"]):
    """One length-L chunk of ``doc`` outside [q_start, q_start + Q), right-padded; None if none fits."""
    lo, hi = int(corpus.offsets[doc]), int(corpus.offsets[doc + 1])
    spans = [(a, b) for a, b in ((lo, q_start), (q_start + Q, hi)) if b - a >= L // 4]
    if not spans:
        return None
    a, b = spans[rng.integers(len(spans))]
    s = int(rng.integers(a, max(a, b - L) + 1))
    out = np.full(L, pad, np.int64)
    seg = corpus.tokens[s:min(s + L, b)]
    out[:len(seg)] = seg
    return out


def build_evidence(store, x, starts, docs, rng, a):
    n = len(x)
    u = rng.random(n)
    kind = np.where(u < a.p_same, 0, np.where(u < a.p_same + a.p_ret, 1, 2))
    ids = store.search(x[:, :a.prefix], a.ret_k, exclude_doc=docs)
    ev = store.windows(ids[np.arange(n), rng.integers(0, a.ret_k, n)])
    rand = store.windows(rng.integers(0, store.index.n, n))
    ev[kind == 2] = rand[kind == 2]
    for i in np.nonzero(kind == 0)[0]:
        c = same_doc_chunk(store.corpus, docs[i], starts[i], a.Q, a.L, rng)
        if c is not None:
            ev[i] = c
        else:
            kind[i] = 1
    return left_pack(ev), kind


def train_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", default="rt2B_r20M_s0")
    p.add_argument("--store", default="fineweb", choices=list(STORE_PATHS))
    p.add_argument("--tokens", type=float, default=1e8, help="query + evidence tokens seen")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--micro_bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--p_same", type=float, default=0.35)
    p.add_argument("--p_ret", type=float, default=0.45)
    p.add_argument("--p_rand", type=float, default=0.2)
    p.add_argument("--ret_k", type=int, default=16)
    p.add_argument("--min_extra", type=int, default=256)
    p.add_argument("--in_store_tokens", type=float, default=2e7)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if abs(a.p_same + a.p_ret + a.p_rand - 1) > 1e-6:
        p.error("evidence probabilities must sum to 1")
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "model_fp16.pt")):
        print("already done", out)
        return
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    store = DenseStore(a.store, a.L, dev)
    model = load_rt_model(a.init, dev).float()
    steps = int(a.tokens / (a.bs * (a.L + a.Q)))
    json.dump(dict(vars(a), steps=steps, model=model.cfg.to_dict(), spec="realtext_reader"),
              open(os.path.join(out, "config.json"), "w"), indent=1)
    decay = [q for n_, q in model.named_parameters() if q.dim() >= 2 and "wte" not in n_]
    no_decay = [q for n_, q in model.named_parameters() if not (q.dim() >= 2 and "wte" not in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")
    log = open(os.path.join(out, "metrics.jsonl"), "w")
    t0 = time.time()
    run = np.zeros(3)
    cnt = np.zeros(3)
    for step in range(steps):
        model.train()
        lr_t = a.lr * min(1.0, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr_t
        x, starts, docs = sample_queries(store.corpus, a.bs, a.Q, rng, a.min_extra, a.in_store_tokens)
        ev, kind = build_evidence(store, x, starts, docs, rng, a)
        seq = np.concatenate([ev, x], 1)
        opt.zero_grad(set_to_none=True)
        for s in range(0, a.bs, a.micro_bs):
            t = torch.as_tensor(seq[s:s + a.micro_bs], device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(t[:, :-1])
            nll = F.cross_entropy(lg[:, a.L + a.prefix - 1:].float().transpose(1, 2), t[:, a.L + a.prefix:],
                                  reduction="none").mean(1)
            scaler.scale(nll.sum() / a.bs).backward()
            k = kind[s:s + a.micro_bs]
            np.add.at(run, k, nll.detach().cpu().numpy())
            np.add.at(cnt, k, 1)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "lr": lr_t, "tok_per_s": (step + 1) * a.bs * (a.L + a.Q) / (time.time() - t0),
                   **{f"nll_{n}": float(run[i] / max(cnt[i], 1)) for i, n in enumerate(("same", "ret", "rand"))}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            run[:] = 0
            cnt[:] = 0
            if (step + 1) % 500 == 0:
                print(rec, flush=True)
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()}, "cfg": model.cfg.to_dict()},
               os.path.join(out, "model_fp16.pt"))
    json.dump({"train_time_s": time.time() - t0, "steps": steps}, open(os.path.join(out, "results.json"), "w"))


def eval_slices(lps_files, in_store_tokens, n, Q):
    """Evaluation windows of every slice ``{eval}__{store}`` of a knn_bma lps file."""
    slices = sorted({k.rsplit("__", 1)[0] for k in lps_files})
    xs = {}
    for sl in slices:
        e, s = sl.split("__")
        if e == "fineweb_in_store":
            w = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["fineweb"])), in_store_tokens)
            xs[sl] = w[np.random.default_rng(5).choice(len(w), n, replace=False), :Q]
        else:
            xs[sl] = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), n, Q)[0]
    return xs


def docs_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--lps", required=True, help="knn_bma --save_lps file of the base model")
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--in_store_tokens", type=float, default=2e7)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    z = np.load(a.lps)
    model = load_rt_model(a.run, dev)
    xs = eval_slices(z.files, a.in_store_tokens, a.n, a.Q)
    out = {k: z[k] for k in z.files}
    for sname in sorted({sl.split("__")[1] for sl in xs}):
        store = DenseStore(sname, a.L, dev)
        for sl, x in xs.items():
            if sl.split("__")[1] != sname:
                continue
            ids = store.search(x[:, :a.prefix], a.K)
            docs = np.stack([in_context_lp(model, x, left_pack(store.windows(ids[:, k])), a.prefix, device=dev)
                             for k in range(a.K)]).astype(np.float32)
            base = z[sl + "__base"]
            same = np.isnan(base) == np.isnan(docs[0])
            assert same.all(), sl
            out[sl + "__docs"] = docs
            print(sl, "docs top1", float(-np.nanmean(docs[0])), "base", float(-np.nanmean(base)), flush=True)
        del store
        torch.cuda.empty_cache()
    np.savez(a.out, **out)


def probe_main(argv=None):
    """NLL after the prefix with same-document / top-1 retrieved / random evidence, against none."""
    from .rt_evidence import windows_with_tail
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    res = {"config": vars(a), "results": {}}
    for vname, sname in (("fineweb_val", "fineweb"), ("wikipedia_val", "wikipedia")):
        x, tails = windows_with_tail(load_corpus(os.path.join(RT, EVAL_FILES[vname])), a.n, 0, 1, a.L)
        keep = (tails[:, 0] != SP["pad"]).all(1)
        x, same = x[keep, :a.Q], tails[keep, 0]
        store = DenseStore(sname, a.L, dev)
        ret = store.windows(store.search(x[:, :a.prefix], 1)[:, 0])
        rand = store.windows(np.random.default_rng(1).integers(0, store.index.n, len(x)))
        del store
        torch.cuda.empty_cache()
        for run in a.runs:
            model = load_rt_model(run, dev)
            nll = {k: -np.nanmean(in_context_lp(model, x, None if ev is None else left_pack(ev), a.prefix,
                                                device=dev), 1)
                   for k, ev in (("none", None), ("same_doc", same), ("retrieved", ret), ("random", rand))}
            row = {"n_windows": int(len(x)), "nll": {k: float(v.mean()) for k, v in nll.items()},
                   "minus_random": {k: paired_ci(v, nll["random"]) for k, v in nll.items() if k != "random"},
                   "minus_none": {k: paired_ci(v, nll["none"]) for k, v in nll.items() if k != "none"}}
            res["results"][f"{vname}/{run}"] = row
            print(vname, run, json.dumps(row["nll"]), flush=True)
            del model
            torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"), indent=1)


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    {"train": train_main, "docs": docs_main, "probe": probe_main}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
