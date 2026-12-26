"""Downstream tasks (PopQA and zero-shot benchmarks) with gradient memory.

Builds a single-target gradient memory on a 20M-token store, calibrates its scale and chooses its
strength ``c`` on the store domain's validation tuning half (zero task tuning), then evaluates:
  - PopQA fact cloze (same 4,000 items, C=10, seed=0 as ``rt_facts``)
  - Zero-shot knowledge (ARC-Easy, SciQ, OpenBookQA), commonsense (HellaSwag, PIQA, Winogrande)
    and LAMBADA (same items and scoring as ``rt_tasks``)

    python -u -m npscale.grad_memory_tasks --run qwen3_1.7B_base --store wikipedia \
        --val wikipedia_val --out runs/qwen3_1.7B_base/grad_memory_tasks_wiki.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .grad_memory_multi import build, lps, plain_io
from .knnlm import l2_topk
from .realtext import RT, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows
from . import rt_facts, rt_tasks

DEFAULT_TASKS = ("arc_easy", "openbookqa", "sciq", "hellaswag", "piqa", "winogrande", "lambada")


@torch.no_grad()
def retrieve_flat(t, keys, knorm, a_flat, k, temp, scale=None, chunk=2048):
    """Top-k softmax-weighted gradient values for (M, d_in) CPU fp16 inputs. Returns (delta, scale)."""
    out = torch.empty(len(a_flat), t.vals.shape[1], dtype=torch.float16)
    for c in range(0, len(a_flat), chunk):
        q = t.key(a_flat[c:c + chunk].to("cuda"))
        _, idx = l2_topk(q, keys, knorm, k)
        ip = torch.einsum("qd,qkd->qk", q.float(), keys[idx].float())
        if scale is None:
            scale = float(ip[:, 0].median().clamp(min=1e-3))
        v = t.values(idx.cpu())
        w = F.softmax(ip / (temp * scale), -1)
        out[c:c + chunk] = torch.einsum("ck,ckd->cd", w, v).cpu().half()
    return out, scale


@torch.no_grad()
def plain_lp_and_inputs(model, t, x, valid, bs=16, dev="cuda"):
    """Plain target log-probs (N, W-1) and CPU fp16 inputs at valid positions (valid.sum(), d_in)."""
    N, W = x.shape
    lp = np.empty((N, W - 1), np.float32)
    cap = {}
    h = t.mod.register_forward_hook(lambda m, i, o: cap.update(a=i[0].detach()))
    chunks = []
    try:
        for s in range(0, N, bs):
            xb = torch.as_tensor(x[s:s + bs], device=dev)
            with _autocast(dev):
                lg = model(xb[:, :-1])
            ls = F.log_softmax(lg.float(), -1)
            lp[s:s + len(xb)] = ls.gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
            vm = torch.as_tensor(valid[s:s + len(xb)], device=dev)
            if vm.any():
                chunks.append(cap["a"][vm].half().cpu())
    finally:
        h.remove()
    return lp, torch.cat(chunks, dim=0)


@torch.no_grad()
def run_with_sparse_delta(model, t, x, valid, d_valid, factor, bs=16, dev="cuda"):
    """Forward pass adding ``factor * delta`` at ``valid`` positions of ``t.mod``."""
    N, W = x.shape
    lp = np.empty((N, W - 1), np.float32)
    offsets = np.r_[0, np.cumsum(valid.sum(1))]
    cur = {}

    def hook(m, i, o):
        s, e = cur["s"], cur["e"]
        vm = cur["vm"]
        d = torch.zeros_like(o, dtype=torch.float32)
        if vm.any():
            d[vm] = factor * d_valid[offsets[s]:offsets[e]].to(dev, non_blocking=True).float()
        return o.float() + d

    h = t.mod.register_forward_hook(hook)
    try:
        for s in range(0, N, bs):
            e = min(s + bs, N)
            cur["s"], cur["e"] = s, e
            cur["vm"] = torch.as_tensor(valid[s:e], device=dev)
            xb = torch.as_tensor(x[s:e], device=dev)
            with _autocast(dev):
                lg = model(xb[:, :-1])
            ls = F.log_softmax(lg.float(), -1)
            lp[s:e] = ls.gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
    finally:
        h.remove()
    return lp


@torch.no_grad()
def run_with_dense(model, t, x, G_scaled, factor, bs=16, dev="cuda"):
    """Forward pass adding ``factor * (i @ G_scaled)`` to ``t.mod``."""
    N, W = x.shape
    lp = np.empty((N, W - 1), np.float32)
    h = t.mod.register_forward_hook(lambda m, i, o: o.float() + factor * (i[0].float() @ G_scaled))
    try:
        for s in range(0, N, bs):
            e = min(s + bs, N)
            xb = torch.as_tensor(x[s:e], device=dev)
            with _autocast(dev):
                lg = model(xb[:, :-1])
            ls = F.log_softmax(lg.float(), -1)
            lp[s:e] = ls.gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
    finally:
        h.remove()
    return lp


def eval_set(model, t, keys, knorm, x, valid, scale, rms_soft, rms_out, G_scaled, soft_cs, dense_cs, k, temp, bs, dev):
    plain_lp, a_val = plain_lp_and_inputs(model, t, x, valid, bs=bs, dev=dev)
    d_val, _ = retrieve_flat(t, keys, knorm, a_val, k, temp, scale=scale)
    d_val = (d_val.float() / rms_soft).half()
    del a_val
    arms = {"none": plain_lp}
    for c in soft_cs:
        arms[f"soft_c{c}"] = run_with_sparse_delta(model, t, x, valid, d_val, -c * rms_out, bs=bs, dev=dev)
    del d_val
    for c in dense_cs:
        arms[f"dense_c{c}"] = run_with_dense(model, t, x, G_scaled, -c * rms_out, bs=bs, dev=dev)
    return arms


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base")
    p.add_argument("--store", choices=list(STORE_PATHS), default="wikipedia")
    p.add_argument("--val", choices=list(EVAL_FILES), default="wikipedia_val")
    p.add_argument("--target", default="9o")
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--key_norm", choices=["center", "cos"], default="cos")
    p.add_argument("--temp", type=float, default=0.3)
    p.add_argument("--soft_cs", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    p.add_argument("--dense_cs", type=float, nargs="+", default=[0.05, 0.15])
    p.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    p.add_argument("--n_facts", type=int, default=4000)
    p.add_argument("--n_tasks", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    dev = "cuda"
    model = load_rt_model(a.run, dev)
    t0 = time.time()
    t = build(model, store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), a.store_tokens),
              [a.target], a.dim, a.key_norm, "int8", dev=dev)[0]
    build_s = time.time() - t0
    print(f"built {a.store} {a.target} in {build_s:.0f}s", flush=True)

    keys = t.keys.to(dev)
    knorm = torch.zeros(len(keys), device=dev)

    # Calibrate rms_out, median top-1 product, rms_soft and dense scale on the store domain's tuning half
    x_val = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[a.val])), 512, 257)[0]
    perm = np.random.default_rng(0).permutation(len(x_val))
    tune, test = np.sort(perm[:len(x_val) // 2]), np.sort(perm[len(x_val) // 2:])
    ins_val, ms_val = plain_io(model, [t], x_val, dev=dev)
    ain_val = ins_val[t.name]
    rms_out = float(ms_val[t.name][tune].median().sqrt())
    n_v, T_v, _ = ain_val.shape
    d_val, scale = retrieve_flat(t, keys, knorm, ain_val.reshape(n_v * T_v, -1), a.k, a.temp, scale=None)
    d_val = d_val.view(n_v, T_v, -1)
    rms_soft = float(d_val[tune].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30))
    d_val = (d_val.float() / rms_soft).half()

    Gt = t.G.T.contiguous()
    r_dense = float((ain_val[tune[:64]].to(dev).float() @ Gt).pow(2).mean(-1).median().sqrt().clamp(min=1e-30))
    G_scaled = (Gt / r_dense).contiguous()

    # Check validation NLL on tuning & test halves and pick best c on tuning half (zero task tuning)
    def win_nll(lp, rows):
        lp = lp[rows].astype(np.float64)
        m = ~np.isnan(lp)
        return np.where(m, -lp, 0.0).sum(1) / m.sum(1)

    zero = lambda s, i: torch.zeros((), device=dev)
    plain_val = lps(model, x_val, 64, [(t, zero)], dev=dev)
    val_res = {"plain_test": float(win_nll(plain_val, test).mean()), "arms": {}}
    tune_scores = {"soft": {}, "dense": {}}
    for c in a.soft_cs:
        lp = lps(model, x_val, 64, [(t, lambda s, i, c=c: -c * rms_out * d_val[s:s + len(i)].to(dev, non_blocking=True).float())], dev=dev)
        tune_scores["soft"][c] = float(win_nll(lp, tune).mean())
        val_res["arms"][f"soft_c{c}"] = {"tune_nll": tune_scores["soft"][c],
                                         "test_diff": paired_ci(win_nll(lp, test), win_nll(plain_val, test), a.n_boot)}
    for c in a.dense_cs:
        lp = lps(model, x_val, 64, [(t, lambda s, i, c=c: -c * rms_out * (i.float() @ G_scaled))], dev=dev)
        tune_scores["dense"][c] = float(win_nll(lp, tune).mean())
        val_res["arms"][f"dense_c{c}"] = {"tune_nll": tune_scores["dense"][c],
                                          "test_diff": paired_ci(win_nll(lp, test), win_nll(plain_val, test), a.n_boot)}
    del d_val, ins_val, ms_val, ain_val
    best_soft_c = min(tune_scores["soft"], key=tune_scores["soft"].get)
    best_dense_c = min(tune_scores["dense"], key=tune_scores["dense"].get)
    val_res["best_soft_c"] = best_soft_c
    val_res["best_dense_c"] = best_dense_c
    print(f"val {a.val}: plain={val_res['plain_test']:.4f} best_soft_c={best_soft_c} ({val_res['arms'][f'soft_c{best_soft_c}']['test_diff']['diff']:+.4f}) "
          f"best_dense_c={best_dense_c} ({val_res['arms'][f'dense_c{best_dense_c}']['test_diff']['diff']:+.4f})", flush=True)

    out = {"config": vars(a), "build_s": build_s, "rms_out": rms_out, "scale": scale, "rms_soft": rms_soft,
           "val": val_res, "facts": None, "tasks": {}}

    # PopQA
    if a.n_facts > 0:
        t1 = time.time()
        items = rt_facts.build_items(a.n_facts, 10, seed=a.seed)
        x, ev, ans = rt_facts.sequences(items)
        arms = eval_set(model, t, keys, knorm, x, ev | ans, scale, rms_soft, rms_out, G_scaled,
                        a.soft_cs, a.dense_cs, a.k, a.temp, bs=64, dev=dev)
        sc = {k: rt_facts.answer_scores(lp, ans, 10) for k, lp in arms.items()}
        out["facts"], _, _ = rt_facts.summarize(sc, items, a.n_boot)
        print(f"PopQA ({time.time() - t1:.0f}s):", {k: round(v * 100, 2) for k, v in out["facts"]["acc"].items()}, flush=True)
        json.dump(out, open(a.out, "w"), indent=1)

    # Zero-shot tasks
    for name in a.tasks:
        t1 = time.time()
        items = rt_tasks.encode(rt_tasks.task_items(name, a.n_tasks, a.seed))
        x, ev, ans = rt_tasks.sequences(items)
        char_len = np.array([max(1, len(cont)) for it in items for _, cont in it["rows"]], np.float64)
        bs = 16 if x.shape[1] > 128 else 32
        arms = eval_set(model, t, keys, knorm, x, ev | ans, scale, rms_soft, rms_out, G_scaled,
                        a.soft_cs, a.dense_cs, a.k, a.temp, bs=bs, dev=dev)
        res, _ = rt_tasks.summarize(name, arms, ans, items, char_len, np.zeros(len(items)), np.zeros(len(items)), a.n_boot)
        out["tasks"][name] = res
        mult = 1 if res["metric"] == "answer_nll" else 100
        print(f"{name:11s} ({time.time() - t1:.0f}s):", {k: round(v * mult, 2) for k, v in res["score"].items()}, flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
