"""Key-space, metric, k, temperature, and lambda sweep for output-layer kNN-LM on Qwen3-1.7B-Base.

Tests whether kNN-LM's small gain on Qwen3-1.7B is an artifact of key choice (final hidden state vs.
Khandelwal et al.'s FFN-input key space, pre-final-norm residual stream, or layer-9 o_proj input),
small k (32 vs 128, 1024), or distance metric (L2 vs cosine).

Evaluates on the exact same 512 windows (256 tune / 256 test split, seed 0) and prefix=64 as
grad_memory_summary.py.

  NPSCALE_TOKENIZER=qwen3 python -m npscale.knn_key_sweep \
      --run qwen3_1.7B_base --store wiki20M --tune_eval wikipedia_val \
      --evals wikipedia_val fineweb_val code_val \
      --out runs/qwen3_1.7B_base/knn_key_sweep_wiki20M.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .knnlm import l2_topk, sq_norms
from .realtext import RT, _autocast, load_corpus, load_rt_model, random_projection
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows


def register_key_hooks(model, spaces):
    """Register forward hooks capturing each requested key space on Qwen3."""
    cap = {}
    hooks = []
    hf = model.hf.model
    last_blk = hf.layers[-1]
    if "last_ffn_in" in spaces:
        hooks.append(last_blk.post_attention_layernorm.register_forward_hook(
            lambda m, i, o: cap.__setitem__("last_ffn_in", o.detach())))
    if "last_pre_norm" in spaces:
        hooks.append(hf.norm.register_forward_hook(
            lambda m, i, o: cap.__setitem__("last_pre_norm", i[0].detach())))
    if "final_norm" in spaces:
        hooks.append(hf.norm.register_forward_hook(
            lambda m, i, o: cap.__setitem__("final_norm", o.detach())))
    if "L9_o_in" in spaces:
        hooks.append(hf.layers[9].self_attn.o_proj.register_forward_hook(
            lambda m, i, o: cap.__setitem__("L9_o_in", i[0].detach())))
    return cap, hooks


@torch.no_grad()
def extract_store_keys(model, windows, spaces, dim=256, bs=8, dev="cuda", seed=0):
    """Single forward pass over datastore capturing projected keys for all spaces + next-token vals."""
    per = windows.shape[1] - 1
    n = len(windows) * per
    d_model = model.cfg.d_model
    # Check input dim of L9_o_in (can differ from d_model if Qwen3 attention head_dim*n_heads != hidden_size)
    o_dim = model.hf.model.layers[9].self_attn.o_proj.in_features
    projs = {}
    keys_cpu = {}
    for sp in spaces:
        d_in = o_dim if sp == "L9_o_in" else d_model
        projs[sp] = random_projection(d_in, dim, seed).to(dev).half()
        keys_cpu[sp] = torch.empty(n, dim, dtype=torch.float16)
    vals_cpu = torch.empty(n, dtype=torch.int32)
    cap, hooks = register_key_hooks(model, spaces)
    t0 = time.time()
    try:
        for s in range(0, len(windows), bs):
            xb = torch.as_tensor(windows[s:s + bs], device=dev)
            with _autocast(dev):
                model(xb[:, :-1])
            lo = s * per
            hi = lo + len(xb) * per
            vals_cpu[lo:hi] = xb[:, 1:].reshape(-1).int().cpu()
            for sp in spaces:
                h = cap[sp].reshape(-1, cap[sp].shape[-1]).half()
                keys_cpu[sp][lo:hi] = (h @ projs[sp]).cpu()
            if s % (bs * 1000) == 0:
                print(f"store {hi}/{n} tokens ({time.time() - t0:.0f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
    return keys_cpu, vals_cpu, projs


@torch.no_grad()
def extract_eval_io(model, x, spaces, projs, prefix, bs=8, dev="cuda"):
    """Capture base target log-probs and projected query keys for each eval set."""
    n, Q = x.shape
    P = Q - 1
    base_lp = np.full((n, P), np.nan, np.float32)
    qkeys = {sp: [] for sp in spaces}
    cap, hooks = register_key_hooks(model, spaces)
    try:
        for s in range(0, n, bs):
            xb = torch.as_tensor(x[s:s + bs], device=dev)
            with _autocast(dev):
                lg = model(xb[:, :-1])
            lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
            lp[:, :prefix - 1] = np.nan
            base_lp[s:s + len(xb)] = lp
            for sp in spaces:
                h = cap[sp][:, prefix - 1:].reshape(-1, cap[sp].shape[-1]).half()
                qkeys[sp].append((h @ projs[sp]).cpu())
    finally:
        for h in hooks:
            h.remove()
    qkeys = {sp: torch.cat(v) for sp, v in qkeys.items()}
    targets = x[:, prefix:].reshape(-1)  # (n * (Q - prefix),)
    return base_lp, qkeys, targets


@torch.no_grad()
def search_batched(q_cpu, keys_cpu, metric, k, dev="cuda", key_chunk=10_000_000):
    """Exact top-k search in either L2 or cosine distance over up to 20M keys."""
    q = q_cpu.to(dev)
    if metric == "cos":
        q = F.normalize(q.float(), dim=-1).half()
    n_q = len(q)
    best_d, best_i = None, None
    for s in range(0, len(keys_cpu), key_chunk):
        kc = keys_cpu[s:s + key_chunk].to(dev)
        if metric == "cos":
            kc = F.normalize(kc.float(), dim=-1).half()
            kn = torch.ones(len(kc), device=dev)
        else:
            kn = sq_norms(kc)
        d, idx = l2_topk(q, kc, kn, k)
        idx = idx + s
        if best_d is None:
            best_d, best_i = d, idx
        else:
            cd = torch.cat([best_d, d], dim=1)
            ci = torch.cat([best_i, idx], dim=1)
            best_d, o = cd.topk(k, dim=1, largest=False)
            best_i = ci.gather(1, o)
        del kc, kn
    return best_d.cpu(), best_i.cpu()


def window_nll_from_flat(lp_flat, n, T_scored):
    return -lp_flat.reshape(n, T_scored).mean(axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base")
    p.add_argument("--store", default="wiki20M", choices=list(STORE_PATHS))
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--tune_eval", default="wikipedia_val", choices=list(EVAL_FILES))
    p.add_argument("--evals", nargs="+", default=["wikipedia_val", "fineweb_val", "code_val"],
                   choices=list(EVAL_FILES))
    p.add_argument("--spaces", nargs="+", default=["final_norm", "last_ffn_in", "last_pre_norm", "L9_o_in"])
    p.add_argument("--metrics", nargs="+", default=["l2", "cos"])
    p.add_argument("--ks", type=int, nargs="+", default=[32, 128, 1024])
    p.add_argument("--temps", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    p.add_argument("--lams", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75])
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--out", required=True)
    p.add_argument("--save_lps", default=None,
                   help="npz of per-token log-probs: plain, and the kNN-LM at the tuned T for every lambda")
    a = p.parse_args()

    dev = "cuda"
    model = load_rt_model(a.run, dev)
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    perm = np.random.default_rng(0).permutation(a.n)
    tune = np.sort(perm[:a.n // 2])
    test = np.sort(perm[a.n // 2:])
    T_scored = a.Q - a.prefix

    sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), a.store_tokens)
    keys_cpu, vals_cpu, projs = extract_store_keys(model, sw, a.spaces, dim=a.dim, dev=dev)

    eval_data = {}
    plain_win = {}
    for e, x in evals.items():
        base_lp, qkeys, targets = extract_eval_io(model, x, a.spaces, projs, a.prefix, dev=dev)
        eval_data[e] = (base_lp[:, a.prefix - 1:].reshape(-1), qkeys, targets)
        plain_win[e] = -base_lp[:, a.prefix - 1:].mean(axis=1)
        print(f"plain {e}: test={plain_win[e][test].mean():.4f} tune={plain_win[e][tune].mean():.4f}", flush=True)

    # Free model GPU memory before large key search
    del model
    torch.cuda.empty_cache()

    k_max = max(a.ks)
    results = {
        "config": vars(a),
        "plain_test": {e: float(plain_win[e][test].mean()) for e in a.evals},
        "sweeps": {},
    }
    lps = {f"{e}__plain": eval_data[e][0].reshape(a.n, T_scored).astype(np.float32) for e in a.evals}

    for sp in a.spaces:
        for metric in a.metrics:
            t0 = time.time()
            # Search top k_max once per eval set
            searched = {}
            for e in a.evals:
                d_all, i_all = search_batched(eval_data[e][1][sp], keys_cpu[sp], metric, k_max, dev=dev)
                # Compute hit matrix on CPU (n_q, k_max) bool
                yi = vals_cpu[i_all]  # (n_q, k_max)
                tgt = torch.as_tensor(eval_data[e][2], dtype=torch.int32)[:, None]
                hit = (yi == tgt)
                searched[e] = (d_all.numpy().astype(np.float32), hit.numpy())
            # Median top-1 distance on tune_eval tuning windows
            d_tune_top1 = searched[a.tune_eval][0][:, 0].reshape(a.n, T_scored)[tune]
            scale = float(max(np.median(d_tune_top1), 1e-4))
            print(f"[{sp}/{metric}] searched k={k_max} in {time.time() - t0:.1f}s (scale={scale:.4f})", flush=True)

            # Evaluate every k in a.ks
            for k in a.ks:
                # Find best (T, lam) on tune_eval tuning half
                best_cfg = None
                best_tune_nll = float("inf")
                d_te, hit_te = searched[a.tune_eval]
                d_k = d_te[:, :k]
                h_k = hit_te[:, :k]
                p_lm_te = np.exp(eval_data[a.tune_eval][0]).astype(np.float64)
                for T in a.temps:
                    logits = -d_k / (T * scale)
                    logits -= logits.max(axis=1, keepdims=True)
                    w = np.exp(logits)
                    w /= w.sum(axis=1, keepdims=True)
                    p_knn = (w * h_k).sum(axis=1)
                    for lam in a.lams:
                        lp = np.log((1.0 - lam) * p_lm_te + lam * p_knn + 1e-30)
                        wnll = window_nll_from_flat(lp, a.n, T_scored)[tune].mean()
                        if wnll < best_tune_nll:
                            best_tune_nll = float(wnll)
                            best_cfg = {"T": T, "lam": lam}

                # Evaluate best_cfg on all evals (test half) with paired CI
                row = {"k": k, "best_cfg": best_cfg, "scale": scale, "tune_nll": best_tune_nll}
                for e in a.evals:
                    d_e, hit_e = searched[e]
                    d_k = d_e[:, :k]
                    h_k = hit_e[:, :k]
                    logits = -d_k / (best_cfg["T"] * scale)
                    logits -= logits.max(axis=1, keepdims=True)
                    w = np.exp(logits)
                    w /= w.sum(axis=1, keepdims=True)
                    p_knn = (w * h_k).sum(axis=1)
                    p_lm_e = np.exp(eval_data[e][0]).astype(np.float64)
                    lp = np.log((1.0 - best_cfg["lam"]) * p_lm_e + best_cfg["lam"] * p_knn + 1e-30)
                    wnll = window_nll_from_flat(lp, a.n, T_scored)
                    row[e] = paired_ci(wnll[test], plain_win[e][test])
                    row[e]["window_nll"] = wnll.tolist()
                    if a.save_lps:
                        for lam in a.lams:
                            lp_l = np.log((1.0 - lam) * p_lm_e + lam * p_knn + 1e-30)
                            lps[f"{e}__{sp}__{metric}__k{k}__lam{lam}"] = lp_l.reshape(a.n, T_scored).astype(np.float32)
                        lps[f"{e}__{sp}__{metric}__k{k}__top1"] = d_e[:, 0].reshape(a.n, T_scored).astype(np.float32)
                key_name = f"{sp}__{metric}__k{k}"
                results["sweeps"][key_name] = row
                summary = "  ".join(f"{e}:{row[e]['diff']:+.4f}" for e in a.evals)
                print(f"  {key_name:30s} T={best_cfg['T']:4g} lam={best_cfg['lam']:4g} | {summary}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    if a.save_lps:
        np.savez(a.save_lps, **lps)
        print("wrote", a.save_lps, flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
