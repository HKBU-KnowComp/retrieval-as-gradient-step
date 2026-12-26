"""Thoroughly tuned Test-Time Training on retrieved neighbors (TTT-NN; Hardt & Sun 2024) on News-2026.

Tunes learning rate independently for every (scope, optimizer, steps) combination on the 256 News-2026
tuning windows, then evaluates the best LR per (scope, optimizer, steps) on the 256 held-out test
windows (plus zero-overlap subset) of News-2026, FineWeb, and Code.

Scopes:
  - layer9 : layer-9 o_proj (SGD & AdamW, steps in {1, 3, 5})
  - lora16 : rank-16 LoRA on all 28 layers' attn+MLP (AdamW, steps in {1, 3, 5})
  - full   : all model weights (SGD & memory-efficient fp16-state AdamW, steps in {1, 3})

    NPSCALE_TOKENIZER=qwen3 python -u -m npscale.tttnn_sweep --scope layer9
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .cheap_pilot import get_splits
from .cpt_baselines import inject_lora
from .grad_memory import module_of
from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q, paired_ci
from .tttnn import neighbor_tokens, score_window, wnll

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "runs", "qwen3_1.7B_base", "tttnn_sweep")


def _step_fp16_adamw(params, state, lr, step_idx, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
    """In-place AdamW keeping m/v in fp16 so 1.7B full-model TTT fits comfortably on 32 GB V100."""
    bc1 = 1.0 - b1 ** step_idx
    bc2 = 1.0 - b2 ** step_idx
    for idx, p_ in enumerate(params):
        if p_.grad is None:
            continue
        g = p_.grad.detach().float()
        if idx not in state:
            state[idx] = (torch.zeros_like(p_, dtype=torch.float16), torch.zeros_like(p_, dtype=torch.float16))
        m16, v16 = state[idx]
        m = m16.float().mul_(b1).add_(g, alpha=1.0 - b1)
        v = v16.float().mul_(b2).addcmul_(g, g, value=1.0 - b2)
        m16.copy_(m.half())
        v16.copy_(v.half())
        if wd:
            p_.data.mul_(1.0 - lr * wd)
        denom = (v / bc2).sqrt_().add_(eps)
        p_.data.addcdiv_(m / bc1, denom, value=-lr)


def run_trajectory(model, params, backup_cpu, windows, neighbors, step_list, lr, opt_name, dev):
    """Run up to max(step_list) steps per window and score at each step in step_list."""
    max_s = max(step_list)
    want = set(step_list)
    lps = {s: np.full((len(windows), windows.shape[1] - 1), np.nan, np.float32) for s in step_list}
    times = {s: 0.0 for s in step_list}
    for p_ in params:
        if p_.dtype != torch.float32:
            p_.data = p_.data.float()
    if sum(p_.numel() for p_ in params) > 10_000_000 and hasattr(model, "hf"):
        model.hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.hf.config.use_cache = False

    t_all = time.time()
    for i in range(len(windows)):
        t0 = time.time()
        xb = torch.as_tensor(neighbors[i][None], device=dev)
        opt = None
        fp16_state = {}
        if opt_name == "sgd":
            opt = torch.optim.SGD(params, lr=lr, foreach=False)
        elif opt_name == "adamw":
            opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0, foreach=False)
        for st in range(1, max_s + 1):
            model.train()
            for p_ in params:
                p_.grad = None
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(xb[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if opt_name == "adamw16":
                _step_fp16_adamw(params, fp16_state, lr, st)
            else:
                opt.step()
            if st in want:
                model.eval()
                with torch.no_grad():
                    lps[st][i] = score_window(model, windows[i], dev)
                times[st] += time.time() - t0
        del opt, fp16_state
        with torch.no_grad():
            for p_, b in zip(params, backup_cpu):
                p_.copy_(b.to(dev, non_blocking=True))
        if (i + 1) % 64 == 0:
            print(f"    {i + 1}/{len(windows)} ({time.time() - t_all:.0f}s)", flush=True)
    return lps, {s: times[s] / len(windows) * 1000.0 for s in step_list}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["layer9", "lora16", "full"], required=True)
    p.add_argument("--k", type=int, default=8)
    a = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = "cuda"
    tune, test, clean = get_splits()
    # Map clean (indices in 0..511) to positions inside test (0..255)
    test_pos = {int(r): idx for idx, r in enumerate(test)}
    clean_in_test = np.array([test_pos[int(r)] for r in clean], dtype=np.int64)

    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)

    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), 512, 257)[0]
             for e in ("news2026_val", "fineweb_val", "code_val")}
    print(f"[{a.scope}] retrieving top-{a.k} neighbors", flush=True)
    neigh = {e: neighbor_tokens("news2026_20M.npz", x, a.k, dev) for e, x in evals.items()}

    # Plain test log-probs
    plain_test = {}
    with torch.no_grad():
        for e, x in evals.items():
            arr = np.full((len(test), x.shape[1] - 1), np.nan, np.float32)
            for idx, r in enumerate(test):
                arr[idx] = score_window(model, x[r], dev)
            plain_test[e] = arr
    print("plain test:", {e: round(float(wnll(plain_test[e], np.arange(len(test))).mean()), 4) for e in evals}, flush=True)

    # Configure parameter scope and (opt, steps, lrs) grid
    if a.scope == "layer9":
        layer = module_of(model, 9, "o")
        params = [layer.weight] + ([layer.bias] if layer.bias is not None else [])
        grid = [
            ("sgd", (1, 3, 5), [0.3, 1.0, 3.0, 10.0]),
            ("adamw", (1, 3, 5), [3e-4, 1e-3, 3e-3, 1e-2]),
        ]
    elif a.scope == "lora16":
        n_mod, n_train = inject_lora(model.hf, r=16, alpha=32.0)
        print(f"injected LoRA r=16: {n_mod} modules, {n_train:,} trainable params", flush=True)
        model.hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.hf.enable_input_require_grads()
        model.hf.config.use_cache = False
        params = [p_ for p_ in model.parameters() if p_.requires_grad]
        grid = [
            ("adamw", (1, 3, 5), [1e-4, 3e-4, 1e-3, 3e-3]),
        ]
    else:  # full
        params = list(model.parameters())
        grid = [
            ("sgd", (1, 3), [1e-4, 3e-4, 1e-3, 3e-3]),
            ("adamw16", (1, 3), [3e-6, 1e-5, 3e-5, 1e-4]),
        ]

    for p_ in params:
        p_.requires_grad_(True)
        if p_.dtype != torch.float32:
            p_.data = p_.data.float()
    backup_cpu = [p_.detach().cpu().clone() for p_ in params]

    res = {
        "scope": a.scope,
        "k": a.k,
        "base": {
            **{e: float(wnll(plain_test[e], np.arange(len(test))).mean()) for e in evals},
            "clean": float(wnll(plain_test["news2026_val"], clean_in_test).mean()),
        },
        "tuning": {},
        "results": {},
    }

    tune_x = evals["news2026_val"][tune]
    tune_n = [neigh["news2026_val"][i] for i in tune]
    out_path = os.path.join(OUT_DIR, f"{a.scope}.json")

    for opt_name, steps_list, lrs in grid:
        tune_table = {}
        for lr in lrs:
            print(f"  tune {a.scope} {opt_name} lr={lr} steps={steps_list}", flush=True)
            lps_t, ms_t = run_trajectory(model, params, backup_cpu, tune_x, tune_n, steps_list, lr, opt_name, dev)
            for st in steps_list:
                nll = float(wnll(lps_t[st], np.arange(len(tune))).mean())
                tune_table.setdefault(st, {})[lr] = nll
                print(f"    -> steps={st} tune_nll={nll:.4f} ({ms_t[st]:.0f} ms/q)", flush=True)
        res["tuning"][opt_name] = {str(st): {str(k): v for k, v in d.items()} for st, d in tune_table.items()}

        # Group steps that share the same best_lr so we reuse one trajectory on test!
        by_lr = {}
        for st in steps_list:
            best_lr = min(lrs, key=lambda lr: tune_table[st][lr])
            by_lr.setdefault(best_lr, []).append(st)

        for best_lr, sts in by_lr.items():
            print(f"  TEST {a.scope} {opt_name} best_lr={best_lr} steps={sts}", flush=True)
            for st in sts:
                res["results"][f"{opt_name}_s{st}"] = {"opt": opt_name, "steps": st, "lr": best_lr,
                                                       "tune_nll": tune_table[st][best_lr]}
            for e, x in evals.items():
                tx = x[test]
                tn = [neigh[e][i] for i in test]
                lps_e, ms_e = run_trajectory(model, params, backup_cpu, tx, tn, sts, best_lr, opt_name, dev)
                idx_all = np.arange(len(test))
                for st in sts:
                    rec = {
                        "nll": float(wnll(lps_e[st], idx_all).mean()),
                        "diff": paired_ci(wnll(lps_e[st], idx_all), wnll(plain_test[e], idx_all)),
                        "ms": ms_e[st],
                    }
                    if e == "news2026_val":
                        rec["clean_nll"] = float(wnll(lps_e[st], clean_in_test).mean())
                        rec["clean"] = paired_ci(wnll(lps_e[st], clean_in_test), wnll(plain_test[e], clean_in_test))
                    res["results"][f"{opt_name}_s{st}"][e] = rec
                    extra = f" clean={rec['clean_nll']:.3f}" if e == "news2026_val" else ""
                    print(f"    TEST {opt_name} s={st} {e}: {rec['nll']:.3f} ({rec['diff']['diff']:+.4f}){extra} {ms_e[st]:.0f}ms",
                          flush=True)
            json.dump(res, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
