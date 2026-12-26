"""Test-time training on retrieved neighbors (Hardt and Sun, 2024), matched to our windows.

For each evaluation window the prefix retrieves 8 MiniLM passages. One or three SGD steps
are taken on those passages (either layer-9 o_proj alone, or every weight), the window is
scored, and the weights are restored. The step size is chosen on the news tuning half.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.tttnn \
        --out runs/qwen3_1.7B_base/tttnn_news2026.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .grad_memory import module_of
from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q, paired_ci
from .tok import SP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "runs", "qwen3_1.7B_base")


def wnll(lp, rows):
    lp = np.asarray(lp, np.float64)[rows]
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0.0).sum(1) / np.maximum(m.sum(1), 1)


def neighbor_tokens(store_file, queries, k, dev, cap=1536):
    from .rt_retrieval import DenseEncoder, DocRetriever, decode
    encoder = DenseEncoder(dev)
    index = DocRetriever(store_file, encoder, 256, 0, dev)
    q = encoder(decode(queries[:, :64]), keep_end=True)
    ids = index.search(q, k)
    win = index.windows(ids.reshape(-1), 256).reshape(len(queries), k, 256)
    index.release()
    del encoder
    torch.cuda.empty_cache()
    rows = []
    for i in range(len(win)):
        toks = np.concatenate([r[r != SP["pad"]] for r in win[i]])
        rows.append(toks[:cap].astype(np.int64))
    return rows


def score_window(model, window, dev):
    xb = torch.as_tensor(window[:257][None], device=dev)
    with torch.autocast("cuda", dtype=torch.float16):
        lg = model(xb[:, :-1])
    lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2)[0]
    lp[:63] = float("nan")
    return lp.detach().cpu().numpy()


def sgd_steps(model, params, tokens, steps, lr, dev):
    # fp16 weights round away an update of this size. The step is accumulated in fp32;
    # autocast still runs the matmul in fp16.
    for p_ in params:
        if p_.dtype != torch.float32:
            p_.data = p_.data.float()
    # A full-model backward on the neighbor text does not fit in fp32 activations.
    if sum(p_.numel() for p_ in params) > 10_000_000 and hasattr(model, "hf"):
        model.hf.gradient_checkpointing_enable()
        model.hf.config.use_cache = False
    xb = torch.as_tensor(tokens[None], device=dev)
    opt = torch.optim.SGD(params, lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(xb[:, :-1])
        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
        loss.backward()
        if not getattr(sgd_steps, "logged", False):
            g = sum(float(p_.grad.detach().float().norm()) for p_ in params if p_.grad is not None)
            print(f"grad_norm {g:.4f}", flush=True)
            sgd_steps.logged = True
        opt.step()
    model.eval()


def run_mode(model, params, backup, windows, neighbors, steps, lr, dev):
    out = np.full((len(windows), windows.shape[1] - 1), np.nan, np.float32)
    t0 = time.time()
    for i in range(len(windows)):
        if steps:
            sgd_steps(model, params, neighbors[i], steps, lr, dev)
        out[i] = score_window(model, windows[i], dev)
        if steps:
            with torch.no_grad():
                for p_, b in zip(params, backup):
                    p_.copy_(b)
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/{len(windows)} {time.time() - t0:.0f}s", flush=True)
    return out, (time.time() - t0) / len(windows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(RUN, "tttnn_news2026.json"))
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--lrs_layer", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3])
    p.add_argument("--lrs_full", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4])
    p.add_argument("--modes", nargs="+", default=["layer9", "full"])
    a = p.parse_args()
    dev = "cuda"
    perm = np.random.default_rng(0).permutation(512)
    tune, test = np.sort(perm[:256]), np.sort(perm[256:])
    clean = None
    if os.path.exists("/tmp/news2026_overlaps_seed0.npy"):
        ov = np.load("/tmp/news2026_overlaps_seed0.npy")
        clean = test[ov[test] == 0.0]
    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), 512, 257)[0]
             for e in ("news2026_val", "fineweb_val", "code_val")}
    print("retrieving neighbors", flush=True)
    neigh = {e: neighbor_tokens("news2026_20M.npz", x, a.k, dev) for e, x in evals.items()}
    base = {}
    layer = module_of(model, 9, "o")
    layer_params = [layer.weight] + ([layer.bias] if layer.bias is not None else [])
    for p_ in layer_params:
        p_.requires_grad_(True)
    base_lp, _ = run_mode(model, layer_params, [], evals["news2026_val"], neigh["news2026_val"], 0, 0, dev)
    # plain scores of every eval (no step)
    plain = {}
    for e, x in evals.items():
        lp, sec = run_mode(model, layer_params, [], x, neigh[e], 0, 0, dev)
        plain[e] = lp
        print(f"plain {e} {sec * 1000:.1f} ms", flush=True)
    del base_lp

    res = {"config": vars(a), "modes": {}}
    if os.path.exists(a.out):
        prev = json.load(open(a.out))
        res["modes"] = {k: v for k, v in prev.get("modes", {}).items() if k not in a.modes}

    def evaluate(name, params, lrs):
        backup = [p_.detach().clone() for p_ in params]
        for p_ in params:
            p_.requires_grad_(True)
        best, best_nll = None, np.inf
        for lr in lrs:
            lp, sec = run_mode(model, params, backup, evals["news2026_val"][tune],
                               [neigh["news2026_val"][i] for i in tune], 1, lr, dev)
            nll = float(np.nanmean(-lp))
            print(f"{name} lr {lr} tune {nll:.4f} ({sec * 1000:.0f} ms)", flush=True)
            if nll < best_nll:
                best, best_nll = lr, nll
        row = {"lr": best, "tune_nll": best_nll}
        for steps in (1, 3):
            row[f"steps{steps}"] = {}
            for e, x in evals.items():
                lp, sec = run_mode(model, params, backup, x, neigh[e], steps, best, dev)
                rec = {"diff": paired_ci(wnll(lp, test), wnll(plain[e], test)), "ms": sec * 1000}
                if e == "news2026_val" and clean is not None:
                    rec["clean"] = paired_ci(wnll(lp, clean), wnll(plain[e], clean))
                # one step of training plus the scoring forward, in FLOPs of a dense model
                nparams = sum(p_.numel() for p_ in model.parameters())
                rec["train_tokens"] = float(np.mean([len(t) for t in neigh[e]]))
                rec["flops_per_query"] = float((6 * steps * rec["train_tokens"] + 2 * 256) * nparams)
                row[f"steps{steps}"][e] = rec
                print(name, steps, e, round(rec["diff"]["diff"], 4), f"{sec * 1000:.0f}ms", flush=True)
        for p_ in params:
            p_.requires_grad_(False)
        res["modes"][name] = row
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out, flush=True)

    if "layer9" in a.modes:
        evaluate("layer9", layer_params, a.lrs_layer)
    if "full" in a.modes:
        for p_ in model.parameters():
            p_.requires_grad_(True)
        evaluate("full", [p_ for p_ in model.parameters() if p_.requires_grad], a.lrs_full)


if __name__ == "__main__":
    main()
