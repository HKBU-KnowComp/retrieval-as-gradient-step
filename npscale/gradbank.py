"""Document-level gradient bank (ReGrad-style, Su et al. 2026) versus token-level gradient memory.

ReGrad stores one language-modeling gradient per document and, at inference, applies the sum of the
retrieved documents' gradients as a temporary weight update. Its meta-learning stage needs QA labels,
so here the bank holds the raw gradients of the frozen model, on the same layers and the same 20M
News-2026 store as gradient memory. For every evaluation window the 64-token prefix retrieves the
top-16 MiniLM documents (256-token store windows, as for MoRS and TTT-NN); their o_proj gradients
Delta W_d = sum_t b_t a_t^T are exactly what a precomputed bank would hold, and the top-K sum is
applied to the whole window:

    out_l(a) <- out_l(a) - c * rms_out_l * (S_K a) / r_{l,K},   S_K = sum_{d<K} Delta W_d.

r_{l,K} is one global scale per layer and K (median over the news tuning windows), so c is a fixed
step size as in ReGrad; the ``pw`` variant instead rescales every window to unit RMS. ``lora16``
restricts the update to a random rank-16 input subspace (the B-gradient of a LoRA with fixed A),
matching ReGrad's low-rank storage.

    NPSCALE_TOKENIZER=qwen3 CUDA_VISIBLE_DEVICES=0 python -m npscale.gradbank run --evals news2026_val
    NPSCALE_TOKENIZER=qwen3 python -m npscale.gradbank report
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .grad_memory import module_of
from .realtext import RT, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q
from .tok import SP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "runs", "qwen3_1.7B_base", "gradbank")
EVALS = ("news2026_val", "fineweb_val", "code_val")
N_EVAL, Q, PREFIX, DOC_LEN = 512, 257, 64, 256
LAYERS5 = (2, 9, 16, 23, 27)
KS = (1, 4, 16)
CS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
VARIANTS = {
    "l9_full": {"layers": (9,), "proj": None, "norm": "global"},
    "l9_lora16": {"layers": (9,), "proj": 16, "norm": "global"},
    "l9_full_pw": {"layers": (9,), "proj": None, "norm": "window"},
    "5l_full": {"layers": LAYERS5, "proj": None, "norm": "global"},
}


def retrieve_docs(queries, k, dev):
    from .rt_retrieval import DenseEncoder, DocRetriever, decode
    encoder = DenseEncoder(dev)
    index = DocRetriever("news2026_20M.npz", encoder, DOC_LEN, 0, dev)
    n_docs = int(index.n_windows)
    q = encoder(decode(queries[:, :PREFIX]), keep_end=True)
    ids = index.search(q, k)
    win = index.windows(ids.reshape(-1), DOC_LEN).reshape(len(queries), k, DOC_LEN)
    index.release()
    del encoder
    torch.cuda.empty_cache()
    return np.asarray(win, np.int64), n_docs


def doc_gradients(model, mods, docs, dev, chunk=8):
    """-> {layer: (k, d_out, d_in) fp32} per-document sum_t b_t a_t^T of the frozen model."""
    parts = [_doc_gradients(model, mods, docs[s:s + chunk], dev) for s in range(0, len(docs), chunk)]
    return {l: torch.cat([p[l] for p in parts]) for l in mods}


def _doc_gradients(model, mods, docs, dev):
    xb = torch.as_tensor(docs, device=dev)
    inp, tgt = xb[:, :-1], xb[:, 1:]
    mask = (tgt != SP["pad"]) & (inp != SP["pad"])
    cap = {}
    first = min(mods)

    def hook(layer):
        def f(m, i, o):
            if layer == first:
                o = o.detach().requires_grad_()
            else:
                o.retain_grad()
            cap[layer] = (i[0].detach(), o)
            return o
        return f

    hs = [mods[l].register_forward_hook(hook(l)) for l in mods]
    try:
        for scale in (1024.0, 16.0, 1.0, 1 / 16):
            cap.clear()
            with _autocast(dev):
                lg = model(inp)
            ce = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none")
            loss = (ce * mask.reshape(-1).float()).sum()
            (loss * scale).backward()
            grads = {l: cap[l][1].grad.float() / scale for l in mods}
            if all(torch.isfinite(g).all() for g in grads.values()):
                break
    finally:
        for h in hs:
            h.remove()
    m = mask.unsqueeze(-1).float()
    return {l: torch.einsum("kto,kti->koi", grads[l] * m, cap[l][0].float() * m) for l in mods}


@torch.no_grad()
def layer_inputs(model, mods, x, dev):
    cap = {}
    hs = [mods[l].register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, i[0].detach().float()))
          for l in mods]
    try:
        with _autocast(dev):
            model(torch.as_tensor(x[None, :-1], device=dev))
    finally:
        for h in hs:
            h.remove()
    return {l: cap[l][0] for l in mods}


@torch.no_grad()
def score(model, mods, x, upd, cs, dev):
    """Log-probs of window x under out_l += -c_j * U_l(a) for each step size c_j (one batch row each).
    upd: {layer: (S (d_out, d_in), coef)} with Delta = -c_j * coef * a @ S^T."""
    B = len(cs)
    cvec = torch.as_tensor(cs, device=dev, dtype=torch.float32)[:, None, None]

    def hook(layer):
        S, coef = upd[layer]

        def f(m, i, o):
            d = (i[0].float() @ S.T) * (coef * cvec)
            return o - d.to(o.dtype)
        return f

    hs = [mods[l].register_forward_hook(hook(l)) for l in upd]
    try:
        xb = torch.as_tensor(np.repeat(x[None], B, 0), device=dev)
        with _autocast(dev):
            lg = model(xb[:, :-1])
        lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2)
    finally:
        for h in hs:
            h.remove()
    lp[:, :PREFIX - 1] = float("nan")
    return lp.cpu().numpy().astype(np.float32)


def window_updates(G, P, variant, K):
    v = VARIANTS[variant]
    out = {}
    for l in v["layers"]:
        S = G[l][:K].sum(0)
        if v["proj"]:
            S = S @ P
        out[l] = S
    return out


@torch.no_grad()
def score_plain(model, x, dev, bs=32):
    out = np.full((len(x), Q - 1), np.nan, np.float32)
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s:s + bs], device=dev)
        with _autocast(dev):
            lg = model(xb[:, :-1])
        lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2)
        lp[:, :PREFIX - 1] = float("nan")
        out[s:s + bs] = lp.cpu().numpy()
    return out


def _setup(dev):
    os.makedirs(OUT_DIR, exist_ok=True)
    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    mods = {l: module_of(model, l, "o") for l in LAYERS5}
    d_in = mods[9].in_features
    g = torch.Generator().manual_seed(0)
    A = torch.linalg.qr(torch.randn(d_in, 16, generator=g))[0].T.to(dev)
    return model, mods, A.T @ A


def compute_scales(a):
    dev = "cuda"
    from .cheap_pilot import get_splits
    tune, _, _ = get_splits()
    model, mods, P = _setup(dev)
    x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES["news2026_val"])), N_EVAL, Q)[0]
    docs, n_docs = retrieve_docs(x, max(KS), dev)
    print(f"scales: retrieved top-{max(KS)} of {n_docs:,} store documents", flush=True)
    t0 = time.time()
    xs_t = x[tune]
    outs = {l: [] for l in LAYERS5}
    hs = [mods[l].register_forward_hook(lambda m, i, o, l=l: outs[l].append(o.detach().float().pow(2).mean().sqrt()))
          for l in LAYERS5]
    with torch.no_grad():
        for s in range(0, len(xs_t), 16):
            with _autocast(dev):
                model(torch.as_tensor(xs_t[s:s + 16, :-1], device=dev))
    for h in hs:
        h.remove()
    ro = {l: float(torch.stack(outs[l]).median()) for l in LAYERS5}
    acc = {(v, K, l): [] for v in VARIANTS for K in KS for l in VARIANTS[v]["layers"]}
    for j, i in enumerate(tune):
        G = doc_gradients(model, mods, docs[i], dev)
        ain = layer_inputs(model, mods, x[i], dev)
        for v in VARIANTS:
            for K in KS:
                for l, S in window_updates(G, P, v, K).items():
                    acc[(v, K, l)].append(float((ain[l] @ S.T).pow(2).mean().sqrt()))
        del G
        if (j + 1) % 64 == 0:
            print(f"scales {j + 1}/{len(tune)} {time.time() - t0:.0f}s", flush=True)
    rms = {f"{v}|{K}|{l}": float(np.median(vals)) for (v, K, l), vals in acc.items()}
    path = os.path.join(OUT_DIR, "scales.json")
    json.dump({"n_docs": n_docs, "ro": {str(l): r for l, r in ro.items()}, "rms": rms,
               "sec": time.time() - t0}, open(path, "w"), indent=1)
    print(f"wrote {path} in {time.time() - t0:.0f}s", flush=True)


def _needed_cs(v, K, news_path, tune):
    if not os.path.exists(news_path):
        return list(range(len(CS)))
    from .clusterbma import fixed_share_logprobs
    from .mors_equal_flop import wnll
    nd = np.load(news_path)
    arr, base = nd[f"{v}__K{K}"], nd["plain"]
    tn_a = [float(wnll(arr[j], tune).mean()) for j in range(len(CS))]
    tn_m = [float(wnll(fixed_share_logprobs(np.stack([base, arr[j].astype(np.float64)]), 0.01, np.log([0.5, 0.5])), tune).mean())
            for j in range(len(CS))]
    return sorted({int(np.argmin(tn_a)), int(np.argmin(tn_m))})


def run(a):
    dev = "cuda"
    from .cheap_pilot import get_splits
    tune, test, _ = get_splits()
    model, mods, P = _setup(dev)
    sc = json.load(open(os.path.join(OUT_DIR, "scales.json")))
    n_docs = int(sc["n_docs"])
    ro = {int(l): float(v) for l, v in sc["ro"].items()}
    rms = {(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])): float(v) for k, v in sc["rms"].items()}

    for e in a.evals:
        t1 = time.time()
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0]
        docs, _ = retrieve_docs(x, max(KS), dev)
        plain = score_plain(model, x, dev)
        lps = {(v, K): np.full((len(CS), N_EVAL, Q - 1), np.nan, np.float16) for v in VARIANTS for K in KS}
        rows = list(range(N_EVAL)) if e == "news2026_val" else list(test)
        news_path = os.path.join(OUT_DIR, "news2026_val.npz")
        c_idx = {(v, K): (list(range(len(CS))) if e == "news2026_val" else _needed_cs(v, K, news_path, tune))
                 for v in VARIANTS for K in KS}
        for step, i in enumerate(rows):
            G = doc_gradients(model, mods, docs[i], dev)
            ain = layer_inputs(model, mods, x[i], dev)
            for v, cfg in VARIANTS.items():
                for K in KS:
                    Ss = window_updates(G, P, v, K)
                    upd = {}
                    for l, S in Ss.items():
                        r = rms[(v, K, l)] if cfg["norm"] == "global" else \
                            float((ain[l] @ S.T).pow(2).mean().sqrt().clamp(min=1e-30))
                        upd[l] = (S, ro[l] / max(r, 1e-30))
                    js = c_idx[(v, K)]
                    lps[(v, K)][js, i] = score(model, mods, x[i], upd, [CS[j] for j in js], dev)
            del G
            if (step + 1) % 32 == 0:
                print(f"{e} {step + 1}/{len(rows)} {time.time() - t1:.0f}s", flush=True)
        np.savez(os.path.join(OUT_DIR, f"{e}.npz"), plain=plain,
                 **{f"{v}__K{K}": arr for (v, K), arr in lps.items()})
        json.dump({"n_docs": n_docs, "ro": ro, "rms": sc["rms"],
                   "cs": CS, "ks": KS, "variants": VARIANTS, "sec": time.time() - t1},
                  open(os.path.join(OUT_DIR, f"{e}.json"), "w"), indent=1)
        print(f"wrote {e} in {time.time() - t1:.0f}s", flush=True)


def report(a):
    from .cheap_pilot import get_splits
    from .clusterbma import fixed_share_logprobs
    from .mors_equal_flop import wnll
    tune, test, clean = get_splits()
    D = {e: np.load(os.path.join(OUT_DIR, f"{e}.npz")) for e in EVALS}
    meta = json.load(open(os.path.join(OUT_DIR, "news2026_val.json")))
    n_docs = meta["n_docs"]
    res = {"n_docs": n_docs, "base": {}, "rows": {}}
    for e in EVALS:
        res["base"][e] = float(wnll(D[e]["plain"], test).mean())
    res["base"]["clean"] = float(wnll(D["news2026_val"]["plain"], clean).mean())

    def mix(lp, base):
        return fixed_share_logprobs(np.stack([base, lp.astype(np.float64)]), 0.01, np.log([0.5, 0.5]))

    for v in VARIANTS:
        for K in KS:
            key = f"{v}__K{K}"
            arr = {e: D[e][key] for e in EVALS}
            for mode in ("alone", "mors"):
                f = (lambda lp, e: lp) if mode == "alone" else (lambda lp, e: mix(lp, D[e]["plain"]))
                tn = [float(wnll(f(arr["news2026_val"][j], "news2026_val"), tune).mean()) for j in range(len(CS))]
                j = int(np.argmin(tn))
                row = {"c": CS[j], "tune": tn[j]}
                for e in EVALS:
                    lp = f(arr[e][j], e)
                    row[e] = float(wnll(lp, test).mean())
                    if e == "news2026_val":
                        row["clean"] = float(wnll(lp, clean).mean())
                res["rows"][f"{key}__{mode}"] = row
                print(f"{key:18s} {mode:5s} c={CS[j]:<5} all={row['news2026_val']:.3f} clean={row['clean']:.3f} "
                      f"fw={row['fineweb_val']:.3f} code={row['code_val']:.3f}", flush=True)
    out = os.path.join(OUT_DIR, "report.json")
    json.dump(res, open(out, "w"), indent=1)
    print("base", json.dumps({k: round(v, 3) for k, v in res["base"].items()}), "->", out)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scales")
    r = sub.add_parser("run")
    r.add_argument("--evals", nargs="+", choices=EVALS, default=list(EVALS))
    sub.add_parser("report")
    a = p.parse_args()
    {"scales": compute_scales, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
