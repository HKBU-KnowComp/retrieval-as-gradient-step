"""Why does kNN-LM generalize worse than a gradient step on the same text? An ablation ladder.

In the kernel regime, one gradient step on stored pairs (x_i, y_i) changes the logits of a query x by
    dz(x) = eta * sum_i K(x, x_i) (1_{y_i} - p(.|x_i)),
and when the update reaches the final hidden state h, dz = W dh with dh ~ sum_i K_h(x, x_i) W^T (1_{y_i} - p_i),
so the change spreads to tokens with similar output embeddings (W W^T). kNN-LM differs in three ways:
its value is the one-hot next token (not the residual 1_y - p), it mixes in probability space (not
logits), and it never spreads to other tokens. With the kNN-LM neighbours and weights held fixed,
each variant changes one of these:

    knn         (1 - lam) p_LM + lam p_kNN                                 (kNN-LM)
    onehot      z + beta * sum_i w_i 1_{y_i}                               (logit space)
    residual    z + beta * sum_i w_i (1_{y_i} - p_i)                       (+ residual value)
    spread      z + beta * W sum_i w_i e_{y_i} / s                         (+ spreading, one-hot value)
    resspread   z + beta * W sum_i w_i (e_{y_i} - sum_v p_i(v) e_v) / s    (gradient-step form)

w = softmax(-d / (T * median top-1 distance)); p_i is the model's top-``topk`` distribution at store
position i (renormalized mass is dropped beyond it); e_v are output embeddings, s their mean squared
norm. Per-token log-probs of every (variant, strength, temperature) are saved; strengths and
temperatures are chosen on the tuning half of the windows and reported on the test half
(analysis/residual_knn_summary.py).

    python -m npscale.residual_knn --run qwen3_1.7B_base --stores wiki20M code20M --out runs/X/residual_knn.npz
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .realtext import RT, SP, TokenStore, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, store_windows

VARIANTS = ("onehot", "residual", "spread", "resspread")


def output_matrix(model):
    return (model.hf.lm_head.weight if hasattr(model, "hf") else model.head.weight).detach()


class ResidualStore(TokenStore):
    """TokenStore that also keeps the model's top-``topk`` next-token distribution at every key."""

    def __init__(self, model, windows, topk=16, dev="cuda", host=False):
        super().__init__(model, windows, dev=dev, host=host)
        per = windows.shape[1] - 1
        n = len(windows) * per
        self.top_i = torch.empty(n, topk, dtype=torch.int32, device=dev)
        self.top_p = torch.empty(n, topk, dtype=torch.float16, device=dev)
        bs = 8 if getattr(model.cfg, "hf", False) else 32
        with torch.no_grad():
            for s in range(0, len(windows), bs):
                xb = torch.as_tensor(windows[s:s + bs], device=dev)
                with _autocast(dev):
                    lg = model(xb[:, :-1])
                p, i = F.softmax(lg.float(), -1).topk(topk, dim=-1)
                a, e = s * per, (s + len(xb)) * per
                self.top_i[a:e] = i.reshape(-1, topk).int()
                self.top_p[a:e] = p.reshape(-1, topk).half()


@torch.no_grad()
def neighbours(model, store, x, k, bs=8, device="cuda"):
    hs = []
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s:s + bs], device=device)
        with _autocast(device):
            _, h = model(xb[:, :-1], return_hidden=True)
        hs.append(h.half())
    h = torch.cat(hs)
    dist, idx = store.search(h.reshape(-1, h.shape[-1]), k)
    return dist.view(len(x), -1, k), idx.view(len(x), -1, k)


@torch.no_grad()
def variant_lps(model, store, x, dist, idx, prefix, temps, betas, lams, bs=4, device="cuda", chunk=256):
    """{name: (n, Q-1) float16 log-probs of the target} for plain, kNN-LM and every logit variant."""
    W = output_matrix(model).float()
    s_norm = (W ** 2).sum(1).mean()
    scale = dist[..., 0].float().median().clamp(min=1e-3)
    n, P, k = idx.shape
    out = {}

    def put(name, s, lp):
        if name not in out:
            out[name] = np.full((n, P), np.nan, np.float16)
        lp = lp.cpu().numpy()
        lp[:, :prefix - 1] = np.nan
        out[name][s:s + len(lp)] = lp

    for s in range(0, n, bs):
        xb = torch.as_tensor(x[s:s + bs], device=device)
        with _autocast(device):
            z = model(xb[:, :-1]).float()
        B, _, V = z.shape
        z = z.reshape(-1, V)
        y = xb[:, 1:].reshape(-1)
        d = dist[s:s + bs].reshape(-1, k).float()
        ii = idx[s:s + bs].reshape(-1, k).to(store.vals.device)
        yi = store.vals[ii].long().to(device)
        ti = store.top_i[ii].long().to(device)
        tp = store.top_p[ii].float().to(device)
        base = F.log_softmax(z, -1)
        put("plain", s, base.gather(1, y[:, None]).squeeze(1).view(B, -1))
        hit = (yi == y[:, None]).float()
        for T in temps:
            w = F.softmax(-d / (T * scale), -1)
            pk = (w * hit).sum(-1)
            for lam in lams:
                lp = torch.log((1 - lam) * base.gather(1, y[:, None]).squeeze(1).exp() + lam * pk + 1e-30)
                put(f"knn_T{T}_l{lam}", s, lp.view(B, -1))
            # sparse logit updates: one-hot part on neighbour tokens, residual part on their top-k
            one = torch.zeros_like(z).scatter_add_(1, yi, w)
            res = one.clone().scatter_add_(1, ti.reshape(len(z), -1), -(w[..., None] * tp).reshape(len(z), -1))
            # spread: hidden-space direction, through the output embeddings
            u1 = torch.zeros(len(z), W.shape[1], device=device)
            ur = torch.zeros_like(u1)
            for c in range(0, len(z), chunk):
                sl = slice(c, c + chunk)
                e_y = W[yi[sl]]                                   # (c, k, d)
                e_bar = torch.einsum("ckt,cktd->ckd", tp[sl], W[ti[sl]])
                u1[sl] = torch.einsum("ck,ckd->cd", w[sl], e_y)
                ur[sl] = torch.einsum("ck,ckd->cd", w[sl], e_y - e_bar)
            sp1 = (u1 @ W.T) / s_norm
            spr = (ur @ W.T) / s_norm
            for name, dz in (("onehot", one), ("residual", res), ("spread", sp1), ("resspread", spr)):
                for beta in betas:
                    lp = F.log_softmax(z + beta * dz, -1).gather(1, y[:, None]).squeeze(1)
                    put(f"{name}_T{T}_b{beta}", s, lp.view(B, -1))
            del one, res, sp1, spr, u1, ur
    return out


@torch.no_grad()
def doc_knn_lps(model, x, docs, prefix, k, temps, betas, lams, topk=16, device="cuda"):
    """kNN restricted to the tokens of each query's own retrieved documents (``docs``: (n, K, L) token
    windows, the documents the in-context strategy reads): {name: (n, Q-1) float16 log-probs}."""
    W = output_matrix(model).float()
    s_norm = (W ** 2).sum(1).mean()
    pad = SP["pad"]
    n, P = x.shape[0], x.shape[1] - 1
    out = {}

    def put(name, i, lp):
        if name not in out:
            out[name] = np.full((n, P), np.nan, np.float16)
        lp = lp.cpu().numpy()
        lp[:prefix - 1] = np.nan
        out[name][i] = lp

    for i in range(n):
        db = torch.as_tensor(docs[i], device=device)
        with _autocast(device):
            dl, dh = model(db[:, :-1], return_hidden=True)
        dy = db[:, 1:].reshape(-1)
        valid = (dy != pad) & (db[:, :-1].reshape(-1) != pad)
        keys = dh.reshape(-1, dh.shape[-1]).float()[valid]
        vals = dy[valid]
        tp, ti = F.softmax(dl.float().reshape(-1, dl.shape[-1])[valid], -1).topk(topk, dim=-1)
        del dl
        xb = torch.as_tensor(x[i:i + 1], device=device)
        with _autocast(device):
            z, h = model(xb[:, :-1], return_hidden=True)
        z, h, y = z[0].float(), h[0].float(), xb[0, 1:]
        kk = min(k, len(keys))
        d2 = torch.cdist(h, keys) ** 2
        dist, idx = d2.topk(kk, dim=1, largest=False)
        scale = dist[prefix - 1:, 0].median().clamp(min=1e-3)
        yi, nti, ntp = vals[idx], ti[idx], tp[idx]
        base = F.log_softmax(z, -1)
        put("plain", i, base.gather(1, y[:, None]).squeeze(1))
        hit = (yi == y[:, None]).float()
        for T in temps:
            w = F.softmax(-dist / (T * scale), -1)
            pk = (w * hit).sum(-1)
            pl = base.gather(1, y[:, None]).squeeze(1).exp()
            for lam in lams:
                put(f"knn_T{T}_l{lam}", i, torch.log((1 - lam) * pl + lam * pk + 1e-30))
            one = torch.zeros_like(z).scatter_add_(1, yi, w)
            res = one.clone().scatter_add_(1, nti.reshape(len(z), -1), -(w[..., None] * ntp).reshape(len(z), -1))
            e_bar = torch.einsum("ckt,cktd->ckd", ntp, W[nti])
            spr = (torch.einsum("ck,ckd->cd", w, W[yi] - e_bar) @ W.T) / s_norm
            for name, dz in (("onehot", one), ("residual", res), ("resspread", spr)):
                for beta in betas:
                    put(f"{name}_T{T}_b{beta}", i, F.log_softmax(z + beta * dz, -1).gather(1, y[:, None]).squeeze(1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stores", nargs="+", choices=list(STORE_PATHS), required=True)
    p.add_argument("--evals", nargs="+", choices=list(EVAL_FILES), default=["fineweb_val", "wikipedia_val", "code_val"])
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--knn_k", type=int, default=32)
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--topk", type=int, default=16)
    p.add_argument("--temps", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    p.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5, 1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--lams", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5])
    p.add_argument("--host_store", action="store_true")
    p.add_argument("--doc_knn", action="store_true",
                   help="kNN over each query's 16 dense-retrieved documents instead of the whole store")
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    saved, timing = {}, {}
    if a.doc_knn:
        from .rt_retrieval import DenseEncoder, DocRetriever, decode
        encoder = DenseEncoder(dev)
        for sname in a.stores:
            retr = DocRetriever(STORE_PATHS[sname], encoder, a.L, 0, dev)
            for e, x in evals.items():
                t0 = time.time()
                ids = retr.search(encoder(decode(x[:, :a.prefix]), keep_end=True), a.K)
                docs = np.stack([retr.windows(ids[:, j], a.L) for j in range(a.K)], 1)
                lps = doc_knn_lps(model, x, docs, a.prefix, a.knn_k, a.temps, a.betas, a.lams, a.topk, dev)
                for name, v in lps.items():
                    saved[f"{e}__{sname}@docs__{name}"] = v
                plain = float(-np.nanmean(lps["plain"].astype(np.float32)))
                best = {v: float(min(-np.nanmean(lps[k].astype(np.float32)) for k in lps if k.startswith(v + "_T")))
                        for v in ("knn", "onehot", "residual", "resspread")}
                print(e, sname, "docs", f"plain {plain:.4f}", json.dumps({k: round(b - plain, 4) for k, b in best.items()}),
                      f"{time.time() - t0:.0f}s", flush=True)
            retr.release()
        np.savez(a.out, **saved)
        json.dump({"run": a.run, "config": vars(a)}, open(a.out.replace(".npz", ".json"), "w"), indent=1)
        return
    for sname in a.stores:
        t0 = time.time()
        store = ResidualStore(model, store_windows(load_corpus(os.path.join(RT, STORE_PATHS[sname])), a.knn_store_tokens),
                              a.topk, dev, a.host_store)
        timing[f"store/{sname}"] = time.time() - t0
        for e, x in evals.items():
            t0 = time.time()
            dist, idx = neighbours(model, store, x, a.knn_k, device=dev)
            lps = variant_lps(model, store, x, dist, idx, a.prefix, a.temps, a.betas, a.lams, device=dev)
            for name, v in lps.items():
                saved[f"{e}__{sname}__{name}"] = v
            timing[f"eval/{sname}/{e}"] = time.time() - t0
            plain = float(-np.nanmean(lps["plain"].astype(np.float32)))
            best = {v: float(min(-np.nanmean(lps[k].astype(np.float32)) for k in lps if k.startswith(v + "_T")))
                    for v in ("knn",) + VARIANTS}
            print(e, sname, f"plain {plain:.4f}", json.dumps({k: round(b - plain, 4) for k, b in best.items()}),
                  f"{time.time() - t0:.0f}s", flush=True)
        del store
        torch.cuda.empty_cache()
    np.savez(a.out, **saved)
    json.dump({"run": a.run, "config": vars(a), "timing": timing}, open(a.out.replace(".npz", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
