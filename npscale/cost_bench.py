"""Compute cost of datastore adaptation on the 20M-token News-2026 store (Qwen3-1.7B, one V100).

``gm``: build gradient memory at the given layers and time it. With ``--ring`` the keys and values
are written into a fixed ring buffer instead of a full store, which does the same GPU work and
host copies while fitting five layers in host memory. Without it, the layer-9 store is kept and the
online cost of scoring the 512 News-2026 validation windows is timed as a deployed single-pass
forward hook (key, exact top-64 cosine search over GPU-resident keys, value gather, injection), for
one layer and for five layers. Every one of the five lookups uses the layer-9 keys and values,
which have the same shapes as the stores of the other o_proj layers.

``retrieval``: time a fresh MiniLM document index, document scoring (query encoding, search, 16
[document; query] passes), the kNN-LM key store, and kNN-LM scoring, all on News-2026.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.cost_bench gm --targets 9o \
        --out runs/qwen3_1.7B_base/cost/gm_9o.json
    NPSCALE_TOKENIZER=qwen3 python -m npscale.cost_bench gm --targets 2o 9o 16o 23o 27o --ring \
        --out runs/qwen3_1.7B_base/cost/gm_5l_build.json
    NPSCALE_TOKENIZER=qwen3 python -m npscale.cost_bench retrieval \
        --out runs/qwen3_1.7B_base/cost/retrieval.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import grad_memory_multi as gmm
from .knnlm import l2_topk
from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, store_windows

N_EVAL, Q, PREFIX = 512, 257, 64


def _sync():
    torch.cuda.synchronize()


def timed(fn):
    _sync()
    t0 = time.perf_counter()
    out = fn()
    _sync()
    return out, time.perf_counter() - t0


class RingTarget(gmm.Target):
    """A Target whose key/value buffers hold only the last ``ring`` tokens."""
    ring = 1 << 20

    def __init__(self, model, name, n, dim, key_norm, val_dtype, dev, seed=0):
        super().__init__(model, name, min(n, self.ring), dim, key_norm, val_dtype, dev, seed)

    def put(self, lo, a, b):
        super().put(lo % self.ring, a, b)


def scored_tokens(x):
    return int(x.shape[0] * (x.shape[1] - PREFIX))


@torch.no_grad()
def online_gm_lps(model, mods, t, x, gpu_keys, c=0.15, temp=0.3, tau=0.7, bs=8, dev="cuda"):
    """Log-probs of x with one top-64 lookup per module in ``mods`` inside the forward pass."""
    state = {}

    def hook(m, i, o):
        a = i[0]
        b, T, d_in = a.shape
        q = F.normalize(t.key(a.reshape(-1, d_in))[:, :gpu_keys.shape[1]].float(), dim=-1).half()
        d, idx = l2_topk(q, gpu_keys, state["kn"], 64)
        sim = (1.0 - 0.5 * d).clamp(-1.0, 1.0)
        if "scale" not in state:
            state["scale"] = sim[:, 0].median().clamp(min=1e-3)
        w = F.softmax(sim / (temp * state["scale"]), -1)
        agg = torch.einsum("nk,nkd->nd", w, t.values(idx.cpu()))
        agg = agg / agg.pow(2).mean(-1, keepdim=True).median().sqrt().clamp(min=1e-30)
        rms = o.float().pow(2).mean(-1).median().sqrt()
        gate = (sim[:, 0] >= tau).float()[:, None]
        return o.float() - (c * rms * agg * gate).view(b, T, -1)

    state["kn"] = torch.ones(len(gpu_keys), device=dev)
    hooks = [m.register_forward_hook(hook) for m in mods]
    try:
        return gmm.lps(model, x, PREFIX, [], bs=bs, dev=dev)
    finally:
        for h in hooks:
            h.remove()


def nll(lp):
    return float(-np.nanmean(lp.astype(np.float32)))


def gm_main(a):
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), a.store_tokens)
    n_tok = int(len(sw) * (sw.shape[1] - 1))
    if a.ring:
        gmm.Target = RingTarget
    print(f"building {a.targets} over {n_tok:,} tokens (ring={a.ring})", flush=True)
    targets, build_s = timed(lambda: gmm.build(model, sw, a.targets, dim=256, key_norm="cos",
                                               val_dtype="int8", bs=4, dev=dev))
    for p_ in model.parameters():
        p_.requires_grad_(False)
    d_out = targets[0].vals.shape[1]
    res = {"config": vars(a), "gpu": torch.cuda.get_device_name(), "store_tokens": n_tok,
           "build_s": build_s, "build_gpu_hours": build_s / 3600,
           "bytes_per_token_per_layer": {"keys_fp16": 256 * 2, "vals_int8": d_out + 4}}
    print(json.dumps(res), flush=True)
    if not a.ring:
        t = targets[0]
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[a.eval])), N_EVAL, Q)[0]
        n_sc = scored_tokens(x)
        gmm.lps(model, x[:16], PREFIX, [], dev=dev)
        base, base_s = timed(lambda: gmm.lps(model, x, PREFIX, [], dev=dev))
        gpu_keys = torch.cat([F.normalize(t.keys[s:s + (1 << 22)].to(dev).float(), dim=-1).half()
                              for s in range(0, len(t.keys), 1 << 22)])
        layers = {"1": [t.mod], "5": [gmm.module_of(model, int(n[:-1]), "o") for n in ("2o", "9o", "16o", "23o", "27o")]}
        res["inference"] = {"eval": a.eval, "windows": len(x), "scored_tokens": n_sc,
                            "base": {"s": base_s, "ms_per_token": 1e3 * base_s / n_sc, "nll": nll(base)}}
        for tag, mods in layers.items():
            online_gm_lps(model, mods, t, x[:16], gpu_keys, dev=dev)
            lp, s = timed(lambda: online_gm_lps(model, mods, t, x, gpu_keys, dev=dev))
            res["inference"][f"gm_{tag}l"] = {"s": s, "ms_per_token": 1e3 * s / n_sc, "x_base": s / base_s,
                                              "nll": nll(lp)}
            print(tag, res["inference"][f"gm_{tag}l"], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


def retrieval_main(a):
    from .realtext import DocIndex, TokenStore
    from .rt_evidence import in_context_lp, knn_lps, left_pack
    from .rt_retrieval import DenseEncoder, decode, dense_keys, dense_search
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    corpus = load_corpus(os.path.join(RT, STORE_PATHS[a.store]))
    x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[a.eval])), N_EVAL, Q)[0]
    n_sc = scored_tokens(x)
    res = {"config": vars(a), "gpu": torch.cuda.get_device_name(), "scored_tokens": n_sc}

    # Each method is compared with a plain forward under its own scoring code: in_context_lp for
    # documents, the bs=8 hook path (gmm.lps, as for gradient memory) for kNN-LM.
    in_context_lp(model, x[:16], None, PREFIX, device=dev)
    base, base_s = timed(lambda: in_context_lp(model, x, None, PREFIX, device=dev))
    res["base"] = {"s": base_s, "ms_per_token": 1e3 * base_s / n_sc, "nll": nll(base)}
    gmm.lps(model, x[:16], PREFIX, [], dev=dev)
    ref, ref_s = timed(lambda: gmm.lps(model, x, PREFIX, [], dev=dev))
    res["base_hook_path"] = {"s": ref_s, "ms_per_token": 1e3 * ref_s / n_sc, "nll": nll(ref)}

    encoder = DenseEncoder(dev)
    cache = f"/tmp/cost_bench_minilm_{os.getpid()}.npy"

    def build_docs():
        index = DocIndex(corpus, value_len=a.L, dim=256, device=dev)
        keys = dense_keys(index, encoder, cache)
        index.release()
        return index, keys
    (index, keys), doc_build_s = timed(build_docs)
    os.remove(cache)
    res["doc_index"] = {"build_s": doc_build_s, "windows": int(len(keys)),
                        "bytes": int(keys.numel() * keys.element_size())}

    def score_docs():
        ids = dense_search(keys, encoder(decode(x[:, :PREFIX]), keep_end=True), a.K)
        return [in_context_lp(model, x, left_pack(index._windows(ids[:, k], a.L)), PREFIX, device=dev)
                for k in range(a.K)]
    docs, docs_s = timed(score_docs)
    res["docs"] = {"s": docs_s, "ms_per_token": 1e3 * docs_s / n_sc, "x_base": docs_s / base_s, "K": a.K}
    print("docs", res["docs"], flush=True)
    del docs, keys, index
    torch.cuda.empty_cache()

    sw = store_windows(corpus, a.store_tokens)
    store, knn_build_s = timed(lambda: TokenStore(model, sw, dev=dev))
    res["knn_store"] = {"build_s": knn_build_s, "tokens": int(len(store.vals)),
                        "bytes": int(store.keys.numel() * store.keys.element_size() + store.vals.numel() * 4)}
    lams = [0.1, 0.25, 0.5, 0.9]
    _, knn_s = timed(lambda: knn_lps(model, store, x, lams, PREFIX, 32, 0.3, device=dev))
    res["knn"] = {"s": knn_s, "ms_per_token": 1e3 * knn_s / n_sc, "x_base": knn_s / ref_s}
    print("knn", res["knn"], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("gm", "retrieval"):
        s = sub.add_parser(name)
        s.add_argument("--run", default="qwen3_1.7B_base")
        s.add_argument("--store", default="news2026_20M")
        s.add_argument("--store_tokens", type=float, default=2e7)
        s.add_argument("--eval", default="news2026_val")
        s.add_argument("--out", required=True)
        if name == "gm":
            s.add_argument("--targets", nargs="+", default=["9o"])
            s.add_argument("--ring", action="store_true")
        else:
            s.add_argument("--K", type=int, default=16)
            s.add_argument("--L", type=int, default=256)
    a = p.parse_args(argv)
    gm_main(a) if a.cmd == "gm" else retrieval_main(a)


if __name__ == "__main__":
    main()
