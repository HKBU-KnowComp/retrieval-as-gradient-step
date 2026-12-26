"""kNN-LM sweep on the ``knn_bma`` evaluation windows: per search method (exact, IVF-PQ at several
probe counts, with or without exact re-scoring) and per kNN temperature, save each target's kNN
probability, plus target-free features for adaptive-interpolation baselines and wall-clock timings.

Saved arrays (``--save``), per slice ``{eval}__{store}``, NaN before the retrieval prefix:
    __lm      (n, Q-1) GPT log-prob of the target
    __feat    (n, Q-1, F) target-free features: LM entropy, LM max log-prob, and per method below
              log(top-1 distance / median top-1), log(mean top-k distance / median top-1),
              distinct neighbour tokens / k
    __{method}__pk  (n_temps, n, Q-1) kNN probability of the target

    python -m npscale.rt_sweep --run rt_param_r20M --stores fineweb --knn_store_tokens 4e8 --host_store \
        --ivfpq_lists 65536 --nprobes 16 64 256 --save runs/rt_param_r20M/sweep_s400M.npz \
        --out runs/rt_param_r20M/sweep_s400M.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .realtext import RT, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q, store_windows

FEATURES = ("lm_entropy", "lm_max_logp", "log_d1", "log_dmean", "distinct")


STORE_FILES = {"fineweb": ["fineweb_train.npz"], "wikipedia": ["wiki_store.npz"],
               "fineweb2B": ["fineweb_train_2B.npz"], "fineweb_extra2B": ["fineweb_extra_2B.npz"],
               "fineweb4B": ["fineweb_train_2B.npz", "fineweb_extra_2B.npz"], "code": ["code_store.npz"]}
# stores that begin with the 400M training corpus, so the in-store windows are inside them
TRAIN_PREFIX_STORES = ("fineweb", "fineweb2B", "fineweb4B")


def eval_sets(stores, n, Q, knn_store_tokens, in_store_tokens, names=("fineweb_val", "wikipedia_val")):
    """The ``knn_bma`` evaluation windows: validation sets, plus in-store FineWeb (drawn from the
    first tokens of the training corpus, which every training-prefix store shares)."""
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), n, Q)[0] for e in names}
    prefix = [s for s in stores if s in TRAIN_PREFIX_STORES]
    if prefix:
        w = store_windows(stores[prefix[0]][0], min(knn_store_tokens, in_store_tokens))
        evals["fineweb_in_store"] = w[np.random.default_rng(5).choice(len(w), n, replace=False), :Q]
    return evals


@torch.no_grad()
def lm_pass(model, x, bs=8, device="cuda"):
    """Target log-probs, entropy, max log-prob (n, Q-1) and final hidden states (n*(Q-1), d)."""
    lp, ent, mx, hs = [], [], [], []
    model.eval()
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s:s + bs], device=device)
        with _autocast(device):
            lg, h = model(xb[:, :-1], return_hidden=True)
        ls = F.log_softmax(lg.float(), -1)
        lp.append(ls.gather(2, xb[:, 1:, None]).squeeze(2))
        ent.append(-(ls.exp() * ls).sum(-1))
        mx.append(ls.max(-1).values)
        hs.append(h.half())
    h = torch.cat(hs)
    return torch.cat(lp), torch.cat(ent), torch.cat(mx), h.reshape(-1, h.shape[-1])


@torch.no_grad()
def knn_probs(vals, dist, idx, y, temps):
    """(n_temps, N) kNN probability of y, median top-1 distance, and (N, 3) neighbour features.
    Temperatures are relative to the median top-1 distance, as in ``rt_evidence.knn_lps``."""
    nb = vals[idx.to(vals.device)].to(idx.device).long()
    if vals.dtype == torch.int16:
        nb &= 0xFFFF
    hit = (nb == y[:, None].long()).float()
    scale = dist[:, 0].median().clamp(min=1e-3)
    pk = torch.stack([(F.softmax(-dist / (t * scale), -1) * hit).sum(-1) for t in temps])
    finite = torch.isfinite(dist)
    dmean = torch.where(finite, dist, 0).sum(1) / finite.sum(1).clamp(min=1)
    distinct = (nb.sort(1).values.diff(1) != 0).sum(1) + 1
    feat = torch.stack([torch.log(dist[:, 0].clamp(min=1e-6) / scale), torch.log(dmean.clamp(min=1e-6) / scale),
                        distinct.float() / idx.shape[1]], 1)
    return pk, float(scale), feat


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main(argv=None):
    from .realtext import TokenStore
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="rt_param_r20M")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--stores", nargs="+", choices=list(STORE_FILES), default=["fineweb", "wikipedia"])
    p.add_argument("--evals", nargs="+", choices=list(EVAL_FILES), default=["fineweb_val", "wikipedia_val"])
    p.add_argument("--streaming", action="store_true",
                   help="build the IVF-PQ index batch by batch without keeping keys (no exact search)")
    p.add_argument("--knn_store_tokens", type=float, default=2e7)
    p.add_argument("--in_store_tokens", type=float, default=2e7)
    p.add_argument("--host_store", action="store_true")
    p.add_argument("--knn_k", type=int, default=32)
    p.add_argument("--temps", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0])
    p.add_argument("--skip_exact", action="store_true")
    p.add_argument("--ivfpq_lists", type=int, default=0)
    p.add_argument("--pq_m", type=int, default=32, help="PQ bytes per key")
    p.add_argument("--nprobes", type=int, nargs="+", default=[16, 64, 256])
    p.add_argument("--refine", type=int, nargs="+", default=[0, 4],
                   help="0: PQ distances; r > 1: exact re-scoring of r*k PQ candidates")
    p.add_argument("--save", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    if a.ivfpq_lists:
        import faiss
        faiss.omp_set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    model = load_rt_model(a.run, dev)
    stores = {s: [load_corpus(os.path.join(RT, f)) for f in STORE_FILES[s]] for s in a.stores}
    evals = eval_sets(stores, a.n, a.Q, a.knn_store_tokens, a.in_store_tokens, a.evals)
    saved, res = {}, {"run": a.run, "config": vars(a), "methods": {}, "timing": {}}
    lm = {}
    for e, x in evals.items():
        _sync(); t0 = time.time()
        lm[e] = lm_pass(model, x, device=dev)
        _sync(); res["timing"][f"lm/{e}"] = {"s": time.time() - t0, "queries": len(x) * (a.Q - 1)}
    if a.streaming and not a.ivfpq_lists:
        raise ValueError("--streaming needs --ivfpq_lists")
    for sname, corpora in stores.items():
        targets = [e for e in evals if e != "fineweb_in_store" or sname in TRAIN_PREFIX_STORES]
        _sync(); t0 = time.time()
        ivf = None
        if a.streaming:
            from .ann import StreamingPQStore
            store = StreamingPQStore(model, corpora, a.knn_store_tokens, a.ivfpq_lists, a.pq_m, dev=dev)
            ivf = store.search
            methods = {}
        else:
            if len(corpora) > 1:
                raise ValueError(f"store {sname} spans several corpora; use --streaming")
            store = TokenStore(model, store_windows(corpora[0], a.knn_store_tokens), dev=dev, host=a.host_store)
            methods = {} if a.skip_exact else {"exact": (lambda q, k: store.search_projected(q, k), 0.0)}
        _sync(); res["timing"][f"store_build/{sname}"] = time.time() - t0
        res.setdefault("knn_store_tokens", {})[sname] = int(len(store.vals))
        if a.ivfpq_lists:
            from .ann import IVFPQSearch
            if ivf is None:
                ivf = IVFPQSearch(store, a.ivfpq_lists, a.pq_m, refine=0, dev=dev)
            res.setdefault("ivfpq", {})[sname] = {"build_s": ivf.build_s, "code_bytes": ivf.code_bytes,
                                                 "fp16_key_bytes": int(len(store.vals)) * store.proj.shape[1] * 2,
                                                 "mean_list": float(ivf.list_sizes.mean()),
                                                 "max_list": int(ivf.list_sizes.max())}
            for npr in a.nprobes:
                for r in ([0] if a.streaming else a.refine):
                    methods[f"ivfpq{npr}" + (f"_r{r}" if r > 1 else "")] = (npr, r)
        for mname, spec in methods.items():
            if mname != "exact":
                ivf.set_nprobe(spec[0])
                ivf.refine = spec[1]
                search = ivf
                res["methods"][mname] = {"nprobe": spec[0], "refine": spec[1],
                                         "search_flops_per_query": ivf.flops_per_query() + ivf.flops_refine(a.knn_k)}
            else:
                search = spec[0]
                res["methods"][mname] = {"search_flops_per_query": 2.0 * store.proj.shape[1] * len(store.vals)}
            for e in targets:
                lp, ent, mx, h = lm[e]
                y = torch.as_tensor(evals[e][:, 1:], device=dev).reshape(-1)
                _sync(); t0 = time.time()
                q = h.half() @ store.proj
                dist, idx = search(q, a.knn_k)
                _sync()
                res["timing"][f"search/{sname}/{mname}/{e}"] = {"s": time.time() - t0, "queries": len(q)}
                pk, scale, feat = knn_probs(store.vals, dist, idx.to(dev), y, a.temps)
                sl = f"{e}__{sname}"
                shape = lp.shape
                pk = pk.view(len(a.temps), *shape).cpu().numpy().astype(np.float32)
                pk[:, :, :a.prefix - 1] = np.nan
                saved[f"{sl}__{mname}__pk"] = pk
                f = torch.cat([ent.reshape(-1, 1), mx.reshape(-1, 1), feat], 1).view(*shape, -1)
                saved[f"{sl}__{mname}__feat"] = f.cpu().numpy().astype(np.float32)
                res.setdefault("scale", {})[f"{sl}__{mname}"] = scale
                if f"{sl}__lm" not in saved:
                    base = lp.cpu().numpy().astype(np.float32)
                    base[:, :a.prefix - 1] = np.nan
                    saved[f"{sl}__lm"] = base
                print(sname, mname, e, res["timing"][f"search/{sname}/{mname}/{e}"], flush=True)
        del store, ivf, methods
        torch.cuda.empty_cache()
    res["features"] = FEATURES
    np.savez(a.save, **saved)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
