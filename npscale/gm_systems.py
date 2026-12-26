"""Gradient-memory deployment checks on one datastore.

  * apply a (c, tau) pair chosen on another domain, with no retuning
  * exact search versus IVF-PQ (latency, memory, and loss)

    NPSCALE_TOKENIZER=qwen3 python -m npscale.gm_systems \
        --store news2026_20M --tune_eval news2026_val \
        --transfer_json runs/qwen3_1.7B_base/grad_memory_review_ablations_wiki20M.json \
        --out runs/qwen3_1.7B_base/gm_systems_news2026.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from .grad_memory import lps_with_delta
from .grad_memory_baselines import aggregate_from_search, search_cos_topk, window_nll
from .grad_memory_multi import build, plain_io
from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def apply_pair(model, mod, agg, sim, rms, c, tau, prefix, dev):
    def dfn(s, _a, _agg=agg, _sim=sim, _c=c, _tau=tau, _rms=rms):
        b = _a.shape[0]
        mask = (_sim[s:s + b] >= _tau).float()[..., None].to(dev)
        return -_c * _rms * _agg[s:s + b].to(dev).float() * mask
    return dfn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base")
    p.add_argument("--store", default="news2026_20M")
    p.add_argument("--tune_eval", default="news2026_val")
    p.add_argument("--evals", nargs="+", default=["news2026_val", "fineweb_val", "code_val"])
    p.add_argument("--layer", type=int, default=9)
    p.add_argument("--transfer_json", default="")
    p.add_argument("--nprobe", type=int, nargs="+", default=[8, 32])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = "cuda"
    perm = np.random.default_rng(0).permutation(512)
    tune, test = np.sort(perm[:256]), np.sort(perm[256:])
    clean = None
    if a.tune_eval == "news2026_val" and os.path.exists("/tmp/news2026_overlaps_seed0.npy"):
        ov = np.load("/tmp/news2026_overlaps_seed0.npy")
        clean = test[ov[test] == 0.0]
    model = load_rt_model(a.run, dev)
    name = f"{a.layer}o"
    mod = None
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), 512, 257)[0] for e in a.evals}
    sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), 2e7)
    print(f"building {a.store} ({len(sw)} windows)", flush=True)
    target = build(model, sw, [name], dim=256, key_norm="cos", val_dtype="int8", bs=4, dev=dev)[0]
    mod = target.mod
    zero = lambda s, x: torch.zeros((), device=dev)
    plain = {e: window_nll(lps_with_delta(model, mod, x, 64, zero, dev=dev), np.arange(512)) for e, x in evals.items()}
    ain, rms = {}, {}
    tune_t = torch.as_tensor(tune)
    for e, x in evals.items():
        ins, ms = plain_io(model, [target], x, dev=dev)
        ain[e] = ins[name]
        rms[e] = float(ms[name][tune_t].median().sqrt())
    print("exact search", flush=True)
    t0 = time.time()
    search = {e: search_cos_topk(target, ain[e], k_max=64, dim=256, dev=dev) for e in a.evals}
    exact_s = time.time() - t0
    n_pos = sum(v[0].shape[0] for v in search.values())
    sim_t, _ = search[a.tune_eval]
    n_win, T = ain[a.tune_eval].shape[:2]
    scale = float(sim_t[:, 0].view(n_win, T)[tune].median().clamp(min=1e-3))
    # Match grad_memory_multi.retrieve: the averaged gradient is scaled to unit RMS on the
    # tuning windows, so c is a multiple of the layer output and can transfer across domains.
    agg = {}
    for e in a.evals:
        got, _ = aggregate_from_search(target, search[e][0], search[e][1], k=64, temp=0.3, scale=scale, dev=dev)
        D = got.view(n_win, T, -1).float()
        rms_d = D[tune].pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
        agg[e] = D / rms_d

    def report(tag, c, tau):
        row = {"c": c, "tau": tau}
        for e, x in evals.items():
            dfn = apply_pair(model, mod, agg[e], search[e][0].view(n_win, T, -1)[:, :, 0], rms[e], c, tau, 64, dev)
            lp = lps_with_delta(model, mod, x, 64, dfn, dev=dev)
            row[e] = paired_ci(window_nll(lp, test), plain[e][test])
            if e == a.tune_eval and clean is not None:
                row[e + "_clean"] = paired_ci(window_nll(lp, clean), plain[e][clean])
        print(tag, {k: round(v["diff"], 4) for k, v in row.items() if isinstance(v, dict)}, flush=True)
        return row

    # retune c at tau = 0.7 on this store, and apply the other domain's published pair
    cs = [0.02, 0.05, 0.1, 0.15, 0.3]
    best, best_nll = None, np.inf
    for c in cs:
        dfn = apply_pair(model, mod, agg[a.tune_eval], search[a.tune_eval][0].view(n_win, T, -1)[:, :, 0],
                         rms[a.tune_eval], c, 0.7, 64, dev)
        lp = lps_with_delta(model, mod, evals[a.tune_eval], 64, dfn, dev=dev)
        nll = float(window_nll(lp, tune).mean())
        if nll < best_nll:
            best, best_nll = c, nll
    res = {"exact_ms_per_query_token": exact_s / n_pos * 1000,
           "retuned_tau0.7": report("retuned", best, 0.7)}
    if a.transfer_json:
        src = json.load(open(a.transfer_json))
        rec = src["gm_deferral"]["0.7"]
        res["transferred_tau0.7"] = report("transferred", rec["best_c"], 0.7)
        res["transferred_from"] = {"c": rec["best_c"], "file": a.transfer_json}

    # IVF-PQ over the unit-norm projected keys. Queries are the tuning-half prefix positions.
    import faiss
    d = 256
    keys = target.keys[:, :d].float()
    keys = keys / keys.norm(dim=1, keepdim=True).clamp(min=1e-6)
    sample = keys[torch.randperm(len(keys))[:100000]].numpy()
    index = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, 4096, 32, 8, faiss.METRIC_INNER_PRODUCT)
    index.train(sample)
    for s in range(0, len(keys), 1_000_000):
        index.add(keys[s:s + 1_000_000].numpy())
    q = ain[a.tune_eval][tune, 63:64].reshape(-1, ain[a.tune_eval].shape[-1])
    # project queries the same way search_cos_topk does
    qn = torch.cat([torch.nn.functional.normalize(target.key(q[c:c + 8192].to(dev))[:, :d].float(), dim=-1)
                    for c in range(0, len(q), 8192)]).cpu().numpy()
    res["ivf"] = {"bytes": int(index.ntotal * index.pq.code_size), "nlist": 4096}
    exact_ids = search[a.tune_eval][1].view(n_win, T, -1)[tune, 63, :32].numpy()
    for nprobe in a.nprobe:
        index.nprobe = nprobe
        t1 = time.time()
        _, I = index.search(qn, 32)
        ms = (time.time() - t1) / len(qn) * 1000
        hit = np.mean([len(set(I[i]) & set(exact_ids[i])) / 32 for i in range(len(I))])
        res["ivf"][f"nprobe{nprobe}"] = {"ms_per_query": ms, "recall32": float(hit)}
        print(f"ivf nprobe {nprobe} recall@32 {hit:.3f} {ms:.3f} ms", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
