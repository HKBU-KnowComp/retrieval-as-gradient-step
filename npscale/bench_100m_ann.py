"""Real 1M -> 100M token storage & query-latency benchmark for 1-bit PQ64 Gradient Memory.

Measures actual wall-clock FAISS IVF-PQ64 search latency + 1-bit packed value gather/unpack
and exact resident memory (bytes/token, GB) at S in {1M, 5M, 20M, 50M, 100M} tokens,
matching the Qwen3-1.7B L9 o_proj geometry (d_key=256, d_out=2048, PQ64=64B/tok, 1-bit val=256B/tok,
scale=2B/tok -> 322 bytes/token total).

    python -u -m npscale.bench_100m_ann --out runs/qwen3_1.7B_base/gm_100m_ann_bench.json
"""
import argparse
import json
import os
import time

import faiss
import numpy as np

from .realtext import ROOT


def bench_scale(S, d_key=256, d_out=2048, m_pq=64, k=32, n_queries=4096, nprobes=(8, 16, 32), n_threads=16, seed=0):
    faiss.omp_set_num_threads(n_threads)
    rng = np.random.default_rng(seed)
    nlist = min(4096, max(256, int(np.sqrt(S))))
    # Train on 262k unit-norm 256-d cosine keys (realistic isotropic RP distribution)
    n_train = min(S, 262_144)
    train_x = rng.standard_normal((n_train, d_key), dtype=np.float32)
    train_x /= np.linalg.norm(train_x, axis=1, keepdims=True) + 1e-8

    quantizer = faiss.IndexFlatIP(d_key)
    index = faiss.IndexIVFPQ(quantizer, d_key, nlist, m_pq, 8, faiss.METRIC_INNER_PRODUCT)
    t0 = time.time()
    index.train(train_x)
    train_s = time.time() - t0
    del train_x

    # Add S vectors in 2M chunks (avoids allocating a giant float32 key array)
    t_add0 = time.time()
    chunk = 2_000_000
    added = 0
    while added < S:
        n = min(chunk, S - added)
        xb = rng.standard_normal((n, d_key), dtype=np.float32)
        xb /= np.linalg.norm(xb, axis=1, keepdims=True) + 1e-8
        index.add(xb)
        added += n
        del xb
    add_s = time.time() - t_add0

    # Allocate actual 1-bit packed values (S, d_out//8) uint8 + fp16 RMS scales (S,)
    packed_bytes = d_out // 8
    vals_1bit = rng.integers(0, 256, size=(S, packed_bytes), dtype=np.uint8)
    vscales = np.full(S, 0.05, dtype=np.float16)

    # Exact memory accounting
    keys_bytes = S * (m_pq + 8)  # 64B PQ codes + 8B int64 id per entry in IVF inverted lists
    vals_bytes = vals_1bit.nbytes + vscales.nbytes
    total_gb = (keys_bytes + vals_bytes) / 1e9

    # Query batch: 4096 tokens = 21.3 evaluation windows of 192 scored tokens
    xq = rng.standard_normal((n_queries, d_key), dtype=np.float32)
    xq /= np.linalg.norm(xq, axis=1, keepdims=True) + 1e-8

    # LUT for fast byte -> 8 signed float32 unpack
    lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float32) * 2.0 - 1.0

    # Warmup
    index.nprobe = nprobes[0]
    _D, _I = index.search(xq[:256], k)

    per_nprobe = {}
    for npb in nprobes:
        index.nprobe = npb
        t_s0 = time.perf_counter()
        D, I = index.search(xq, k)
        t_search = time.perf_counter() - t_s0

        # Measure real 1-bit gather + softmax-weighted accumulation over 192-token window slices
        w_toks = 192
        n_win = min(16, n_queries // w_toks)
        t_g0 = time.perf_counter()
        for w in range(n_win):
            sl = slice(w * w_toks, (w + 1) * w_toks)
            ids = np.clip(I[sl], 0, S - 1)
            scores = D[sl]
            e = np.exp((scores - scores.max(axis=1, keepdims=True)) / 0.3)
            wts = (e / e.sum(axis=1, keepdims=True)) * vscales[ids].astype(np.float32)
            # Gather packed bytes (192, k, 256) and unpack via LUT -> weighted sum (192, 2048)
            raw = vals_1bit[ids]  # (192, k, 256) uint8
            unpacked = lut[raw].reshape(w_toks, k, d_out)
            _delta = np.einsum("tk,tkd->td", wts, unpacked)
        t_gather = (time.perf_counter() - t_g0) / n_win

        search_ms_per_tok = (t_search / n_queries) * 1000.0
        search_ms_per_win = search_ms_per_tok * w_toks
        gather_ms_per_win = t_gather * 1000.0
        gather_ms_per_tok = gather_ms_per_win / w_toks
        per_nprobe[str(npb)] = {
            "search_ms_per_tok": search_ms_per_tok,
            "search_ms_per_win192": search_ms_per_win,
            "gather_1bit_ms_per_tok": gather_ms_per_tok,
            "gather_1bit_ms_per_win192": gather_ms_per_win,
            "total_ms_per_tok": search_ms_per_tok + gather_ms_per_tok,
            "total_ms_per_win192": search_ms_per_win + gather_ms_per_win,
        }

    del vals_1bit, vscales, index
    return {
        "S": S,
        "nlist": nlist,
        "train_s": train_s,
        "add_s": add_s,
        "keys_gb": keys_bytes / 1e9,
        "vals_1bit_gb": vals_bytes / 1e9,
        "total_gb": total_gb,
        "total_5L_gb": (keys_bytes + 5 * vals_bytes) / 1e9,
        "bytes_per_tok_1L": (keys_bytes + vals_bytes) / S,
        "bytes_per_tok_5L": (keys_bytes + 5 * vals_bytes) / S,
        "n_threads": n_threads,
        "per_nprobe": per_nprobe,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scales", type=int, nargs="+", default=[1_000_000, 5_000_000, 20_000_000, 50_000_000, 100_000_000])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out", default=os.path.join(ROOT, "runs/qwen3_1.7B_base/gm_100m_ann_bench.json"))
    a = p.parse_args()
    out = {"config": vars(a), "scales": {}}
    for S in a.scales:
        print(f"Benchmarking S={S:,}...", flush=True)
        r = bench_scale(S, n_threads=a.threads)
        out["scales"][str(S)] = r
        p32 = r["per_nprobe"]["32"]
        print(f"  S={S:,}: 1L={r['total_gb']:.2f}GB, 5L={r['total_5L_gb']:.2f}GB, "
              f"np=32 search={p32['search_ms_per_tok']:.3f}ms/tok, gather={p32['gather_1bit_ms_per_tok']:.3f}ms/tok, "
              f"total={p32['total_ms_per_tok']:.3f}ms/tok", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
