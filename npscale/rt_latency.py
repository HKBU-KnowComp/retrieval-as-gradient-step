"""Latency of the IVF-PQ kNN search and of the GPT forward passes, measured on dedicated hardware.

``build`` (project venv, one GPU) streams a store into the same IVF-PQ index as ``rt_sweep
--streaming`` and writes it to disk together with the projected FineWeb validation query keys, then
times each model's forward pass for one 256-token query and for its batched document passes.

``bench`` (a venv with faiss-gpu; a whole node) loads the index and times its search on all CPU
cores and, sharded across every GPU, on the GPUs: per query (one 256-token text, i.e. 256 key
searches in one call) and batched (throughput, reported per 256 tokens). It also checks that the GPU
returns the CPU's neighbours.

    python -m npscale.rt_latency build --run rt2B_r40M_s0 --stores fineweb2B --knn_store_tokens 2e9 \
        --streaming --ivfpq_lists 131072 --pq_m 32 --lm_runs rt2B_r20M_s0 ... --out_dir runs/latency
    python -m npscale.rt_latency bench --index runs/latency/r40M_s2B.faissindex \
        --queries runs/latency/r40M_s2B_queries.npy --out runs/latency/bench_s2B.json
"""
import argparse
import json
import os
import time

import numpy as np

T = 256
N_DOCS, DOC_LEN = 16, 256


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _median_ms(fn, reps, warmup=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def lm_latency(run, reps=50, dev="cuda"):
    """Median ms of one uncached forward over a 256-token query, and over the 16 [document; query]
    passes of the document hypotheses as one batch, fp16 autocast as in the sweeps."""
    import torch
    from .realtext import _autocast, load_rt_model
    model = load_rt_model(run, dev).eval()
    out = {}
    for name, shape in (("query", (1, T)), ("docs", (N_DOCS, DOC_LEN + T))):
        x = torch.randint(0, 50257, shape, device=dev)

        @torch.no_grad()
        def fwd():
            with _autocast(dev):
                model(x)
            _sync()
        out[name] = _median_ms(fwd, reps)
    del model
    torch.cuda.empty_cache()
    return out


def build(a):
    import faiss
    from .ann import StreamingPQStore
    from .realtext import load_corpus, load_rt_model, RT
    from .rt_sweep import STORE_FILES, eval_sets, lm_pass
    os.makedirs(a.out_dir, exist_ok=True)
    tag = f"{a.run.split('_')[1]}_s{a.knn_store_tokens / 1e9:g}B"
    res = {"config": vars(a), "lm_ms": {}}
    for run in a.lm_runs:
        res["lm_ms"][run] = lm_latency(run)
        print(run, res["lm_ms"][run], flush=True)
    model = load_rt_model(a.run, "cuda")
    corpora = [load_corpus(os.path.join(RT, f)) for s in a.stores for f in STORE_FILES[s]]
    t0 = time.time()
    store = StreamingPQStore(model, corpora, a.knn_store_tokens, a.ivfpq_lists, a.pq_m)
    res["build_s"] = time.time() - t0
    x = eval_sets({}, 512, 257, a.knn_store_tokens, 2e7, ("fineweb_val",))["fineweb_val"]
    h = lm_pass(model, x)[3]
    q = (h.half() @ store.proj).float().cpu().numpy()
    np.save(os.path.join(a.out_dir, f"{tag}_queries.npy"), q)
    t0 = time.time()
    faiss.write_index(store.search.index, os.path.join(a.out_dir, f"{tag}.faissindex"))
    res["write_s"] = time.time() - t0
    res["ntotal"] = int(store.search.index.ntotal)
    res["code_bytes"] = store.search.code_bytes
    json.dump(res, open(os.path.join(a.out_dir, f"{tag}_build.json"), "w"), indent=1)


def search_timings(index, q, nprobes, k, reps, set_nprobe, batch):
    out = {}
    rng = np.random.default_rng(0)
    for npr in nprobes:
        set_nprobe(npr)
        it = iter(rng.integers(0, len(q) // T, reps + 3) * T)

        def one():
            s = next(it)
            index.search(q[s:s + T], k)
        per_query = _median_ms(one, reps)
        nb = min(batch, len(q))
        t0 = time.perf_counter()
        index.search(q[:nb], k)
        batched = 1e3 * (time.perf_counter() - t0) / (nb / T)
        out[npr] = {"per_query_ms": per_query, "batched_ms_per_query": batched}
        print(npr, out[npr], flush=True)
    return out


def bench(a):
    import faiss
    q = np.ascontiguousarray(np.load(a.queries).astype(np.float32))
    res = {"config": vars(a), "cpus": os.cpu_count(), "gpus": faiss.get_num_gpus()}
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    faiss.omp_set_num_threads(threads)
    res["threads"] = threads
    t0 = time.time()
    cpu = faiss.read_index(a.index)
    res["load_s"] = time.time() - t0
    ivf = faiss.extract_index_ivf(cpu)
    res["cpu"] = search_timings(cpu, q, a.nprobes, a.k, a.reps, lambda n: setattr(ivf, "nprobe", n), a.batch)
    # faiss skips the per-list residual tables when they exceed precomputed_table_max_bytes (2 GiB;
    # 4 GiB at 131072 lists x 32 bytes), so force them and time again
    pq = faiss.downcast_index(ivf)
    res["cpu_precomputed_table_bytes_before"] = int(pq.precomputed_table.size()) * 4
    pq.use_precomputed_table = 1
    faiss.cvar.precomputed_table_max_bytes = 1 << 40
    pq.precompute_table()
    res["cpu_precomputed_table_bytes"] = int(pq.precomputed_table.size()) * 4
    res["cpu_precomputed"] = search_timings(cpu, q, a.nprobes, a.k, a.reps, lambda n: setattr(ivf, "nprobe", n),
                                            a.batch)

    ngpu = faiss.get_num_gpus()
    co = faiss.GpuMultipleClonerOptions()
    co.shard = True
    co.useFloat16 = True
    co.indicesOptions = faiss.INDICES_32_BIT
    t0 = time.time()
    gpu = faiss.index_cpu_to_all_gpus(cpu, co=co, ngpu=ngpu)
    res["gpu_copy_s"] = time.time() - t0
    shards = [faiss.downcast_index(gpu.at(i)) for i in range(gpu.count())] if ngpu > 1 else [gpu]

    def gpu_nprobe(n):
        for sh in shards:
            sh.nprobe = n
    res["gpu"] = search_timings(gpu, q, a.nprobes, a.k, a.reps, gpu_nprobe, a.batch)
    n_check = min(4096, len(q))
    agree = {}
    for npr in a.nprobes:
        ivf.nprobe = npr
        gpu_nprobe(npr)
        _, ic = cpu.search(q[:n_check], a.k)
        _, ig = gpu.search(q[:n_check], a.k)
        agree[npr] = float(np.mean([len(np.intersect1d(x, y)) / a.k for x, y in zip(ic, ig)]))
    res["gpu_cpu_topk_overlap"] = agree
    print("overlap", agree, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--run", required=True)
    b.add_argument("--stores", nargs="+", default=["fineweb2B"])
    b.add_argument("--knn_store_tokens", type=float, default=2e9)
    b.add_argument("--streaming", action="store_true", help="accepted for launch.py's memory rule")
    b.add_argument("--ivfpq_lists", type=int, default=131072)
    b.add_argument("--pq_m", type=int, default=32)
    b.add_argument("--lm_runs", nargs="*", default=[])
    b.add_argument("--out_dir", default="runs/latency")
    c = sub.add_parser("bench")
    c.add_argument("--index", required=True)
    c.add_argument("--queries", required=True)
    c.add_argument("--nprobes", type=int, nargs="+", default=[16, 64, 256])
    c.add_argument("--k", type=int, default=32)
    c.add_argument("--reps", type=int, default=30)
    c.add_argument("--batch", type=int, default=1 << 15)
    c.add_argument("--out", required=True)
    a = p.parse_args(argv)
    build(a) if a.cmd == "build" else bench(a)


if __name__ == "__main__":
    main()
