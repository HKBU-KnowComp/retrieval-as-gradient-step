"""Cost-reduction pilots on Qwen3-1.7B, News-2026 (20M store).

Three subcommands, runnable in parallel on separate GPUs:
  concat    Direction A: two-branch MoRS (base + 1 concatenated top-k RAG pass) + similarity gate,
            with measured V100 prefill & bs=1 KV-cached decode timings.
  surprise  Direction B: surprise-filtered (top-p% CE loss or ||b_i||) and low-bit quantized (int8,
            int4, int2, 1-bit sign) layer-9 gradient memory, plus measured V100 prefill & bs=1
            decode timings (comparing 1.7B plain, 4B plain, GPU-resident surprise GM, and 2-branch
            concat MoRS).
  shared    Direction D: single layer-9 search & cosine gate shared across {1,2,3,5} layers (reusing
            cached pass-1 top-k from gm_size_news_pass1.pt) + base-entropy token skipping.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.cheap_pilot concat   --out runs/qwen3_1.7B_base/cheap_pilot/concat.json
    NPSCALE_TOKENIZER=qwen3 python -m npscale.cheap_pilot surprise --out runs/qwen3_1.7B_base/cheap_pilot/surprise.json
    NPSCALE_TOKENIZER=qwen3 python -m npscale.cheap_pilot shared   --out runs/qwen3_1.7B_base/cheap_pilot/shared.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import grad_memory_multi as gmm
from .clusterbma import fixed_share_logprobs
from .cost_bench import timed
from .knnlm import l2_topk
from .mixvariants import group_prior
from .mors_equal_flop import build_concat, dense_scores, splits, wnll
from .realtext import RT, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, in_context_lp, paired_ci, store_windows

EVALS = ("news2026_val", "fineweb_val", "code_val")
N_EVAL, Q, PREFIX = 512, 257, 64
CS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)


def scored_tokens(x):
    return int(x.shape[0] * (x.shape[1] - PREFIX))


def eval_row(lp, base, test, clean=None):
    r = {"nll": float(wnll(lp, test).mean()), **paired_ci(wnll(lp, test), wnll(base, test))}
    if clean is not None:
        r["clean_nll"] = float(wnll(lp, clean).mean())
        r["clean"] = paired_ci(wnll(lp, clean), wnll(base, clean))
    return r


def get_splits():
    from analysis.review_tables import compute_news2026_overlaps
    tune, test, clean = splits()
    if clean is None:
        ov = compute_news2026_overlaps()
        clean = test[ov[test] == 0.0]
    return tune, test, clean


# ---------------------------------------------------------------------------
# Direction A: Two-branch MoRS (base + concatenated top-k RAG)
# ---------------------------------------------------------------------------
def concat_main(a):
    from .rt_retrieval import DenseEncoder, DocRetriever
    from .tok import SP
    dev = "cuda"
    tune, test, clean = get_splits()
    model = load_rt_model(a.run, dev)
    encoder = DenseEncoder(dev)
    retriever = DocRetriever("news2026_20M.npz", encoder, 256, 0, dev)
    cache = {"news2026_20M.npz": (encoder, retriever)}
    xs = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0] for e in EVALS}

    # Warmup & time plain base on news2026_val
    in_context_lp(model, xs["news2026_val"][:16], None, PREFIX, bs=16, device=dev)
    base_lps, base_s = {}, {}
    for e in EVALS:
        lp, s = timed(lambda e=e: in_context_lp(model, xs[e], None, PREFIX, bs=16, device=dev))
        base_lps[e], base_s[e] = lp, s
    n_sc = scored_tokens(xs["news2026_val"])
    res = {"config": vars(a), "gpu": torch.cuda.get_device_name(), "scored_tokens": n_sc,
           "base": {e: {"nll": float(wnll(base_lps[e], test).mean()),
                        "clean_nll": float(wnll(base_lps[e], clean).mean()) if e == "news2026_val" else None,
                        "s": base_s[e], "ms_per_token": 1e3 * base_s[e] / n_sc} for e in EVALS},
           "concat": {}, "mors2": {}, "bma2": {}, "gated_mors2": {}}

    ids_of, sc_of, ret_s = {}, {}, {}
    for e in EVALS:
        (ids, sc, wfn), s = timed(lambda e=e: dense_scores("news2026_20M.npz", xs[e], max(a.ks), dev, cache))
        ids_of[e], sc_of[e], ret_s[e] = ids, sc, s
    windows_fn = wfn

    saved = {f"{e}__base": base_lps[e].astype(np.float32) for e in EVALS}
    bs_map = {1: 16, 2: 16, 4: 8, 8: 4, 16: 2}
    pr2 = group_prior(1, 0, 0.5, 0.5, 0.0)

    for k in a.ks:
        bs = bs_map.get(k, 2)
        res["concat"][str(k)], res["mors2"][str(k)], res["bma2"][str(k)] = {}, {}, {}
        for e in EVALS:
            pre = build_concat(windows_fn, ids_of[e], k, SP["pad"])
            in_context_lp(model, xs[e][:bs], pre[:bs], PREFIX, bs=bs, device=dev)
            lp, s = timed(lambda e=e, pre=pre, bs=bs: in_context_lp(model, xs[e], pre, PREFIX, bs=bs, device=dev))
            saved[f"{e}__concat{k}"] = lp.astype(np.float32)
            cl = clean if e == "news2026_val" else None
            rc = eval_row(lp, base_lps[e], test, cl)
            rc["s"] = s + ret_s[e]
            rc["x_base"] = (s + ret_s[e]) / base_s[e]
            res["concat"][str(k)][e] = rc

            m_lp = fixed_share_logprobs([base_lps[e], lp], 0.01, pr2)
            rm = eval_row(m_lp, base_lps[e], test, cl)
            rm["x_base"] = 1.0 + rc["x_base"]
            res["mors2"][str(k)][e] = rm

            b_lp = fixed_share_logprobs([base_lps[e], lp], 0.0, pr2)
            res["bma2"][str(k)][e] = eval_row(b_lp, base_lps[e], test, cl)
        print(f"k={k:2d} concat_clean={res['concat'][str(k)]['news2026_val']['clean_nll']:.3f} "
              f"mors2_clean={res['mors2'][str(k)]['news2026_val']['clean_nll']:.3f} "
              f"mors2_FW={res['mors2'][str(k)]['fineweb_val']['nll']:.3f} "
              f"x_base={res['mors2'][str(k)]['news2026_val']['x_base']:.2f}x", flush=True)

        # MiniLM top-1 cosine gate: thresholds from News tuning half quantiles (zero off-domain tuning)
        q_res = {}
        for q in (0.05, 0.10, 0.20, 0.30):
            thr = float(np.quantile(sc_of["news2026_val"][tune, 0], q))
            qr = {"thr": thr}
            for e in EVALS:
                cl = clean if e == "news2026_val" else None
                active = sc_of[e][:, 0] >= thr
                lp = saved[f"{e}__concat{k}"]
                m_lp = fixed_share_logprobs([base_lps[e], lp], 0.01, pr2)
                g_lp = np.where(active[:, None], m_lp, base_lps[e])
                row = eval_row(g_lp, base_lps[e], test, cl)
                af = float(active[test].mean())
                row["active_frac"] = af
                row["eff_x_base"] = 1.0 + ret_s[e] / base_s[e] + af * (res["concat"][str(k)][e]["x_base"] - ret_s[e] / base_s[e])
                qr[e] = row
            q_res[str(q)] = qr
        res["gated_mors2"][str(k)] = q_res

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out.replace(".json", "_lps.npz"), **saved)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


# ---------------------------------------------------------------------------
# Direction B: Surprise-filtered & quantized layer-9 GM + prefill/decode bench
# ---------------------------------------------------------------------------
def quant_values(vals_int8, vscale, idx_cpu, mode="int8", dev="cuda"):
    """Fetch values at ``idx_cpu`` and optionally apply lower-bit symmetric quantization."""
    v = vals_int8[idx_cpu].to(dev, non_blocking=True).float()
    sc = vscale[idx_cpu].to(dev, non_blocking=True)
    x = v * sc[..., None]
    if mode == "int8":
        return x
    if mode == "int4":
        # 15 symmetric levels [-7..7] per token using exact stored max scale (= 127 * sc)
        s = (sc * 127.0 / 7.0).clamp(min=1e-12)[..., None]
        return (x / s).round().clamp(-7, 7) * s
    if mode == "int2":
        # 4 uniform levels {-1.5, -0.5, +0.5, +1.5} * step, where step = mean(|x|)
        step = x.abs().mean(dim=-1, keepdim=True).clamp(min=1e-12)
        q = (x / step).floor().clamp(-2, 1) + 0.5
        return q * step
    if mode == "sign1":
        # 1-bit sign * per-token mean(|x|) (260 B/tok including fp32 scale)
        amp = x.abs().mean(dim=-1, keepdim=True)
        return torch.where(x >= 0, amp, -amp)
    raise ValueError(mode)


@torch.no_grad()
def search_subset(keys_norm_gpu, q_norm_gpu, k, q_chunk=8192):
    """Exact cosine top-k of ``q_norm_gpu`` against ``keys_norm_gpu`` (both unit-norm fp16 on GPU)."""
    kn = torch.ones(len(keys_norm_gpu), device=keys_norm_gpu.device)
    sims, idxs = [], []
    for s in range(0, len(q_norm_gpu), q_chunk):
        d, idx = l2_topk(q_norm_gpu[s:s + q_chunk], keys_norm_gpu, kn, k)
        sims.append((1.0 - 0.5 * d).clamp(-1.0, 1.0).cpu())
        idxs.append(idx.cpu())
    return torch.cat(sims), torch.cat(idxs)


@torch.no_grad()
def aggregate_subset(vals_int8, vscale, global_ids, sim, idx, k, temp, scale, mode="int8",
                     chunk=4096, dev="cuda"):
    """Weighted sum of top-k values in ``vals_int8[global_ids[idx]]`` with optional quantization."""
    N, d_out = len(sim), vals_int8.shape[1]
    out = torch.empty(N, d_out, dtype=torch.float16)
    for s in range(0, N, chunk):
        sm = sim[s:s + chunk, :k].to(dev)
        w = F.softmax(sm / (temp * scale), -1)
        gi = global_ids[idx[s:s + chunk, :k]]
        v = quant_values(vals_int8, vscale, gi, mode=mode, dev=dev)
        out[s:s + chunk] = torch.einsum("nk,nkd->nd", w, v).half().cpu()
    return out


@torch.no_grad()
def bench_prefill_gm(model, mod, t, x, keys_gpu, vals_cpu, vscale_cpu, k=64, n_gathers=1,
                     gpu_vals=None, gpu_vscale=None, bs=8, dev="cuda"):
    """Time deployed single-pass hook: 1 search over keys_gpu + n_gathers value gathers."""
    state = {"kn": torch.ones(len(keys_gpu), device=dev)}

    def hook(m, i, o):
        a = i[0]
        b, T, d_in = a.shape
        q = F.normalize(t.key(a.reshape(-1, d_in)).float(), dim=-1).half()
        d, idx = l2_topk(q, keys_gpu, state["kn"], k)
        sim = (1.0 - 0.5 * d).clamp(-1.0, 1.0)
        if "scale" not in state:
            state["scale"] = sim[:, 0].median().clamp(min=1e-3)
        w = F.softmax(sim / (0.3 * state["scale"]), -1)
        idx_c = None if gpu_vals is not None else idx.cpu()
        agg = None
        for _ in range(n_gathers):
            if gpu_vals is not None:
                v = gpu_vals[idx].float() * gpu_vscale[idx][..., None]
            else:
                v = vals_cpu[idx_c].to(dev, non_blocking=True).float() * vscale_cpu[idx_c].to(dev, non_blocking=True)[..., None]
            agg = torch.einsum("nk,nkd->nd", w, v)
        agg = agg / agg.pow(2).mean(-1, keepdim=True).median().sqrt().clamp(min=1e-30)
        rms = o.float().pow(2).mean(-1).median().sqrt()
        gate = (sim[:, 0] >= 0.7).float()[:, None]
        return o.float() - (0.15 * rms * agg * gate).view(b, T, -1)

    h = mod.register_forward_hook(hook)
    try:
        gmm.lps(model, x[:16], PREFIX, [], bs=bs, dev=dev)
        _, s = timed(lambda: gmm.lps(model, x, PREFIX, [], bs=bs, dev=dev))
    finally:
        h.remove()
    return s


@torch.no_grad()
def bench_decode(model, prompt_len, n_steps, bs=1, hook_mod=None, hook_fn=None, dev="cuda"):
    """Time bs-sequence KV-cached autoregressive decode of ``n_steps`` tokens (ms/step)."""
    hf = model.hf
    ids = torch.randint(10, 1000, (bs, prompt_len), device=dev)
    h = hook_mod.register_forward_hook(hook_fn) if hook_mod is not None else None
    try:
        # warmup
        with _autocast(dev):
            o = hf(input_ids=ids, use_cache=True)
            past = o.past_key_values
            nxt = torch.randint(10, 1000, (bs, 1), device=dev)
            for _ in range(5):
                o = hf(input_ids=nxt, past_key_values=past, use_cache=True)
                past = o.past_key_values

        def run():
            with _autocast(dev):
                o = hf(input_ids=ids, use_cache=True)
                past = o.past_key_values
                for _ in range(n_steps):
                    o = hf(input_ids=nxt, past_key_values=past, use_cache=True)
                    past = o.past_key_values
        _, s_total = timed(run)
        # separate prefill to report pure decode ms/token
        with _autocast(dev):
            _, s_pre = timed(lambda: hf(input_ids=ids, use_cache=True))
    finally:
        if h is not None:
            h.remove()
    return {"total_s": s_total, "prefill_ms": 1e3 * s_pre,
            "decode_ms_per_tok": 1e3 * max(s_total - s_pre, 1e-6) / n_steps}


def surprise_main(a):
    dev = "cuda"
    tune, test, clean = get_splits()
    tune_t = torch.as_tensor(tune)
    model = load_rt_model(a.run, dev)
    sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"])), a.store_tokens)
    n_tok = int(len(sw) * (sw.shape[1] - 1))
    print(f"building 9o store with loss & ||b|| over {n_tok:,} tokens (bs={a.bs})", flush=True)

    t = gmm.Target(model, "9o", n_tok, 256, "cos", "int8", dev)
    loss_tok = torch.empty(n_tok, dtype=torch.float16)
    gnorm_tok = torch.empty(n_tok, dtype=torch.float16)

    for p_ in model.parameters():
        p_.requires_grad_(False)
    cap = {}
    h_emb = model.wte.register_forward_hook(lambda m, i, o: o.detach().requires_grad_())

    def grab(m, i, o):
        o.retain_grad()
        cap["ao"] = (i[0].detach(), o)

    hf = t.mod.register_forward_hook(grab)
    t0 = time.time()
    try:
        lo = 0
        for s in range(0, len(sw), a.bs):
            xb = torch.as_tensor(sw[s:s + a.bs], device=dev)
            for scale in (gmm.LOSS_SCALE, 16.0, 1.0, 1 / 16):
                cap.clear()
                with _autocast(dev):
                    lg = model(xb[:, :-1])
                losses = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]),
                                         xb[:, 1:].reshape(-1), reduction="none")
                (losses.sum() * scale).backward()
                a_t, o_t = cap["ao"]
                grad = o_t.grad
                if grad is not None and torch.isfinite(grad).all():
                    ai = a_t.reshape(-1, a_t.shape[-1]).float()
                    bi = grad.float().reshape(-1, grad.shape[-1]) / scale
                    break
            else:
                a_t, o_t = cap["ao"]
                ai = a_t.reshape(-1, a_t.shape[-1]).float()
                bi = torch.zeros(len(ai), o_t.shape[-1], device=dev)
            t.put(lo, ai, bi)
            loss_tok[lo:lo + len(ai)] = losses.detach().half().cpu()
            gnorm_tok[lo:lo + len(ai)] = bi.norm(dim=-1).half().cpu()
            lo += len(ai)
            if lo % (1 << 22) < a.bs * (sw.shape[1] - 1):
                print(f"build: {lo:,}/{n_tok:,} tokens {time.time() - t0:.0f}s", flush=True)
    finally:
        hf.remove()
        h_emb.remove()
    build_s = time.time() - t0
    print(f"built in {build_s:.0f}s; loss median={float(loss_tok.float().median()):.3f} "
          f"p90={float(torch.quantile(loss_tok[:200000].float(), 0.9)):.3f} "
          f"gnorm median={float(gnorm_tok.float().median()):.3f}", flush=True)

    # Collect eval plain log-probs and layer-9 inputs/rms
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0] for e in EVALS}
    zero = lambda s, i: torch.zeros((), device=dev)
    plain_lp, eval_q, rms_out = {}, {}, {}
    for e, x in evals.items():
        plain_lp[e] = gmm.lps(model, x, PREFIX, [(t, zero)], bs=8, dev=dev)
        ins, ms = gmm.plain_io(model, [t], x, bs=8, dev=dev)
        A = ins["9o"].reshape(-1, ins["9o"].shape[-1])
        q = torch.cat([F.normalize(t.key(A[c:c + 8192].to(dev)).float(), dim=-1).half()
                       for c in range(0, len(A), 8192)])
        eval_q[e] = q
        rms_out[e] = float(ms["9o"][tune_t].median().sqrt())

    # Pre-normalize all keys on CPU in chunks (stays 10 GB)
    keys_norm = torch.empty_like(t.keys)
    for c in range(0, n_tok, 1 << 21):
        keys_norm[c:c + (1 << 21)] = F.normalize(t.keys[c:c + (1 << 21)].to(dev).float(), dim=-1).half().cpu()
    t.keys = None
    torch.cuda.empty_cache()

    res = {"config": vars(a), "gpu": torch.cuda.get_device_name(), "build_s": build_s,
           "store_tokens": n_tok,
           "base": {e: {"nll": float(wnll(plain_lp[e], test).mean()),
                        "clean_nll": float(wnll(plain_lp[e], clean).mean()) if e == "news2026_val" else None}
                    for e in EVALS},
           "experiments": {}, "timing": {}}
    saved = {f"{e}__plain": plain_lp[e].astype(np.float32) for e in EVALS}

    # Build index subsets
    rng = torch.Generator().manual_seed(0)
    subsets = [("full_100", torch.arange(n_tok, dtype=torch.long))]
    for crit, vec in (("loss", loss_tok), ("gnorm", gnorm_tok)):
        order = torch.argsort(vec.float(), descending=True)
        for p in (0.25, 0.10, 0.05):
            subsets.append((f"{crit}_{int(p * 100)}", order[:int(n_tok * p)].sort().values))
    subsets.append(("rand_10", torch.randperm(n_tok, generator=rng)[:int(n_tok * 0.10)].sort().values))

    # Evaluate each subset (and value quantization + k=16 on full_100 and loss_10)
    for name, gids in subsets:
        k_gpu = keys_norm[gids].to(dev)
        srch = {e: search_subset(k_gpu, eval_q[e], 64) for e in EVALS}
        del k_gpu
        torch.cuda.empty_cache()
        top1_t = srch["news2026_val"][0][:, 0].view(N_EVAL, Q - 1)[tune_t]
        scale = float(top1_t.median().clamp(min=1e-3))

        variants = [("int8", 64)]
        if name in ("full_100", "loss_10", "gnorm_10"):
            variants += [("int4", 64), ("int2", 64), ("sign1", 64), ("int8", 16)]

        for vmode, k_use in variants:
            tag = name if (vmode == "int8" and k_use == 64) else f"{name}_{vmode}_k{k_use}"
            agg = {}
            for e in EVALS:
                D = aggregate_subset(t.vals, t.vscale, gids, srch[e][0], srch[e][1],
                                     k_use, 0.3, scale, mode=vmode, dev=dev).view(N_EVAL, Q - 1, -1)
                rms_d = D[tune_t].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
                agg[e] = (D.float() / rms_d).half()

            exp_rec = {"n_kept": int(len(gids)), "vmode": vmode, "k": k_use, "scale": scale, "by_tau": {}}
            taus_here = (None, 0.7) if (tag in ("full_100", "loss_10", "gnorm_10", "rand_10")) else (0.7,)
            x_tune = evals["news2026_val"][tune]
            for tau in taus_here:
                # tune c on news2026_val tune half only (256 windows)
                best_c, best_tune = None, float("inf")
                sim_n = srch["news2026_val"][0][:, 0].view(N_EVAL, Q - 1)
                m_n = None if tau is None else (sim_n >= tau).half()[..., None]
                D_t = agg["news2026_val"][tune_t]
                m_t = None if m_n is None else m_n[tune_t]
                for c in (0.05, 0.1, 0.15, 0.2, 0.3):
                    def fn(s, i, D=D_t, m=m_t, ro=rms_out["news2026_val"], c=c):
                        d = D[s:s + len(i)] if m is None else D[s:s + len(i)] * m[s:s + len(i)]
                        return -c * ro * d.to(dev, non_blocking=True).float()
                    lp = gmm.lps(model, x_tune, PREFIX, [(t, fn)], bs=8, dev=dev)
                    v = float(wnll(lp, np.arange(len(tune))).mean())
                    if v < best_tune:
                        best_tune, best_c = v, c
                row = {"c": best_c, "tune_nll": best_tune, "active_frac": {}}
                for e in EVALS:
                    sim_e = srch[e][0][:, 0].view(N_EVAL, Q - 1)
                    m_e = None if tau is None else (sim_e >= tau).half()[..., None]
                    row["active_frac"][e] = 1.0 if tau is None else float((sim_e[:, PREFIX - 1:] >= tau).float().mean())
                    def fn(s, i, D=agg[e], m=m_e, ro=rms_out[e], c=best_c):
                        d = D[s:s + len(i)] if m is None else D[s:s + len(i)] * m[s:s + len(i)]
                        return -c * ro * d.to(dev, non_blocking=True).float()
                    lp = gmm.lps(model, evals[e], PREFIX, [(t, fn)], bs=8, dev=dev)
                    cl = clean if e == "news2026_val" else None
                    row[e] = eval_row(lp, plain_lp[e], test, cl)
                    if tau == 0.7 and vmode in ("int8", "int4", "sign1") and k_use == 64:
                        saved[f"{e}__{tag}_tau0.7"] = lp.astype(np.float32)
                exp_rec["by_tau"]["none" if tau is None else str(tau)] = row
            t07 = exp_rec["by_tau"]["0.7"]
            print(f"{tag:22s} n={len(gids):8,d} c={t07['c']:4g} "
                  f"all={t07['news2026_val']['nll']:.3f} clean={t07['news2026_val']['clean_nll']:.3f} "
                  f"FW={t07['fineweb_val']['nll']:.3f} code={t07['code_val']['nll']:.3f}", flush=True)
            res["experiments"][tag] = exp_rec

    # --- Measured V100 prefill & bs=1 KV-cached decode benchmarks ---
    x_news = evals["news2026_val"]
    gmm.lps(model, x_news[:16], PREFIX, [], bs=8, dev=dev)
    _, base_pre_s = timed(lambda: gmm.lps(model, x_news, PREFIX, [], bs=8, dev=dev))
    res["timing"]["prefill_base_s"] = base_pre_s
    res["timing"]["prefill"] = {}

    for label, frac, k_use, ng, on_gpu in [
        ("gm1_100pct_k64_host", 1.0, 64, 1, False),
        ("gm1_25pct_k64_host", 0.25, 64, 1, False),
        ("gm1_10pct_k64_host", 0.10, 64, 1, False),
        ("gm1_10pct_k16_host", 0.10, 16, 1, False),
        ("gm1_10pct_k64_gpu", 0.10, 64, 1, True),
        ("gm1_10pct_k16_gpu", 0.10, 16, 1, True),
        ("gm1_5pct_k16_gpu", 0.05, 16, 1, True),
        ("shared5L_100pct_k64_host", 1.0, 64, 5, False),
        ("shared5L_10pct_k64_host", 0.10, 64, 5, False),
        ("shared5L_10pct_k16_gpu", 0.10, 16, 5, True),
    ]:
        m = int(n_tok * frac)
        kg = keys_norm[:m].to(dev)
        gv = t.vals[:m].to(dev) if on_gpu else None
        gs = t.vscale[:m].to(dev) if on_gpu else None
        s = bench_prefill_gm(model, t.mod, t, x_news, kg, t.vals, t.vscale, k=k_use,
                             n_gathers=ng, gpu_vals=gv, gpu_vscale=gs, bs=8, dev=dev)
        res["timing"]["prefill"][label] = {"s": s, "x_base": s / base_pre_s}
        print(f"prefill {label:26s}: {s:.2f}s ({s / base_pre_s:.2f}x)", flush=True)
        del kg, gv, gs
        torch.cuda.empty_cache()

    # Decode benchmark (bs=1, 128 generated tokens after 256-token prompt)
    dec = {}
    dec["1.7B_plain_bs1"] = bench_decode(model, 256, 128, bs=1, dev=dev)
    # 2-branch MoRS (base + concat top-4 or top-8): batch=2, padded to concat length
    dec["1.7B_2branch_concat4_bs2"] = bench_decode(model, 4 * 256 + 256, 128, bs=2, dev=dev)
    dec["1.7B_2branch_concat8_bs2"] = bench_decode(model, 8 * 256 + 256, 128, bs=2, dev=dev)
    # 1L GM during bs=1 decode (2M keys = 10% surprise store, GPU-resident int8 values vs host values)
    for tag, frac, k_use, on_gpu in [
        ("1.7B_gm1_100pct_k64_host", 1.0, 64, False),
        ("1.7B_gm1_10pct_k64_gpu", 0.10, 64, True),
        ("1.7B_gm1_10pct_k16_gpu", 0.10, 16, True),
    ]:
        m = int(n_tok * frac)
        kg = keys_norm[:m].to(dev)
        kn = torch.ones(m, device=dev)
        gv = t.vals[:m].to(dev) if on_gpu else None
        gs = t.vscale[:m].to(dev) if on_gpu else None
        def dhook(m_, i, o, kg=kg, kn=kn, gv=gv, gs=gs, k_use=k_use):
            a = i[0]
            b, T, d_in = a.shape
            q = F.normalize(t.key(a.reshape(-1, d_in)).float(), dim=-1).half()
            d, idx = l2_topk(q, kg, kn, k_use)
            sim = (1.0 - 0.5 * d).clamp(-1.0, 1.0)
            w = F.softmax(sim / 0.25, -1)
            if gv is not None:
                v = gv[idx].float() * gs[idx][..., None]
            else:
                ic = idx.cpu()
                v = t.vals[ic].to(dev).float() * t.vscale[ic].to(dev)[..., None]
            agg = torch.einsum("nk,nkd->nd", w, v)
            return o + (0.01 * agg).to(o.dtype).view(b, T, -1)
        dec[tag] = bench_decode(model, 256, 128, bs=1, hook_mod=t.mod, hook_fn=dhook, dev=dev)
        del kg, kn, gv, gs
        torch.cuda.empty_cache()

    # Compare with plain Qwen3-4B decode
    del model, t, keys_norm
    torch.cuda.empty_cache()
    m4 = load_rt_model("qwen3_4B_base", dev)
    dec["4B_plain_bs1"] = bench_decode(m4, 256, 128, bs=1, dev=dev)
    del m4
    torch.cuda.empty_cache()
    b_ms = dec["1.7B_plain_bs1"]["decode_ms_per_tok"]
    for k_, v_ in dec.items():
        v_["x_1.7B"] = v_["decode_ms_per_tok"] / b_ms
        print(f"decode  {k_:28s}: {v_['decode_ms_per_tok']:.2f} ms/tok ({v_['x_1.7B']:.2f}x)", flush=True)
    res["timing"]["decode"] = dec

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out.replace(".json", "_lps.npz"), **saved)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


# ---------------------------------------------------------------------------
# Direction D: Layer-9 shared search & gate across multi-layer GM + entropy skip
# ---------------------------------------------------------------------------
@torch.no_grad()
def plain_entropy(model, x, bs=8, dev="cuda"):
    """(n, Q-1) per-token next-token Shannon entropy of the base model."""
    out = []
    model.eval()
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s:s + bs], device=dev)
        with _autocast(dev):
            lg = model(xb[:, :-1])
        lp = F.log_softmax(lg.float(), dim=-1)
        H = -(lp.exp() * lp).sum(-1)
        out.append(H.cpu().numpy())
    return np.concatenate(out)


def shared_main(a):
    dev = "cuda"
    tune, test, clean = get_splits()
    tune_t = torch.as_tensor(tune)
    model = load_rt_model(a.run, dev)
    names = ["2o", "9o", "16o", "23o", "27o"]
    targets = [gmm.StreamTarget(model, nm, 256, "cos", a.vmode, dev) for nm in names]
    t_by = {t.name: t for t in targets}
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0] for e in EVALS}
    ios = {e: gmm.plain_io(model, targets, x, bs=8, dev=dev) for e, x in evals.items()}
    rms_out = {e: {t.name: float(ios[e][1][t.name][tune_t].median().sqrt()) for t in targets} for e in EVALS}

    # Base logprobs & entropies
    zero = lambda s, i: torch.zeros((), device=dev)
    plain_lp = {e: gmm.lps(model, evals[e], PREFIX, [(targets[0], zero)], bs=8, dev=dev) for e in EVALS}
    ent = {e: plain_entropy(model, evals[e], bs=8, dev=dev) for e in EVALS}

    # Load cached pass-1 top-64 of layer 9o ONLY
    saved_p1 = torch.load(a.cache)
    p9 = saved_p1["9o"]
    t_by["9o"].abar = p9["abar"].to(dev)
    ip9, idx9 = p9["ip"].to(dev), p9["idx"].to(dev)
    del saved_p1, p9

    sizes = {e: N_EVAL * (Q - 1) for e in EVALS}
    offs = np.cumsum([0] + [sizes[e] for e in EVALS])
    w9 = torch.empty_like(ip9)
    for i, e in enumerate(EVALS):
        sl = slice(int(offs[i]), int(offs[i + 1]))
        ip = ip9[sl]
        sc = ip[:2048, 0].median().clamp(min=1e-3)
        w9[sl] = F.softmax(ip / (0.3 * sc), -1)

    j = idx9.reshape(-1)
    order = torch.argsort(j)
    js = j[order]
    qid = torch.arange(len(idx9), device=dev).repeat_interleave(idx9.shape[1])[order]
    w_ord = w9.reshape(-1)[order]
    ip9_cpu, idx9_cpu = ip9.cpu(), idx9.cpu()
    del ip9, idx9, w9, j, order
    torch.cuda.empty_cache()

    sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"])), a.store_tokens)
    n_store = len(sw) * (sw.shape[1] - 1)
    kn9 = torch.zeros(n_store, device=dev)
    acc = {t.name: torch.zeros(int(offs[-1]), t.d_out, dtype=torch.float32) for t in targets}

    t0 = time.time()
    for lo, ins, grads in gmm._store_inputs(model, sw, targets, a.bs2, dev, backward=True):
        kn9[lo:lo + len(ins["9o"])] = t_by["9o"].key(ins["9o"]).float().norm(dim=-1)
        l, r = torch.searchsorted(js, torch.tensor([lo, lo + len(ins["9o"])], device=dev)).tolist()
        if r > l:
            for c0 in range(l, r, 1 << 15):
                c1 = min(r, c0 + (1 << 15))
                pos = js[c0:c1] - lo
                q_cpu = qid[c0:c1].cpu()
                wc = w_ord[c0:c1, None]
                for t in targets:
                    v = t.quantized(grads[t.name])[pos]
                    acc[t.name].index_add_(0, q_cpu, (v * wc).cpu())
        if lo % (1 << 22) < a.bs2 * (sw.shape[1] - 1):
            print(f"shared pass 2: {lo:,}/{n_store:,} {time.time() - t0:.0f}s", flush=True)
    pass2_s = time.time() - t0
    del js, qid, w_ord

    # Build normalized deltas and exact layer-9 top-1 cosine gate
    kn9_cpu = kn9.cpu()
    del kn9
    mem = {e: {} for e in EVALS}
    top1cos9 = {}
    for i, e in enumerate(EVALS):
        sl = slice(int(offs[i]), int(offs[i + 1]))
        A = ios[e][0]["9o"].reshape(-1, ios[e][0]["9o"].shape[-1])
        qn = torch.cat([t_by["9o"].key(A[c:c + 16384].to(dev)).float().norm(dim=-1).cpu()
                        for c in range(0, len(A), 16384)])
        cos = ip9_cpu[sl] / (qn[:, None] * kn9_cpu[idx9_cpu[sl]]).clamp(min=1e-12)
        top1cos9[e] = cos.max(1).values.view(N_EVAL, Q - 1)
        for t in targets:
            D = acc[t.name][sl].half().view(N_EVAL, Q - 1, -1)
            rms_d = D[tune_t].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
            mem[e][t.name] = (D.float() / rms_d).half()
    del acc, ios, ip9_cpu, idx9_cpu, kn9_cpu

    groups = {
        "9o": ["9o"],
        "9o_16o": ["9o", "16o"],
        "9o_16o_23o": ["9o", "16o", "23o"],
        "all5": names,
    }
    groups = {g: v for g, v in groups.items() if g in a.groups}
    res = {"config": vars(a), "pass2_s": pass2_s,
           "base": {e: {"nll": float(wnll(plain_lp[e], test).mean()),
                        "clean_nll": float(wnll(plain_lp[e], clean).mean()) if e == "news2026_val" else None}
                    for e in EVALS},
           "shared": {}, "entropy_skip": {}}
    saved = {f"{e}__plain": plain_lp[e].astype(np.float32) for e in EVALS}

    x_tune = evals["news2026_val"][tune]
    for gname, gcols in groups.items():
        g_rec = {}
        for tau in (None, 0.6, 0.7, 0.8):
            best_c, best_tune = None, float("inf")
            m_n = None if tau is None else (top1cos9["news2026_val"] >= tau).half()[..., None]
            m_t = None if m_n is None else m_n[tune_t]
            for c in (0.02, 0.05, 0.1, 0.15, 0.2):
                fns = []
                for nm in gcols:
                    t = t_by[nm]
                    ro = rms_out["news2026_val"][nm]
                    def fn(s, i, D=mem["news2026_val"][nm][tune_t], m=m_t, ro=ro, c=c):
                        d = D[s:s + len(i)] if m is None else D[s:s + len(i)] * m[s:s + len(i)]
                        return -c * ro * d.to(dev, non_blocking=True).float()
                    fns.append((t, fn))
                lp = gmm.lps(model, x_tune, PREFIX, fns, bs=8, dev=dev)
                v = float(wnll(lp, np.arange(len(tune))).mean())
                if v < best_tune:
                    best_tune, best_c = v, c
            row = {"c": best_c, "tune_nll": best_tune, "active_frac": {}}
            for e in EVALS:
                m_e = None if tau is None else (top1cos9[e] >= tau).half()[..., None]
                row["active_frac"][e] = 1.0 if tau is None else float((top1cos9[e][:, PREFIX - 1:] >= tau).float().mean())
                fns = []
                for nm in gcols:
                    t = t_by[nm]
                    ro = rms_out[e][nm]
                    def fn(s, i, D=mem[e][nm], m=m_e, ro=ro, c=best_c):
                        d = D[s:s + len(i)] if m is None else D[s:s + len(i)] * m[s:s + len(i)]
                        return -c * ro * d.to(dev, non_blocking=True).float()
                    fns.append((t, fn))
                lp = gmm.lps(model, evals[e], PREFIX, fns, bs=8, dev=dev)
                cl = clean if e == "news2026_val" else None
                row[e] = eval_row(lp, plain_lp[e], test, cl)
                if tau in (None, 0.7):
                    saved[f"{e}__{gname}_tau{tau}"] = lp.astype(np.float32)
            tkey = "none" if tau is None else str(tau)
            g_rec[tkey] = row
            print(f"shared {gname:10s} tau={tkey:4s} c={best_c:4g} "
                  f"all={row['news2026_val']['nll']:.3f} clean={row['news2026_val']['clean_nll']:.3f} "
                  f"FW={row['fineweb_val']['nll']:.3f} code={row['code_val']['nll']:.3f}", flush=True)
        res["shared"][gname] = g_rec

    # Entropy-based token skipping (thresholds from News tuning half; applies to 9o and all5 at tau=0.7)
    h_tune = ent["news2026_val"][tune, PREFIX - 1:]
    for gname in [g for g in ("9o", "all5") if g in groups and not a.no_entropy_skip]:
        gcols = groups[gname]
        best_c = res["shared"][gname]["0.7"]["c"]
        es_rec = {}
        for sf in (0.0, 0.5, 0.7, 0.8, 0.9):
            hthr = -1.0 if sf == 0.0 else float(np.quantile(h_tune, sf))
            row = {"skip_target": sf, "h_thr": hthr, "c": best_c, "searched_frac": {}}
            for e in EVALS:
                hmask = torch.as_tensor(ent[e] >= hthr)
                gmask = top1cos9[e] >= 0.7
                m_e = (hmask & gmask).half()[..., None]
                row["searched_frac"][e] = float(hmask[:, PREFIX - 1:].float().mean())
                fns = []
                for nm in gcols:
                    t = t_by[nm]
                    ro = rms_out[e][nm]
                    def fn(s, i, D=mem[e][nm], m=m_e, ro=ro, c=best_c):
                        return -c * ro * (D[s:s + len(i)] * m[s:s + len(i)]).to(dev, non_blocking=True).float()
                    fns.append((t, fn))
                lp = gmm.lps(model, evals[e], PREFIX, fns, bs=8, dev=dev)
                cl = clean if e == "news2026_val" else None
                row[e] = eval_row(lp, plain_lp[e], test, cl)
            es_rec[str(sf)] = row
            print(f"entskip {gname:4s} skip={sf:.1f} searched_news={row['searched_frac']['news2026_val']:.2f} "
                  f"all={row['news2026_val']['nll']:.3f} clean={row['news2026_val']['clean_nll']:.3f} "
                  f"FW={row['fineweb_val']['nll']:.3f}", flush=True)
        res["entropy_skip"][gname] = es_rec

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out.replace(".json", "_lps.npz"), **saved)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("concat", "surprise", "shared"):
        s = sub.add_parser(name)
        s.add_argument("--run", default="qwen3_1.7B_base")
        s.add_argument("--out", required=True)
        if name == "concat":
            s.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16])
        elif name == "surprise":
            s.add_argument("--store_tokens", type=float, default=2e7)
            s.add_argument("--bs", type=int, default=8)
        else:
            s.add_argument("--store_tokens", type=float, default=2e7)
            s.add_argument("--bs2", type=int, default=4)
            s.add_argument("--cache", default="runs/qwen3_1.7B_base/gm_size_news_pass1.pt")
            s.add_argument("--vmode", choices=["int8", "sign1"], default="int8")
            s.add_argument("--groups", nargs="+", default=["9o", "9o_16o", "9o_16o_23o", "all5"])
            s.add_argument("--no_entropy_skip", action="store_true")
    a = p.parse_args(argv)
    {"concat": concat_main, "surprise": surprise_main, "shared": shared_main}[a.cmd](a)


if __name__ == "__main__":
    main()
