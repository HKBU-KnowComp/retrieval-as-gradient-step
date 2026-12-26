"""Review-requested ablations & baselines for gradient memory on Qwen3-1.7B-Base (layer 9 o_proj):

  1. Quantitative mechanism check & GRACE-style radius deferral:
     Measure per-domain top-1 cosine similarity, softmax entropy, and retrieved update norm;
     sweep cosine deferral threshold tau in {-inf, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8} (applying
     update only when top-1 cosine >= tau, else 0) to measure gain vs forgetting vs activation rate.
  2. GRACE-style learned codebook (Hartvigsen et al., 2023 adapted to 20M-token datastore):
     Partition 20M layer-9 unit-norm keys into M in {256, 1024} centroids via GPU k-means, learn
     one additive value vector v_m in R^{d_out} per codebook entry via AdamW on the 20M store
     tokens (frozen base weights), and evaluate with and without radius deferral tau.
  3. Hyperparameter sensitivity of gradient memory:
     Sweep k in {8, 16, 32, 64, 128, 256}, T in {0.1, 0.3, 1.0, 3.0}, and projection dim d in
     {64, 128, 256, 512}.

Evaluates on the exact same 512 windows (256 tune / 256 test split, seed 0) and prefix=64.

  NPSCALE_TOKENIZER=qwen3 python -m npscale.grad_memory_baselines \
      --run qwen3_1.7B_base --store wiki20M --tune_eval wikipedia_val \
      --evals wikipedia_val fineweb_val code_val \
      --out runs/qwen3_1.7B_base/grad_memory_review_ablations.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .grad_memory import LOSS_SCALE, lps_with_delta, module_of
from .grad_memory_multi import Target, build, plain_io
from .knnlm import l2_topk
from .realtext import RT, _autocast, load_corpus, load_rt_model, random_projection
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows


def window_nll(lp, rows):
    lp = lp[rows].astype(np.float64)
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0.0).sum(1) / m.sum(1)


@torch.no_grad()
def gpu_kmeans_cosine(keys_cpu, M, n_sample=2_000_000, iters=25, dev="cuda", seed=0):
    """Cosine k-means on projected keys (unit-normed before clustering)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(keys_cpu), min(n_sample, len(keys_cpu)), replace=False)
    x = F.normalize(keys_cpu[idx].to(dev).float(), dim=-1)
    # K-means++ style random init from data
    c = x[torch.randperm(len(x), device=dev)[:M]].clone()
    bs = 65536
    for it in range(iters):
        acc = torch.zeros_like(c)
        cnt = torch.zeros(M, device=dev)
        for s in range(0, len(x), bs):
            xb = x[s:s + bs]
            lbl = (xb @ c.T).argmax(dim=1)
            acc.index_add_(0, lbl, xb)
            cnt.index_add_(0, lbl, torch.ones(len(xb), device=dev))
        alive = cnt > 0
        c[alive] = F.normalize(acc[alive], dim=-1)
        if (~alive).any():
            c[~alive] = x[torch.randint(0, len(x), (int((~alive).sum()),), device=dev)]
    return c.half()  # (M, dim) unit-norm


def train_grace_codebook(model, mod, windows, abar, P, centroids, lr=5e-3, bs=8, dev="cuda"):
    """Train M additive codebook value vectors (M, d_out) at layer `mod` for 1 epoch on `windows`
    with frozen base weights (GRACE-style codebook value optimization)."""
    M = len(centroids)
    d_out = mod.out_features
    vals = torch.zeros(M, d_out, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.AdamW([vals], lr=lr, weight_decay=0.0)
    c_f = centroids.float()  # (M, dim)
    P_f = P.float()
    abar_f = abar.float()

    for p_ in model.parameters():
        p_.requires_grad_(False)

    def hook(m, inp, out):
        a = inp[0].float()
        k = a - abar_f
        k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        kp = F.normalize(k @ P_f, dim=-1)  # (B, T, dim)
        cid = (kp @ c_f.T).argmax(dim=-1)  # (B, T)
        return out.float() + vals[cid]

    h = mod.register_forward_hook(hook)
    n_win = len(windows)
    order = np.random.default_rng(0).permutation(n_win)
    t0 = time.time()
    loss_acc, steps = 0.0, 0
    try:
        for s in range(0, n_win, bs):
            idx = order[s:s + bs]
            xb = torch.as_tensor(windows[idx], device=dev)
            opt.zero_grad(set_to_none=True)
            with _autocast(dev):
                lg = model(xb[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([vals], 1.0)
            opt.step()
            loss_acc += float(loss)
            steps += 1
            if steps % 1000 == 0:
                print(f"GRACE M={M} step {steps}/{n_win // bs} loss={loss_acc / steps:.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
    finally:
        h.remove()
    return vals.detach()


@torch.no_grad()
def eval_grace_codebook(model, mod, evals, abar, P, centroids, vals, plain_wnll, tune, test,
                        tune_eval, taus, cs, prefix=64, dev="cuda", clean_test=None):
    """Evaluate GRACE codebook across deferral thresholds tau and step scales c."""
    c_f = centroids.float()
    P_f = P.float()
    abar_f = abar.float()

    # Precompute nearest centroid id and cosine similarity per eval set
    eval_cid, eval_sim = {}, {}
    for e, x in evals.items():
        cids, sims = [], []
        cap = {}
        h = mod.register_forward_hook(lambda m, i, o: cap.__setitem__("a", i[0].detach()))
        try:
            for s in range(0, len(x), 8):
                xb = torch.as_tensor(x[s:s + 8], device=dev)
                with _autocast(dev):
                    model(xb[:, :-1])
                a = cap["a"].float()
                k = a - abar_f
                k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                kp = F.normalize(k @ P_f, dim=-1)
                sim, cid = (kp @ c_f.T).max(dim=-1)
                cids.append(cid.cpu())
                sims.append(sim.cpu())
        finally:
            h.remove()
        eval_cid[e] = torch.cat(cids)
        eval_sim[e] = torch.cat(sims)

    out = {"by_tau": {}, "mean_top1_sim": {e: float(eval_sim[e][:, prefix - 1:].mean()) for e in evals}}
    for tau in taus:
        best_c, best_tune = None, float("inf")
        x_te = evals[tune_eval]
        cid_te, sim_te = eval_cid[tune_eval], eval_sim[tune_eval]
        for c_scale in cs:
            def dfn(s, a, _cid=cid_te, _sim=sim_te, _c=c_scale, _tau=tau):
                b = len(a)
                cid_b = _cid[s:s + b].to(dev)
                mask = (_sim[s:s + b].to(dev) >= _tau).float()[..., None]
                return _c * mask * vals[cid_b]
            lp = lps_with_delta(model, mod, x_te, prefix, dfn, dev=dev)
            wn = window_nll(lp, tune).mean()
            if wn < best_tune:
                best_tune = float(wn)
                best_c = c_scale

        row = {"tau": tau, "best_c": best_c, "tune_nll": best_tune, "active_frac": {}}
        for e, x in evals.items():
            cid_e, sim_e = eval_cid[e], eval_sim[e]
            row["active_frac"][e] = float((sim_e[:, prefix - 1:] >= tau).float().mean())
            def dfn(s, a, _cid=cid_e, _sim=sim_e, _c=best_c, _tau=tau):
                b = len(a)
                cid_b = _cid[s:s + b].to(dev)
                mask = (_sim[s:s + b].to(dev) >= _tau).float()[..., None]
                return _c * mask * vals[cid_b]
            lp = lps_with_delta(model, mod, x, prefix, dfn, dev=dev)
            row[e] = paired_ci(window_nll(lp, test), plain_wnll[e][test])
            if clean_test is not None and e == tune_eval:
                row[f"{e}_clean"] = paired_ci(window_nll(lp, clean_test), plain_wnll[e][clean_test])
        out["by_tau"][str(tau)] = row
        summary = "  ".join(f"{e}:{row[e]['diff']:+.4f}({row['active_frac'][e]*100:.0f}%)" for e in evals)
        print(f"  GRACE M={len(vals)} tau={tau:5g} c={best_c:4g} | {summary}", flush=True)
    return out


@torch.no_grad()
def search_cos_topk(t, ain_cpu, k_max, dim=256, key_chunk=2_000_000, dev="cuda"):
    """Exact top-k by cosine similarity using the first `dim` orthonormal projection columns."""
    torch.cuda.empty_cache()
    n, T, _ = ain_cpu.shape
    a = ain_cpu.reshape(n * T, -1)
    q = torch.cat([F.normalize(t.key(a[c:c + 8192].to(dev))[:, :dim].float(), dim=-1).half()
                   for c in range(0, len(a), 8192)])
    best_d, best_i = None, None
    for s in range(0, len(t.keys), key_chunk):
        kc_f = t.keys[s:s + key_chunk, :dim].to(dev).float()
        kc_f = F.normalize(kc_f, dim=-1)
        kc = kc_f.half()
        del kc_f
        kn = torch.ones(len(kc), device=dev)
        d, idx = l2_topk(q, kc, kn, k_max)
        idx = idx + s
        if best_d is None:
            best_d, best_i = d, idx
        else:
            cd = torch.cat([best_d, d], dim=1)
            ci = torch.cat([best_i, idx], dim=1)
            best_d, o = cd.topk(k_max, dim=1, largest=False)
            best_i = ci.gather(1, o)
        del kc, kn
    # Convert squared L2 on unit sphere back to cosine similarity: cos = 1 - d/2
    sim = (1.0 - 0.5 * best_d).clamp(-1.0, 1.0)
    return sim.cpu(), best_i.cpu()


@torch.no_grad()
def aggregate_from_search(t, sim_cpu, idx_cpu, k, temp, scale, chunk=4096, dev="cuda"):
    """Compute softmax-weighted retrieved gradient (N, d_out) fp16 on CPU + mean softmax entropy."""
    N = len(sim_cpu)
    d_out = t.vals.shape[1]
    out = torch.empty(N, d_out, dtype=torch.float16)
    ent_sum = 0.0
    for c in range(0, N, chunk):
        sl = slice(c, c + chunk)
        s = sim_cpu[sl, :k].to(dev).float()
        w = F.softmax(s / (temp * scale), dim=-1)
        ent_sum += float(-(w * w.clamp(min=1e-12).log()).sum(-1).sum())
        v = t.values(idx_cpu[sl, :k])
        out[sl] = torch.einsum("ck,ckd->cd", w, v).half().cpu()
    return out, ent_sum / N


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base")
    p.add_argument("--store", default="wiki20M", choices=list(STORE_PATHS))
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--tune_eval", default="wikipedia_val", choices=list(EVAL_FILES))
    p.add_argument("--evals", nargs="+", default=["wikipedia_val", "fineweb_val", "code_val"],
                   choices=list(EVAL_FILES))
    p.add_argument("--layer", type=int, default=9)
    p.add_argument("--kind", default="o", choices=["o", "down"])
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--grace_ms", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--zero_overlap_npy", default=None,
                   help="Optional .npy of per-window 13-gram overlap fractions for tune_eval; "
                        "adds a <tune_eval>_clean (0% overlap) summary alongside full test.")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    dev = "cuda"
    model = load_rt_model(a.run, dev)
    mod = module_of(model, a.layer, a.kind)
    tname = f"{a.layer}{a.kind}"
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    perm = np.random.default_rng(0).permutation(a.n)
    tune = np.sort(perm[:a.n // 2])
    test = np.sort(perm[a.n // 2:])
    clean_test = None
    if a.zero_overlap_npy:
        ov = np.load(a.zero_overlap_npy)
        clean_test = test[ov[test] == 0.0]
        print(f"zero-overlap test subset: {len(clean_test)}/{len(test)}", flush=True)
    tune_t = torch.as_tensor(tune)

    # Plain log-probs
    zero = lambda s, x: torch.zeros((), device=dev)
    plain_wnll = {}
    for e, x in evals.items():
        lp = lps_with_delta(model, mod, x, a.prefix, zero, dev=dev)
        plain_wnll[e] = window_nll(lp, np.arange(a.n))
        print(f"plain {e}: test={plain_wnll[e][test].mean():.4f}", flush=True)

    sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), a.store_tokens)
    results = {
        "config": vars(a),
        "plain_test": {e: float(plain_wnll[e][test].mean()) for e in a.evals},
    }

    # Build dim=512 orthonormal projection once; slicing [:, :d] yields exact Haar-random projections for d<=512
    print("=== Building d=512 cos gradient memory (single pass for d in 64..512) ===", flush=True)
    targets = build(model, sw, [tname], dim=512, key_norm="cos", val_dtype="int8", bs=4, dev=dev)
    t = targets[0]

    # Collect plain_io for evals
    eval_ain, eval_rms_out = {}, {}
    for e, x in evals.items():
        ins, ms = plain_io(model, [t], x, dev=dev)
        eval_ain[e] = ins[tname]
        eval_rms_out[e] = float(ms[tname][tune_t].median().sqrt())

    # Exact top-256 search at default dim=256 once per eval set
    print("=== Searching top-256 cosine neighbors (d=256) ===", flush=True)
    search_res = {}
    for e in a.evals:
        sim, idx = search_cos_topk(t, eval_ain[e], k_max=256, dim=256, dev=dev)
        search_res[e] = (sim, idx)
    n_win, T_len = eval_ain[a.tune_eval].shape[:2]
    top1_tune = search_res[a.tune_eval][0][:, 0].view(n_win, T_len)[tune_t]
    scale = float(top1_tune.median().clamp(min=1e-3))

    # --- Part 1: Quantitative mechanism check & radius deferral (k=64, T=0.3) ---
    print("=== Part 1: Radius deferral & kernel activation diagnostics ===", flush=True)
    agg64 = {}
    mech_diag = {"scale": scale, "per_eval": {}}
    for e in a.evals:
        sim, idx = search_res[e]
        agg, ent = aggregate_from_search(t, sim, idx, k=64, temp=0.3, scale=scale, dev=dev)
        agg = agg.view(n_win, T_len, -1)
        agg64[e] = agg
        top1_scored = sim[:, 0].view(n_win, T_len)[:, a.prefix - 1:]
        norm_scored = agg[:, a.prefix - 1:].float().pow(2).mean(-1).sqrt()
        mech_diag["per_eval"][e] = {
            "mean_top1_cos": float(top1_scored.mean()),
            "median_top1_cos": float(top1_scored.median()),
            "p90_top1_cos": float(torch.quantile(top1_scored.reshape(-1), 0.9)),
            "softmax_entropy": float(ent),
            "unscaled_update_rms": float(norm_scored.mean()),
        }
        print(f"  diag {e}: top1_cos={mech_diag['per_eval'][e]['mean_top1_cos']:.4f} "
              f"ent={ent:.3f} raw_rms={mech_diag['per_eval'][e]['unscaled_update_rms']:.4e}", flush=True)

    # Normalize agg64 by tuning rms on tune_eval (same convention as grad_memory_multi)
    base_rms = float(agg64[a.tune_eval][tune_t].float().pow(2).mean(2).median().sqrt().clamp(min=1e-30))
    cs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35]
    taus = [-1.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    deferral = {}
    for tau in taus:
        best_c, best_tune = None, float("inf")
        sim_te = search_res[a.tune_eval][0][:, 0].view(n_win, T_len)
        for c_val in cs:
            def dfn(s, _a, _agg=agg64[a.tune_eval], _sim=sim_te, _c=c_val, _tau=tau, _ro=eval_rms_out[a.tune_eval]):
                b = len(_a)
                mask = (_sim[s:s + b] >= _tau).float()[..., None].to(dev)
                return -(_c * _ro / base_rms) * mask * _agg[s:s + b].to(dev).float()
            lp = lps_with_delta(model, mod, evals[a.tune_eval], a.prefix, dfn, dev=dev)
            wn = window_nll(lp, tune).mean()
            if wn < best_tune:
                best_tune = float(wn)
                best_c = c_val
        row = {"tau": tau, "best_c": best_c, "tune_nll": best_tune, "active_frac": {}}
        for e in a.evals:
            sim_e = search_res[e][0][:, 0].view(n_win, T_len)
            row["active_frac"][e] = float((sim_e[:, a.prefix - 1:] >= tau).float().mean())
            def dfn(s, _a, _agg=agg64[e], _sim=sim_e, _c=best_c, _tau=tau, _ro=eval_rms_out[e]):
                b = len(_a)
                mask = (_sim[s:s + b] >= _tau).float()[..., None].to(dev)
                return -(_c * _ro / base_rms) * mask * _agg[s:s + b].to(dev).float()
            lp = lps_with_delta(model, mod, evals[e], a.prefix, dfn, dev=dev)
            row[e] = paired_ci(window_nll(lp, test), plain_wnll[e][test])
            if clean_test is not None and e == a.tune_eval:
                row[f"{e}_clean"] = paired_ci(window_nll(lp, clean_test), plain_wnll[e][clean_test])
        deferral[str(tau)] = row
        summary = "  ".join(f"{e}:{row[e]['diff']:+.4f}({row['active_frac'][e]*100:.0f}%)" for e in a.evals)
        print(f"  GM-defer tau={tau:5g} c={best_c:4g} | {summary}", flush=True)
    results["mechanism"] = mech_diag
    results["gm_deferral"] = deferral

    # --- Part 2: Hyperparameter sensitivity (k and T) ---
    print("=== Part 2: Hyperparameter sensitivity (k, T, c) ===", flush=True)
    sens_k = {}
    for k in (8, 16, 32, 64, 128, 256):
        aggs = {e: aggregate_from_search(t, *search_res[e], k=k, temp=0.3, scale=scale, dev=dev)[0].view(n_win, T_len, -1)
                for e in a.evals}
        b_rms = float(aggs[a.tune_eval][tune_t].float().pow(2).mean(2).median().sqrt().clamp(min=1e-30))
        best_c, best_tune = None, float("inf")
        c_curve = {}
        for c_val in cs:
            def dfn(s, _a, _agg=aggs[a.tune_eval], _c=c_val, _ro=eval_rms_out[a.tune_eval], _br=b_rms):
                return -(_c * _ro / _br) * _agg[s:s + len(_a)].to(dev).float()
            lp = lps_with_delta(model, mod, evals[a.tune_eval], a.prefix, dfn, dev=dev)
            wn_tune = float(window_nll(lp, tune).mean())
            if k == 64:
                c_curve[str(c_val)] = paired_ci(window_nll(lp, test), plain_wnll[a.tune_eval][test])
            if wn_tune < best_tune:
                best_tune, best_c = wn_tune, c_val
        row = {"k": k, "best_c": best_c}
        for e in a.evals:
            def dfn(s, _a, _agg=aggs[e], _c=best_c, _ro=eval_rms_out[e], _br=b_rms):
                return -(_c * _ro / _br) * _agg[s:s + len(_a)].to(dev).float()
            lp = lps_with_delta(model, mod, evals[e], a.prefix, dfn, dev=dev)
            row[e] = paired_ci(window_nll(lp, test), plain_wnll[e][test])
        sens_k[str(k)] = row
        if k == 64:
            results["sensitivity_c"] = c_curve
        print(f"  sens k={k:3d} c={best_c:4g} | " + "  ".join(f"{e}:{row[e]['diff']:+.4f}" for e in a.evals), flush=True)
    results["sensitivity_k"] = sens_k

    sens_T = {}
    for temp in (0.1, 0.3, 1.0, 3.0):
        aggs = {e: aggregate_from_search(t, *search_res[e], k=64, temp=temp, scale=scale, dev=dev)[0].view(n_win, T_len, -1)
                for e in a.evals}
        b_rms = float(aggs[a.tune_eval][tune_t].float().pow(2).mean(2).median().sqrt().clamp(min=1e-30))
        best_c, best_tune = None, float("inf")
        for c_val in cs:
            def dfn(s, _a, _agg=aggs[a.tune_eval], _c=c_val, _ro=eval_rms_out[a.tune_eval], _br=b_rms):
                return -(_c * _ro / _br) * _agg[s:s + len(_a)].to(dev).float()
            lp = lps_with_delta(model, mod, evals[a.tune_eval], a.prefix, dfn, dev=dev)
            wn_tune = float(window_nll(lp, tune).mean())
            if wn_tune < best_tune:
                best_tune, best_c = wn_tune, c_val
        row = {"T": temp, "best_c": best_c}
        for e in a.evals:
            def dfn(s, _a, _agg=aggs[e], _c=best_c, _ro=eval_rms_out[e], _br=b_rms):
                return -(_c * _ro / _br) * _agg[s:s + len(_a)].to(dev).float()
            lp = lps_with_delta(model, mod, evals[e], a.prefix, dfn, dev=dev)
            row[e] = paired_ci(window_nll(lp, test), plain_wnll[e][test])
        sens_T[str(temp)] = row
        print(f"  sens T={temp:3g} c={best_c:4g} | " + "  ".join(f"{e}:{row[e]['diff']:+.4f}" for e in a.evals), flush=True)
    results["sensitivity_T"] = sens_T

    # --- Part 3: Projection dimension sensitivity (d=64, 128, 256, 512) from the single d=512 build ---
    print("=== Part 3: Projection dim sensitivity (from single d=512 build) ===", flush=True)
    sens_d = {"256": sens_k["64"]}
    for dim in (64, 128, 512):
        sr_d = {e: search_cos_topk(t, eval_ain[e], k_max=64, dim=dim, dev=dev) for e in a.evals}
        sc_d = float(sr_d[a.tune_eval][0][:, 0].view(n_win, T_len)[tune_t].median().clamp(min=1e-3))
        aggs = {e: aggregate_from_search(t, *sr_d[e], k=64, temp=0.3, scale=sc_d, dev=dev)[0].view(n_win, T_len, -1)
                for e in a.evals}
        b_rms = float(aggs[a.tune_eval][tune_t].float().pow(2).mean(2).median().sqrt().clamp(min=1e-30))
        best_c, best_tune = None, float("inf")
        for c_val in cs:
            def dfn(s, _a, _agg=aggs[a.tune_eval], _c=c_val, _ro=eval_rms_out[a.tune_eval], _br=b_rms):
                return -(_c * _ro / _br) * _agg[s:s + len(_a)].to(dev).float()
            lp = lps_with_delta(model, mod, evals[a.tune_eval], a.prefix, dfn, dev=dev)
            wn_tune = float(window_nll(lp, tune).mean())
            if wn_tune < best_tune:
                best_tune, best_c = wn_tune, c_val
        row = {"dim": dim, "best_c": best_c}
        for e in a.evals:
            def dfn(s, _a, _agg=aggs[e], _c=best_c, _ro=eval_rms_out[e], _br=b_rms):
                return -(_c * _ro / _br) * _agg[s:s + len(_a)].to(dev).float()
            lp = lps_with_delta(model, mod, evals[e], a.prefix, dfn, dev=dev)
            row[e] = paired_ci(window_nll(lp, test), plain_wnll[e][test])
        sens_d[str(dim)] = row
        print(f"  sens d={dim:3d} c={best_c:4g} | " + "  ".join(f"{e}:{row[e]['diff']:+.4f}" for e in a.evals), flush=True)
    results["sensitivity_dim"] = sens_d

    # Save partial results before GRACE codebook training (so mechanism + sensitivity are already on disk!)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)

    # --- Part 4: GRACE-style learned codebook (M=256 and M=1024, using d=256 keys) ---
    print("=== Part 4: GRACE-style learned codebook ===", flush=True)
    keys256 = t.keys[:, :256].clone()
    P256 = t.P[:, :256].clone()
    abar_saved = t.abar.clone()
    t.release()
    del targets, t
    torch.cuda.empty_cache()

    grace_res = {}
    for M in a.grace_ms:
        torch.cuda.empty_cache()
        t0 = time.time()
        centroids = gpu_kmeans_cosine(keys256, M=M, dev=dev)
        print(f"  k-means M={M} done in {time.time() - t0:.1f}s", flush=True)
        g_vals = train_grace_codebook(model, mod, sw, abar_saved, P256, centroids, lr=5e-3, bs=4, dev=dev)
        grace_res[f"M{M}"] = eval_grace_codebook(
            model, mod, evals, abar_saved, P256, centroids, g_vals, plain_wnll, tune, test,
            a.tune_eval, taus=[-1.0, 0.3, 0.5, 0.6, 0.7], cs=[0.25, 0.5, 1.0], prefix=a.prefix, dev=dev,
            clean_test=clean_test)
    results["grace_codebook"] = grace_res

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
