"""Equal-FLOP document baselines and MoRS prior sensitivity on Qwen3-1.7B.

From saved per-document log-probs (no extra LM forwards):
  * top-1 document, pure Bayesian model averaging (alpha = 0), and fixed-share
    MoRS at alpha in {0.001, 0.01, 0.05}
  * prior sensitivity over pi(LM), with and without one gradient-memory expert

GPU:
  * REPLUG: the same 16 MiniLM passages, mixed by a softmax over their cosine
    scores (temperature tuned on the datastore's own domain)
  * concatenated top-k RAG (k in {4, 8}; k = 1 is the saved top-1 document)

    NPSCALE_TOKENIZER=qwen3 python -m npscale.mors_equal_flop \
        --out runs/qwen3_1.7B_base/mors_equal_flop_baselines.json
"""
import argparse
import json
import os

import numpy as np
import torch

from .clusterbma import fixed_share_logprobs
from .mixvariants import group_prior
from .realtext import RT, load_corpus
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, in_context_lp, left_pack, paired_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "runs", "qwen3_1.7B_base")
ALPHAS = (0.0, 0.001, 0.01, 0.05)
TAUS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
PIS = (0.05, 0.125, 0.33, 0.5, 0.75)
PREFIX = 64

# (npz, eval, store-key, store file, tune temperature / prior on this slice)
SLICES = [
    ("news2026_s20M_lps.npz", "news2026_val", "news2026_20M", "news2026_20M.npz", True),
    ("news2026_s20M_lps.npz", "fineweb_val", "news2026_20M", "news2026_20M.npz", False),
    ("news2026_s20M_lps.npz", "code_val", "news2026_20M", "news2026_20M.npz", False),
    ("knn_bma_dense_lps.npz", "wikipedia_val", "wikipedia", "wiki_store.npz", True),
    ("knn_bma_dense_lps.npz", "fineweb_val", "wikipedia", "wiki_store.npz", False),
    ("knn_bma_dense_lps.npz", "code_val", "wikipedia", "wiki_store.npz", False) if False else None,
    ("knn_bma_dense_lps.npz", "fineweb_val", "fineweb", "fineweb_train.npz", True),
    ("domain_s20M_lps.npz", "code_val", "code20M", "code_extra_20M.npz", True),
    ("domain_s20M_lps.npz", "fineweb_val", "code20M", "code_extra_20M.npz", False),
    ("domain_s20M_lps.npz", "wikipedia_val", "code20M", "code_extra_20M.npz", False),
]
SLICES = [s for s in SLICES if s is not None]


def wnll(lp, rows):
    lp = np.asarray(lp, np.float64)[rows]
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0.0).sum(1) / np.maximum(m.sum(1), 1)


def splits():
    perm = np.random.default_rng(0).permutation(512)
    tune, test = np.sort(perm[:256]), np.sort(perm[256:])
    clean = None
    cache = "/tmp/news2026_overlaps_seed0.npy"
    if os.path.exists(cache):
        ov = np.load(cache)
        clean = test[ov[test] == 0.0]
    return tune, test, clean


def mix_logprobs(lps, alpha, log_prior):
    return fixed_share_logprobs(np.stack(lps, 0), alpha, log_prior)


def score_mix(lps, alpha, log_prior, base, rows):
    lp = mix_logprobs(lps, alpha, log_prior)
    return paired_ci(wnll(lp, rows), wnll(base, rows))


def replug_lp(docs, scores, tau):
    """docs (K, n, T), scores (n, K) cosine. Static softmax ensemble, no base model."""
    logw = scores / tau
    logw = logw - np.logaddexp.reduce(logw, axis=1, keepdims=True)
    obs = np.nan_to_num(docs, nan=0.0)
    mix = np.logaddexp.reduce(logw.T[:, :, None] + obs, axis=0)
    return np.where(np.isnan(docs[0]), np.nan, mix)


def cpu_methods(z, key, gm, tune, test, clean):
    base = z[key + "__base"]
    docs = [z[key + "__docs"][i] for i in range(z[key + "__docs"].shape[0])]
    out = {"top1": paired_ci(wnll(docs[0], test), wnll(base, test))}
    if clean is not None and "news2026_val" in key:
        out["top1_clean"] = paired_ci(wnll(docs[0], clean), wnll(base, clean))
    prior_docs = group_prior(len(docs), 0, 0.5, 0.5, 0.0)
    for a in ALPHAS:
        name = "bma" if a == 0.0 else f"share{a}"
        out[name] = score_mix([base] + docs, a, prior_docs, base, test)
        if clean is not None and "news2026_val" in key:
            out[name + "_clean"] = score_mix([base] + docs, a, prior_docs, base, clean)
    for pi in PIS:
        pr = group_prior(len(docs), 0, pi, 1.0 - pi, 0.0)
        out[f"prior{pi}"] = score_mix([base] + docs, 0.01, pr, base, test)
        if gm is not None:
            prg = group_prior(len(docs), 1, pi, (1.0 - pi) / 2, (1.0 - pi) / 2)
            out[f"prior{pi}_gm"] = score_mix([base] + docs + [gm], 0.01, prg, base, test)
    if gm is not None:
        pr = group_prior(len(docs), 1, 1 / 3, 1 / 3, 1 / 3)
        for a in ALPHAS:
            name = "bma_gm" if a == 0.0 else f"share{a}_gm"
            out[name] = score_mix([base] + docs + [gm], a, pr, base, test)
            if clean is not None and "news2026_val" in key:
                out[name + "_clean"] = score_mix([base] + docs + [gm], a, pr, base, clean)
    return out


def load_gm(eval_name):
    """One gradient-memory expert aligned with the saved document log-probs, or None."""
    if eval_name in ("news2026_val", "fineweb_val", "code_val"):
        path = os.path.join(RUN, "grad_memory_news2026_depth.npz")
        key = f"{eval_name}__news2026_20M__all:soft0.3_c0.05"
        if os.path.exists(path):
            z = np.load(path)
            if key in z.files:
                return z[key]
    return None


def dense_scores(store_file, queries, k, dev, cache):
    """Top-k MiniLM window ids and cosine scores. Ids index the DocIndex window order."""
    from .rt_retrieval import decode
    encoder, index = cache[store_file]
    q = encoder(decode(queries[:, :PREFIX]), keep_end=True)
    # scores against the (possibly token-restricted) key matrix, then map ids
    keys = index.keys
    best_s = best_i = None
    chunk = 262144
    for s in range(0, len(keys), chunk):
        sc = (q @ keys[s:s + chunk].T).float()
        v, i = sc.topk(min(k, sc.shape[1]), dim=1)
        i = i + s
        if best_s is not None:
            v, o = torch.cat([best_s, v], 1).topk(k, dim=1)
            i = torch.cat([best_i, i], 1).gather(1, o)
        best_s, best_i = v, i
    ids = best_i.cpu().numpy()
    if index.sel is not None:
        ids = index.sel[ids]
    scores = best_s.cpu().numpy().astype(np.float64)
    windows = index.windows
    return ids, scores, windows


def build_concat(windows_fn, ids, k, pad):
    win = windows_fn(ids[:, :k].reshape(-1), 256).reshape(len(ids), k, 256)
    parts = []
    for i in range(len(win)):
        toks = [r[r != pad] for r in win[i]]
        parts.append(np.concatenate(toks) if any(len(t) for t in toks) else np.zeros(1, np.int64))
    width = max(len(p) for p in parts)
    pre = np.full((len(parts), width), pad, np.int64)
    for i, p in enumerate(parts):
        pre[i, width - len(p):] = p
    return pre


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(RUN, "mors_equal_flop_baselines.json"))
    p.add_argument("--skip_gpu", action="store_true")
    p.add_argument("--concat_ks", type=int, nargs="+", default=[4, 8])
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    tune, test, clean = splits()
    archives = {}
    res = {"config": {"alphas": ALPHAS, "taus": TAUS, "pis": PIS, "concat_ks": a.concat_ks}, "slices": {}}

    gm_cache = {}
    for npz, ev, store, _file, _tune in SLICES:
        z = archives.setdefault(npz, np.load(os.path.join(RUN, npz)))
        key = f"{ev}__{store}"
        if key + "__docs" not in z.files:
            print("missing", key, flush=True)
            continue
        gm = None
        if store == "news2026_20M":
            gm = gm_cache.setdefault(ev, load_gm(ev))
        row = cpu_methods(z, key, gm, tune, test, clean if ev == "news2026_val" else None)
        res["slices"][key] = row
        print(key, {m: round(row[m]["diff"], 4) for m in ("top1", "bma", "share0.01") if m in row}, flush=True)

    if not a.skip_gpu:
        os.environ.setdefault("NPSCALE_TOKENIZER", "qwen3")
        from .realtext import load_rt_model
        from .rt_retrieval import DenseEncoder, DocRetriever
        from .tok import SP
        model = load_rt_model("qwen3_1.7B_base", a.device)
        encoder = DenseEncoder(a.device)
        cache = {}
        for _npz, _ev, _store, sfile, _t in SLICES:
            if sfile not in cache:
                print("index", sfile, flush=True)
                cache[sfile] = (encoder, DocRetriever(sfile, encoder, 256, 0, a.device))
        retrieved = {}
        tau_of = {}
        for npz, ev, store, sfile, is_target in SLICES:
            key = f"{ev}__{store}"
            if key not in res["slices"]:
                continue
            z = archives[npz]
            x, _ = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[ev])), 512, 257)
            ids, scores, windows_fn = dense_scores(sfile, x, 16, a.device, cache)
            # the saved documents were retrieved the same way; check top-1 on a few windows
            check = in_context_lp(model, x[:4], left_pack(windows_fn(ids[:4, 0], 256)), PREFIX, bs=4, device=a.device)
            saved = z[key + "__docs"][0, :4]
            err = float(np.nanmean(np.abs(check - saved)))
            print(f"align {key} mae {err:.6f}", flush=True)
            if err > 0.02:
                raise SystemExit(f"retrieval misaligned for {key} (mae {err})")
            docs = z[key + "__docs"][:16].astype(np.float64)
            base = z[key + "__base"]
            # tune tau on the store's own domain
            if is_target:
                best, best_nll = None, np.inf
                for tau in TAUS:
                    nll = wnll(replug_lp(docs, scores, tau), tune).mean()
                    if nll < best_nll:
                        best, best_nll = tau, nll
                tau_of[store] = best
                print(f"tau[{store}] = {best}", flush=True)
            tau = tau_of[store]
            lp = replug_lp(docs, scores, tau)
            res["slices"][key]["replug"] = paired_ci(wnll(lp, test), wnll(base, test))
            res["slices"][key]["replug_tau"] = tau
            if ev == "news2026_val" and clean is not None:
                res["slices"][key]["replug_clean"] = paired_ci(wnll(lp, clean), wnll(base, clean))
            retrieved[key] = (x, ids, windows_fn)
            print(key, "replug", round(res["slices"][key]["replug"]["diff"], 4), flush=True)

        for npz, ev, store, sfile, _t in SLICES:
            key = f"{ev}__{store}"
            if key not in retrieved:
                continue
            x, ids, windows_fn = retrieved[key]
            z = archives[npz]
            base = z[key + "__base"]
            for k in a.concat_ks:
                pre = build_concat(windows_fn, ids, k, SP["pad"])
                lp = in_context_lp(model, x, pre, PREFIX, bs=a.bs, device=a.device)
                res["slices"][key][f"concat{k}"] = paired_ci(wnll(lp, test), wnll(base, test))
                if ev == "news2026_val" and clean is not None:
                    res["slices"][key][f"concat{k}_clean"] = paired_ci(wnll(lp, clean), wnll(base, clean))
                print(key, f"concat{k}", round(res["slices"][key][f"concat{k}"]["diff"], 4), flush=True)
            # free the closure's index corpus reference
            retrieved[key] = None

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
