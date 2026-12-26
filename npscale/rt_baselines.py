"""Tuned retrieval-LM baselines against Bayesian averaging, on held-out test windows.

The 512 evaluation windows of every slice are split once into a tuning half and a test half (the
same window indices for every slice). Baselines are tuned on the FineWeb slice with the FineWeb
store (``--tune_slice``) and frozen; every number is reported on the test half. Arms, per kNN search
method of an ``rt_sweep`` file:

    none                  the plain GPT
    knn_fixed             kNN-LM, (1 - lambda) p_LM + lambda p_kNN, lambda and temperature tuned
    knn_fixed_in_domain   the same, re-tuned on each slice's own tuning half (an upper reference)
    knn_adaptive          lambda = sigmoid(w . target-free features), fit on the tuning slice
    ralm_top1             the top-1 dense-retrieved document in context (In-Context RALM)
    ralm_top1+knn_fixed   RALM top-1 interpolated with kNN, lambda and temperature tuned
    bma_knn               online averaging over {GPT, kNN-LM at fixed lambdas}, no tuning
    bma_docs+knn          grouped prior, fixed share 0.01 over {GPT, documents, kNN} (headline)
    bma_docs+knn_wide     the same with kNN hypotheses at every saved temperature
    bma_docs+knn+adaptive the headline with the adaptive kNN-LM as one more kNN-group hypothesis
    bma_docs+adaptive     fixed share 0.01 over {adaptive kNN-LM, documents}, half the prior on each group
    bma_all               fixed share 0.01 over every hypothesis above; the adaptive kNN-LM's prior weight
                          (1/3, 0.4 or 0.5) is chosen on the tuning half of the tuning slice

Document hypotheses come from the ``knn_bma --save_lps`` file of the same run and windows.

    python -m npscale.rt_baselines --sweep runs/rt_param_r20M/sweep_s20M.npz \
        --lps runs/rt_param_r20M/knn_bma_dense_lps.npz --out runs/rt_param_r20M/baselines_s20M.json
"""
import argparse
import json
import os

import numpy as np
import torch

from .clusterbma import fixed_share_logprobs, online_mixture_logprobs
from .mixvariants import group_prior
from .realtext import RT, load_corpus
from .rt_evidence import eval_windows_q, paired_ci

LAMS = np.round(np.arange(0.05, 0.96, 0.05), 2)
TUNED = ("knn_fixed_in_domain", "knn_adaptive", "ralm_top1+knn_fixed")


W_ADAPTIVE = (1 / 3, 0.4, 0.5)


def all_prior(n_docs, n_knn, w_adaptive):
    """Log prior over [GPT] + docs + fixed-lambda kNN + [adaptive kNN-LM]: w_adaptive on the adaptive
    kNN-LM, the rest split 1 : 2 : 1 between GPT, the document group and the fixed-lambda group."""
    r = 1 - w_adaptive
    return np.log(np.concatenate([[r / 4], np.full(n_docs, r / 2 / n_docs), np.full(n_knn, r / 4 / n_knn),
                                  [w_adaptive]]))


def bma_minus_tuned(nll, n_boot):
    """Paired difference of every averaging arm against every tuned baseline (negative = averaging wins)."""
    return {b: {t: paired_ci(nll[b], nll[t], n_boot) for t in TUNED if t in nll}
            for b in nll if b.startswith("bma_")}


def interp(lm, pk, lam):
    return np.log((1 - lam) * np.exp(lm) + lam * pk + 1e-30)


def window_nll(lp, rows):
    return -np.nanmean(lp[rows], 1)


def tune_fixed(lm, pk, rows, lams=LAMS):
    """(lambda, temperature index) with the lowest mean window NLL on ``rows``."""
    best = None
    for ti in range(len(pk)):
        for lam in lams:
            v = window_nll(interp(lm, pk[ti], lam), rows).mean()
            if best is None or v < best[0]:
                best = (v, float(lam), ti)
    return best[1], best[2]


def fit_adaptive(lm, pk, feat, rows, steps=200, seed=0):
    """Logistic lambda over standardized target-free features, maximizing the tuning likelihood."""
    keep = ~np.isnan(lm[rows])
    f = feat[rows][keep].astype(np.float64)
    mu, sd = f.mean(0), f.std(0) + 1e-6
    x = torch.as_tensor((f - mu) / sd)
    p_lm = torch.as_tensor(np.exp(lm[rows][keep]), dtype=torch.float64)
    p_k = torch.as_tensor(pk[rows][keep], dtype=torch.float64)
    torch.manual_seed(seed)
    w = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lam = torch.sigmoid(x @ w[1:] + w[0])
        loss = -torch.log((1 - lam) * p_lm + lam * p_k + 1e-30).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), mu, sd


def apply_adaptive(lm, pk, feat, params):
    w, mu, sd = params
    lam = 1 / (1 + np.exp(-(((feat - mu) / sd) @ w[1:] + w[0])))
    return np.log((1 - lam) * np.exp(lm) + lam * pk + 1e-30)


FREQ_EDGES = (0, 1e2, 1e3, 1e4, 1e5, 1e6, np.inf)


def slices_of(sw):
    return sorted({k.rsplit("__", 1)[0] for k in sw.files if k.endswith("__lm")})


def frequency_buckets(arms_by_slice, targets, freq, rows):
    """Mean NLL of every arm on test-window targets, bucketed by the target's training-corpus count."""
    cnt = freq[targets[rows]]
    out = {}
    for sl, arms in arms_by_slice.items():
        res = {}
        for lo, hi in zip(FREQ_EDGES[:-1], FREQ_EDGES[1:]):
            m = (cnt >= lo) & (cnt < hi) & ~np.isnan(arms["none"][rows])
            if m.any():
                res[f"[{lo:g},{hi:g})"] = {"n_tokens": int(m.sum()),
                                          **{k: float(-v[rows][m].mean()) for k, v in arms.items()}}
        out[sl] = res
    return out


def knn_hyps(lm, pk, lams, tis):
    return [interp(lm, pk[ti], lam) for ti in tis for lam in lams]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", required=True, help="rt_sweep --save file")
    p.add_argument("--lps", required=True, help="knn_bma --save_lps file (document hypotheses)")
    p.add_argument("--methods", nargs="+", default=None, help="search methods of the sweep (default: all)")
    p.add_argument("--tune_slice", default="fineweb_val__fineweb")
    p.add_argument("--lps_store", default="", help="store name of the --lps slices when the sweep's store is "
                                                   "named differently (e.g. fineweb for a fineweb2B sweep)")
    p.add_argument("--bma_lams", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.9])
    p.add_argument("--bma_temp", type=float, default=0.3)
    p.add_argument("--temps", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0],
                   help="the sweep's --temps, in order")
    p.add_argument("--K", type=int, default=16, help="documents in the averaging")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--dedup", default="", help="dedup --save file: also report near-duplicate-free test windows")
    p.add_argument("--dedup_threshold", type=float, default=0.5)
    p.add_argument("--freq", default="", help="corpus under data/rt whose unigram counts define frequency "
                                                "buckets of FineWeb validation targets (e.g. fineweb_train.npz)")
    p.add_argument("--check_knn", action="store_true",
                   help="compare exact-search kNN hypotheses with the --lps file's (same store only)")
    p.add_argument("--nsr", default="", help="rt_nsr eval file: add the neighbor-set reader as an arm and a hypothesis")
    p.add_argument("--nsr_extra", nargs="*", default=[], metavar="NAME=FILE",
                   help="more rt_nsr eval files (readers trained under other store priors): each an arm nsr_NAME, "
                        "and bma_all+nsrs averages over every reader, which share the readers' half of the prior")
    p.add_argument("--save_windows", default="", help="npz of every arm's per-window test-half NLL")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    windows = {}
    sw, z = np.load(a.sweep), np.load(a.lps)
    nz = np.load(a.nsr) if a.nsr else None
    extra = {kv.split("=", 1)[0]: np.load(kv.split("=", 1)[1]) for kv in a.nsr_extra}
    zs = (lambda sl: sl.rsplit("__", 1)[0] + "__" + a.lps_store) if a.lps_store else (lambda sl: sl)
    dd = np.load(a.dedup) if a.dedup else None
    slices = slices_of(sw)
    methods = a.methods or sorted({k.split("__")[2] for k in sw.files if k.endswith("__pk")})
    n, width = sw[slices[0] + "__lm"].shape
    freq = targets = None
    if a.freq:
        freq = np.bincount(load_corpus(os.path.join(RT, a.freq)).tokens, minlength=1 << 16)
        targets = eval_windows_q(load_corpus(os.path.join(RT, "fineweb_val.npz")), n, width + 1)[0][:, 1:]
    perm = np.random.default_rng(a.seed).permutation(n)
    tune, test = np.sort(perm[:n // 2]), np.sort(perm[n // 2:])
    t_bma = a.temps.index(a.bma_temp)
    res = {"config": vars(a), "n_tune": len(tune), "n_test": len(test), "methods": {}}
    for m in methods:
        lm_t, pk_t = sw[a.tune_slice + "__lm"], sw[f"{a.tune_slice}__{m}__pk"]
        lam, ti = tune_fixed(lm_t, pk_t, tune)
        ralm_t = z[zs(a.tune_slice) + "__docs"][0]
        lam_r, ti_r = tune_fixed(ralm_t, pk_t, tune)
        ad = fit_adaptive(lm_t, pk_t[ti], sw[f"{a.tune_slice}__{m}__feat"], tune)
        hyps_t = ([lm_t] + list(z[zs(a.tune_slice) + "__docs"][:a.K]) + knn_hyps(lm_t, pk_t, a.bma_lams, [t_bma])
                  + [apply_adaptive(lm_t, pk_t[ti], sw[f"{a.tune_slice}__{m}__feat"], ad)])
        w_ad = min(W_ADAPTIVE, key=lambda w: window_nll(fixed_share_logprobs(
            [h[tune] for h in hyps_t], 0.01, all_prior(a.K, len(a.bma_lams), w)), np.arange(len(tune))).mean())
        out = {"tuned": {"knn_fixed": {"lambda": lam, "temp": a.temps[ti]},
                         "ralm_top1+knn_fixed": {"lambda": lam_r, "temp": a.temps[ti_r]},
                         "knn_adaptive_weights": ad[0].tolist(), "knn_adaptive_mu": ad[1].tolist(),
                         "knn_adaptive_sd": ad[2].tolist(), "bma_all_w_adaptive": w_ad},
               "slices": {}}
        per, arms_by_slice = {}, {}
        for sl in slices:
            if f"{sl}__{m}__pk" not in sw.files or zs(sl) + "__base" not in z.files:
                continue
            lm, pk, feat = sw[sl + "__lm"], sw[f"{sl}__{m}__pk"], sw[f"{sl}__{m}__feat"]
            base, docs = z[zs(sl) + "__base"], list(z[zs(sl) + "__docs"][:a.K])
            gap = float(np.nanmean(np.abs(lm - base)))
            if gap > 0.01:
                # different windows (e.g. another --knn_store_tokens moved the in-store sample); the
                # same windows differ by fp16 noise only (mean ~1e-3, single tokens up to ~0.05)
                out.setdefault("skipped_mismatched_windows", {})[sl] = gap
                continue
            lam_i, ti_i = tune_fixed(lm, pk, tune)
            kh = knn_hyps(lm, pk, a.bma_lams, [t_bma])
            kw = knn_hyps(lm, pk, a.bma_lams, range(len(a.temps)))
            adaptive = apply_adaptive(lm, pk[ti], feat, ad)
            arms = {
                "none": lm,
                "knn_fixed": interp(lm, pk[ti], lam),
                "knn_fixed_in_domain": interp(lm, pk[ti_i], lam_i),
                "knn_adaptive": adaptive,
                "ralm_top1": docs[0],
                "ralm_top1+knn_fixed": interp(docs[0], pk[ti_r], lam_r),
                "bma_knn": online_mixture_logprobs([lm] + kh),
                "bma_docs+knn": fixed_share_logprobs([lm] + docs + kh, 0.01, group_prior(len(docs), len(kh))),
                "bma_docs+knn_wide": fixed_share_logprobs([lm] + docs + kw, 0.01, group_prior(len(docs), len(kw))),
                "bma_docs+knn+adaptive": fixed_share_logprobs([lm] + docs + kh + [adaptive], 0.01,
                                                              group_prior(len(docs), len(kh) + 1)),
                "bma_docs+adaptive": fixed_share_logprobs([adaptive] + docs, 0.01,
                                                          group_prior(len(docs), 0, w_none=0.5, w_docs=0.5)),
                "bma_all": fixed_share_logprobs([lm] + docs + kh + [adaptive], 0.01,
                                                all_prior(len(docs), len(kh), w_ad)),
            }
            if nz is not None and zs(sl) + "__nsr" in nz.files:
                nsr = nz[zs(sl) + "__nsr"]
                arms["nsr"] = nsr
                arms["bma_docs+nsr"] = fixed_share_logprobs([lm] + docs + [nsr], 0.01, group_prior(len(docs), 1))
                arms["bma_all+nsr"] = fixed_share_logprobs(
                    [lm] + docs + kh + [adaptive, nsr], 0.01,
                    np.concatenate([all_prior(len(docs), len(kh), w_ad) + np.log(0.5), [np.log(0.5)]]))
                readers = [nsr]
                for name, ez in extra.items():
                    if zs(sl) + "__nsr" in ez.files:
                        arms[f"nsr_{name}"] = ez[zs(sl) + "__nsr"]
                        readers.append(arms[f"nsr_{name}"])
                if len(readers) > 1:
                    arms["bma_all+nsrs"] = fixed_share_logprobs(
                        [lm] + docs + kh + [adaptive] + readers, 0.01,
                        np.concatenate([all_prior(len(docs), len(kh), w_ad) + np.log(0.5),
                                        np.full(len(readers), np.log(0.5 / len(readers)))]))
            if freq is not None and sl.startswith("fineweb_val__"):
                arms_by_slice[sl] = arms
            every = {k: window_nll(v, np.arange(n)) for k, v in arms.items()}
            nll = {k: v[test] for k, v in every.items()}
            per[sl] = nll
            windows.update({f"{m}__{sl}__{k}": v.astype(np.float32) for k, v in nll.items()})
            jac = f"{sl}__jaccard"
            if dd is not None and jac in dd.files:
                keep = test[dd[jac][test] < a.dedup_threshold]
                out.setdefault("dedup", {})[sl] = {
                    "n_test_windows": int(len(keep)),
                    "nll": {k: float(v[keep].mean()) for k, v in every.items()},
                    "minus_none": {k: paired_ci(v[keep], every["none"][keep], a.n_boot)
                                   for k, v in every.items() if k != "none"},
                    "minus_knn_fixed": {k: paired_ci(v[keep], every["knn_fixed"][keep], a.n_boot)
                                        for k, v in every.items() if k != "knn_fixed"},
                    "bma_minus_tuned": bma_minus_tuned({k: v[keep] for k, v in every.items()}, a.n_boot)}
            ref = z[sl + "__knn"] if a.check_knn and m == "exact" and sl + "__knn" in z.files else None
            out["slices"][sl] = {
                "lm_vs_saved_base_max_abs": gap,
                "knn_vs_saved_max_abs": None if ref is None else float(np.nanmax(np.abs(np.stack(kh) - ref))),
                "in_domain_tuned": {"lambda": lam_i, "temp": a.temps[ti_i]},
                "nll": {k: float(v.mean()) for k, v in nll.items()},
                "minus_none": {k: paired_ci(v, nll["none"], a.n_boot) for k, v in nll.items() if k != "none"},
                "minus_knn_fixed": {k: paired_ci(v, nll["knn_fixed"], a.n_boot)
                                    for k, v in nll.items() if k != "knn_fixed"},
                "bma_minus_tuned": bma_minus_tuned(nll, a.n_boot),
            }
            print(m, sl, json.dumps({k: round(float(v.mean()), 4) for k, v in nll.items()}), flush=True)
        for dom, key in (("wikipedia", "store_swap"), ("code", "code_store_swap")):
            own, fw = f"{dom}_val__{dom}", f"{dom}_val__fineweb"
            if own in per and fw in per:
                out[key] = {k: paired_ci(per[own][k], per[fw][k], a.n_boot) for k in per[own]}
        if freq is not None:
            out["frequency_buckets"] = frequency_buckets(arms_by_slice, targets, freq, test)
        res["methods"][m] = out
    if a.save_windows:
        np.savez(a.save_windows, **windows)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
