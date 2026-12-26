"""Retrieval skipping: search the store only at tokens where a gate computed before the search expects
retrieval to help, and fall back to the plain model elsewhere. Search latency then scales with the
fraction of tokens searched.

The gate may only use features known before searching, i.e. the model's entropy and maximum
log-probability (the adaptive kNN-LM's neighbour-distance features come from the search). Two gates:
    entropy   search the most uncertain tokens
    gain      least-squares prediction of the adaptive kNN-LM's per-token log-prob gain over the plain
              model from a quadratic in the two LM features, fit on the tuning half
Each gate's thresholds are the quantiles of its score on the tuning half of the tuning slice (so the
skipped fraction is set on FineWeb and frozen), and every number is on the test half. At a skipped
token the adaptive kNN-LM and every kNN hypothesis of ``bma_all`` equal the plain model; document
hypotheses are unaffected. All other settings are read from the ``rt_baselines`` result of the same
sweep, so the no-skip rows reproduce it.

    python -m npscale.rt_skip --sweep runs/rt2B_r40M_s0/sweep_s2B.npz --lps runs/rt2B_r40M_s0/knn_bma_dense_lps.npz \
        --baselines runs/rt2B_r40M_s0/baselines_s2B.json --out runs/rt2B_r40M_s0/skip_s2B.json
"""
import argparse
import json

import numpy as np

from .clusterbma import fixed_share_logprobs
from .rt_baselines import all_prior, apply_adaptive, knn_hyps, slices_of, window_nll
from .rt_evidence import paired_ci

SKIP = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LM_FEATURES = 2


def _design(feat, mu, sd):
    e, m = np.moveaxis((feat[..., :LM_FEATURES] - mu) / sd, -1, 0)
    return np.stack([np.ones_like(e), e, m, e * e, m * m, e * m], -1)


def fit_gain(feat, gain, rows):
    keep = ~np.isnan(gain[rows])
    f, g = feat[rows][keep][:, :LM_FEATURES].astype(np.float64), gain[rows][keep].astype(np.float64)
    mu, sd = f.mean(0), f.std(0) + 1e-6
    w = np.linalg.lstsq(_design(f, mu, sd), g, rcond=None)[0]
    return w, mu, sd


def gate_scores(feat, gate, params=None):
    """Higher = more worth searching."""
    if gate == "entropy":
        return feat[..., 0]
    w, mu, sd = params
    return _design(feat, mu, sd) @ w


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", required=True)
    p.add_argument("--lps", required=True)
    p.add_argument("--baselines", required=True, help="rt_baselines result of the same sweep")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    sw, z, bl = np.load(a.sweep), np.load(a.lps), json.load(open(a.baselines))
    cfg = bl["config"]
    zs = (lambda sl: sl.rsplit("__", 1)[0] + "__" + cfg["lps_store"]) if cfg["lps_store"] else (lambda sl: sl)
    temps, lams, K, ts = cfg["temps"], cfg["bma_lams"], cfg["K"], cfg["tune_slice"]
    t_bma = temps.index(cfg["bma_temp"])
    slices = slices_of(sw)
    n = sw[slices[0] + "__lm"].shape[0]
    perm = np.random.default_rng(cfg["seed"]).permutation(n)
    tune, test = np.sort(perm[:n // 2]), np.sort(perm[n // 2:])
    res = {"config": vars(a), "skip": SKIP, "methods": {}}
    for m, mb in bl["methods"].items():
        tuned = mb["tuned"]
        ti = temps.index(tuned["knn_fixed"]["temp"])
        ad = (np.array(tuned["knn_adaptive_weights"]), np.array(tuned["knn_adaptive_mu"]),
              np.array(tuned["knn_adaptive_sd"]))
        w_ad = tuned["bma_all_w_adaptive"]
        lm_t, pk_t, f_t = sw[ts + "__lm"], sw[f"{ts}__{m}__pk"], sw[f"{ts}__{m}__feat"]
        gain_t = apply_adaptive(lm_t, pk_t[ti], f_t, ad) - lm_t
        learned = fit_gain(f_t, gain_t, tune)
        gates = {"entropy": None, "gain": learned}
        scored_t = ~np.isnan(lm_t[tune])
        thr = {g: np.quantile(gate_scores(f_t[tune], g, gp)[scored_t], SKIP) for g, gp in gates.items()}
        out = {"gain_gate": {"weights": learned[0].tolist(), "mu": learned[1].tolist(), "sd": learned[2].tolist()},
               "thresholds": {g: t.tolist() for g, t in thr.items()}, "slices": {}}
        for sl in slices:
            if f"{sl}__{m}__pk" not in sw.files or sl not in mb["slices"]:
                continue
            lm, pk, feat = sw[sl + "__lm"], sw[f"{sl}__{m}__pk"], sw[f"{sl}__{m}__feat"]
            docs = list(z[zs(sl) + "__docs"][:K])
            adaptive = apply_adaptive(lm, pk[ti], feat, ad)
            kh = knn_hyps(lm, pk, lams, [t_bma])
            prior = all_prior(len(docs), len(kh), w_ad)
            scored = ~np.isnan(lm[test])
            full = {"knn_adaptive": window_nll(adaptive, test),
                    "bma_all": window_nll(fixed_share_logprobs([lm] + docs + kh + [adaptive], 0.01, prior), test)}
            rows = {"none": float(window_nll(lm, test).mean()),
                    "reference": {k: float(v.mean()) for k, v in full.items()},
                    "baselines_nll": {k: mb["slices"][sl]["nll"][k] for k in ("none", "knn_adaptive", "bma_all")}}
            for g, gp in gates.items():
                s = gate_scores(feat, g, gp)
                curve = []
                for q, t in zip(SKIP, thr[g]):
                    search = s >= t if q > 0 else np.ones_like(lm, dtype=bool)
                    ad_s = np.where(search, adaptive, lm)
                    kh_s = [np.where(search, h, lm) for h in kh]
                    bma_s = fixed_share_logprobs([lm] + docs + kh_s + [ad_s], 0.01, prior)
                    v = {"knn_adaptive": window_nll(ad_s, test), "bma_all": window_nll(bma_s, test)}
                    curve.append({
                        "target_skip": q,
                        "skipped": float(1 - search[test][scored].mean()),
                        "nll": {k: float(x.mean()) for k, x in v.items()},
                        "minus_full": {k: paired_ci(x, full[k], a.n_boot) for k, x in v.items()},
                    })
                rows[g] = curve
                print(m, sl, g, " ".join(f"{c['skipped']:.2f}:{c['nll']['knn_adaptive']:.4f}/{c['nll']['bma_all']:.4f}"
                                         for c in curve), flush=True)
            out["slices"][sl] = rows
        res["methods"][m] = out
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
