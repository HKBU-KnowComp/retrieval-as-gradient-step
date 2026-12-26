"""Which strategies the averaging needs: the paper's averaging (rt_baselines bma_all) with one group of
hypotheses removed and the remaining prior renormalized, without switching (alpha = 0), and a
document-only Bayesian ensemble without the plain model (as in BERAG, with a uniform document prior).
Test-half NLL change from no retrieval, with the tuned kNN temperature, adaptive kNN-LM and its prior
weight read from each run's baselines file, so the full arm reproduces bma_all.

    python analysis/strategy_ablation.py
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npscale.clusterbma import fixed_share_logprobs, online_mixture_logprobs  # noqa: E402
from npscale.rt_baselines import all_prior, apply_adaptive, knn_hyps, window_nll  # noqa: E402

SIZES = ("r20M", "r40M", "r85M", "r150M", "r300M")
# (store tag, kNN search method, sweep slice, lps slice, column label)
SLICES = (("s20M", "exact", "fineweb_val__fineweb", "fineweb_val__fineweb", "FW/FW"),
          ("s20M", "exact", "wikipedia_val__wikipedia", "wikipedia_val__wikipedia", "Wiki/Wiki"),
          ("s20M", "exact", "wikipedia_val__fineweb", "wikipedia_val__fineweb", "Wiki/FW"),
          ("s2B", "ivfpq256", "fineweb_val__fineweb2B", "fineweb_val__fineweb", "FW/FW 2B"))
ARMS = (("all", "\\method{} (full)"),
        ("no_docs", "without documents"),
        ("no_knn", "without kNN-LM strategies"),
        ("no_plain", "without the plain model"),
        ("no_switch", "without switching ($\\alpha=0$)"),
        ("docs_bayes", "documents only, no plain model, $\\alpha=0$"))
BMA_LAMS, BMA_TEMP, K = [0.1, 0.25, 0.5, 0.9], 0.3, 16


def arms_for(lm, docs, kh, adaptive, w_ad):
    hyps = [lm] + docs + kh + [adaptive]
    prior = np.exp(all_prior(len(docs), len(kh), w_ad))
    group = np.array([0] + [1] * len(docs) + [2] * len(kh) + [2])

    def drop(g):
        keep = group != g
        p = prior[keep] / prior[keep].sum()
        return fixed_share_logprobs([h for h, k in zip(hyps, keep) if k], 0.01, np.log(p))

    return {"all": fixed_share_logprobs(hyps, 0.01, np.log(prior)),
            "no_docs": drop(1), "no_knn": drop(2), "no_plain": drop(0),
            "no_switch": fixed_share_logprobs(hyps, 0.0, np.log(prior)),
            "docs_bayes": online_mixture_logprobs(docs)}


def slice_result(run, tag, method, sl, zsl, n_boot, rng):
    d = os.path.join(ROOT, "runs", run)
    paths = [os.path.join(d, f) for f in (f"sweep_{tag}.npz", "knn_bma_dense_lps.npz", f"baselines_{tag}.json")]
    if not all(os.path.exists(p) for p in paths):
        return None
    sw, z, bl = np.load(paths[0]), np.load(paths[1]), json.load(open(paths[2]))
    if method not in bl["methods"] or f"{sl}__{method}__pk" not in sw.files:
        return None
    tuned, temps = bl["methods"][method]["tuned"], bl["config"]["temps"]
    lm, pk, feat = sw[sl + "__lm"], sw[f"{sl}__{method}__pk"], sw[f"{sl}__{method}__feat"]
    docs = list(z[zsl + "__docs"][:K])
    kh = knn_hyps(lm, pk, BMA_LAMS, [temps.index(BMA_TEMP)])
    ti = temps.index(tuned["knn_fixed"]["temp"])
    ad = (np.array(tuned["knn_adaptive_weights"]), np.array(tuned["knn_adaptive_mu"]),
          np.array(tuned["knn_adaptive_sd"]))
    adaptive = apply_adaptive(lm, pk[ti], feat, ad)
    n = lm.shape[0]
    test = np.sort(np.random.default_rng(bl["config"]["seed"]).permutation(n)[n // 2:])
    none = window_nll(lm, test)
    out = {}
    for name, lp in arms_for(lm, docs, kh, adaptive, tuned["bma_all_w_adaptive"]).items():
        diff = window_nll(lp, test) - none
        boot = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(1)
        out[name] = {"mean": float(diff.mean()), "lo": float(np.quantile(boot, 0.025)),
                     "hi": float(np.quantile(boot, 0.975))}
    ref = bl["methods"][method]["slices"][sl]["minus_none"]["bma_all"]
    out["check_vs_baselines"] = float(out["all"]["mean"] - ref["diff"])
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "strategy_ablation.json"))
    p.add_argument("--tex", default=os.path.join(ROOT, "paper", "strategy_tables.tex"))
    a = p.parse_args(argv)
    rng = np.random.default_rng(0)
    res = {}
    for size in SIZES:
        run = f"rt2B_{size}_s0"
        for tag, method, sl, zsl, label in SLICES:
            r = slice_result(run, tag, method, sl, zsl, a.n_boot, rng)
            if r is not None:
                res.setdefault(size, {})[label] = r
                print(size, label, {k: round(v["mean"], 4) for k, v in r.items() if isinstance(v, dict)},
                      "check", round(r["check_vs_baselines"], 5), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    labels = [s[4] for s in SLICES]
    lines = ["\\newcommand{\\TabStrategyBody}{%"]
    for arm, title in ARMS:
        cells = []
        for label in labels:
            v = [res[s][label][arm]["mean"] for s in SIZES if label in res.get(s, {})]
            if len(v) < len(SIZES):
                cells.append("--")
                continue
            ref = [res[s][label]["all"]["mean"] for s in SIZES]
            worse = arm != "all" and all(x > r for x, r in zip(v, ref))
            cells.append(f"${np.mean(v):+.3f}$" + ("$^{\\dagger}$" if worse else ""))
        lines.append(f"{title} & " + " & ".join(cells) + " \\\\" + ("\\midrule" if arm == "all" else ""))
    lines.append("}")
    open(a.tex, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
