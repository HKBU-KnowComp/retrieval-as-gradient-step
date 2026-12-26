"""Parameters against kNN store tokens on real text: fitted loss surface and exchange rate.

Inputs are ``rt_baselines`` result files, one per (model run, store size); every file gives the test-
half NLL of the plain GPT ("none") and of each retrieval arm on one slice. Two fits:

    L0(N)   = E + A N^-alpha                       plain GPT against non-embedding parameters
    G(N, S) = L0(N) - L(N, S) = g S^beta N^-gamma   retrieval gain against store tokens S

G is fit by least squares on log G (cells with a positive gain). The exchange rate of a cell is the
parameter count N' with L0(N') = L(N, S): the plain GPT that a model of N parameters with S store tokens
matches. Seeds of the same size are averaged before fitting; their spread is reported.

    python analysis/fit_scaling.py --cells runs/rt2B_*/baselines_s*.json --arm bma_docs+knn --out analysis/fit_scaling.json
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE = {"s20M": 2e7, "s100M": 1e8, "s400M": 4e8, "s2B": 2e9, "s4B": 4e9}


def parse_cell(path):
    """(run, store tokens) from runs/<run>/baselines_<tag>.json; None for other stores (e.g. sx2B, text
    outside the training corpus) and variants such as baselines_s400M_stream32.json."""
    run = os.path.basename(os.path.dirname(path))
    m = re.fullmatch(r"baselines_(s\w+?)\.json", os.path.basename(path))
    return (run, STORE[m.group(1)]) if m and m.group(1) in STORE else None


def best_method(res):
    """Exact search if present, else the IVF-PQ setting with the most probes (refined before unrefined)."""
    if "exact" in res:
        return "exact"
    return max(res, key=lambda k: (int(re.search(r"\d+", k).group()), "_r" in k))


def load_cells(paths, arm, slice_, method):
    rows = []
    for p in paths:
        cell = parse_cell(p)
        if cell is None:
            continue
        run, S = cell
        cfg = json.load(open(os.path.join(os.path.dirname(p), "config.json")))
        res = json.load(open(p))["methods"]
        m = method if method in res else best_method(res)
        sl = res[m]["slices"]
        # streamed stores name the slice after the store, e.g. fineweb_val__fineweb2B
        key = slice_ if slice_ in sl else next((k for k in sl if k[len(slice_):] in ("2B", "4B")
                                                and k.startswith(slice_)), None)
        if key is None:
            continue
        nll = sl[key]["nll"]
        rows.append({"run": run, "size": cfg["size"], "seed": cfg.get("seed", 0), "N": float(cfg["n_nonemb"]),
                     "S": S, "method": m, "none": nll["none"], "arm": nll[arm]})
    return rows


def power_law(N, E, A, alpha):
    return E + A * N ** -alpha


def fit_parametric(N, L):
    p0 = (max(L.min() - 0.5, 0.5), (L.max() - L.min() + 0.5) * N.min() ** 0.3, 0.3)
    (E, A, alpha), _ = curve_fit(power_law, N, L, p0=p0, maxfev=20000,
                                 bounds=([0, 0, 0], [L.min(), np.inf, 2]))
    return {"E": float(E), "A": float(A), "alpha": float(alpha)}


def fit_gain(N, S, G):
    keep = G > 0
    X = np.stack([np.ones(keep.sum()), np.log(S[keep]), -np.log(N[keep])], 1)
    coef, *_ = np.linalg.lstsq(X, np.log(G[keep]), rcond=None)
    pred = np.exp(X @ coef)
    return {"g": float(np.exp(coef[0])), "beta": float(coef[1]), "gamma": float(coef[2]),
            "n_cells": int(keep.sum()), "rmse_log": float(np.sqrt(np.mean((np.log(G[keep]) - np.log(pred)) ** 2)))}


def equivalent_params(L, par):
    """N' with E + A N'^-alpha = L (inf when L is below the fitted irreducible loss)."""
    gap = L - par["E"]
    return float((par["A"] / gap) ** (1 / par["alpha"])) if gap > 0 else float("inf")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cells", nargs="+", required=True, help="rt_baselines json files (globs allowed)")
    p.add_argument("--arm", default="bma_docs+knn")
    p.add_argument("--slice", default="fineweb_val__fineweb")
    p.add_argument("--method", default="exact", help="kNN search method; falls back to the most accurate available")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    paths = sorted({q for c in a.cells for q in glob.glob(c)})
    rows = load_cells(paths, a.arm, a.slice, a.method)
    sizes = sorted({r["size"] for r in rows}, key=lambda s: min(r["N"] for r in rows if r["size"] == s))
    base = {}
    for s in sizes:
        v = {r["seed"]: r["none"] for r in rows if r["size"] == s}
        base[s] = {"N": next(r["N"] for r in rows if r["size"] == s), "nll": float(np.mean(list(v.values()))),
                   "seed_sd": float(np.std(list(v.values()), ddof=1)) if len(v) > 1 else None, "seeds": len(v)}
    N0 = np.array([base[s]["N"] for s in sizes])
    L0 = np.array([base[s]["nll"] for s in sizes])
    par = fit_parametric(N0, L0) if len(sizes) >= 3 else None
    cells = {}
    for r in rows:
        k = (r["size"], r["S"])
        cells.setdefault(k, []).append(r["arm"])
    table = []
    for (s, S), v in sorted(cells.items(), key=lambda kv: (base[kv[0][0]]["N"], kv[0][1])):
        L = float(np.mean(v))
        row = {"size": s, "N": base[s]["N"], "S": S, "nll": L, "seeds": len(v),
               "seed_sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "gain": base[s]["nll"] - L}
        if par:
            row["equivalent_params"] = equivalent_params(L, par)
            row["param_multiplier"] = row["equivalent_params"] / base[s]["N"]
        table.append(row)
    gain = fit_gain(np.array([t["N"] for t in table]), np.array([t["S"] for t in table]),
                    np.array([t["gain"] for t in table])) if len(table) >= 3 else None
    out = {"config": vars(a), "files": paths, "parametric": par, "gain": gain, "baseline": base, "cells": table}
    json.dump(out, open(a.out, "w"), indent=1)
    for t in table:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()}))
    print("parametric", par, "\ngain", gain)


if __name__ == "__main__":
    sys.exit(main())
