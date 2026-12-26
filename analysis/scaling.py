"""Scaling analysis on the CFG runs: ladder / capacity wall, iso-quality curve (PFN-LM vs GPT2-rope at equal
params and FLOPs), L(N, D_store) fit + exchange rate, unseen-grammar generalization vs K, cost frontier.

    python analysis/scaling.py           -> analysis/figs/*.png, analysis/scaling.json, printed tables
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from collect import collect, ROOT

FIG = os.path.join(ROOT, "analysis", "figs")
os.makedirs(FIG, exist_ok=True)
SIZE_ORDER = ["0.1M", "0.4M", "1.3M", "6M", "18M", "86M"]


def fam(name):
    """Family = name with the trailing size removed."""
    return re.sub(r"_[0-9.]+M$", "", name)


def ladder_plot(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for metric, ax in zip(["gen_kl", "gen_acc", "mem_kl_L0"], axes):
        for f, g in df[df.family.str.match(r"^(ladder|pfn_cfg3f$|retro_cfg3f$|pfn_cfg3b$)")].groupby("family"):
            if metric not in g or g[metric].isna().all():
                continue
            g = g.sort_values("n_params")
            ax.plot(g.n_params, g[metric], "o-", label=f)
        ax.set_xscale("log")
        if metric != "gen_acc":
            ax.set_yscale("log")
        ax.set_xlabel("params")
        ax.set_title(metric)
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "ladder.png"), dpi=120)
    plt.close()
    for f, g in df[df.family.str.startswith("ladder")].groupby("family"):
        out.setdefault("ladder", {})[f] = g.sort_values("n_params")[["size", "n_params", "gen_kl", "gen_acc"]].to_dict("records")


def iso_quality(df, base_fam, ret_fam, metric="gen_kl"):
    """For every baseline size: smallest retrieval-model size (log-log interpolation) reaching the same metric."""
    b = df[df.family == base_fam].sort_values("n_params")
    r = df[df.family == ret_fam].sort_values("n_params")
    if len(b) == 0 or len(r) < 2:
        return []
    rows = []
    lr_n, lr_m = np.log(r.n_params.values), np.log(r[metric].values)
    lr_f = np.log(r.flops_per_token.values)
    for _, row in b.iterrows():
        target = np.log(row[metric])
        ok = None
        for i in range(len(r) - 1):
            lo, hi = lr_m[i], lr_m[i + 1]
            if (lo - target) * (hi - target) <= 0 and lo != hi:
                t = (target - lo) / (hi - lo)
                ok = (np.exp(lr_n[i] + t * (lr_n[i + 1] - lr_n[i])), np.exp(lr_f[i] + t * (lr_f[i + 1] - lr_f[i])))
                break
        if ok is None and lr_m[0] <= target:
            ok = (r.n_params.values[0], r.flops_per_token.values[0])     # already better at the smallest size
            bound = "<="
        else:
            bound = "="
        rows.append({"base": row["name"], "base_params": int(row.n_params), "base_flops_tok": float(row.flops_per_token),
                     metric: float(row[metric]),
                     "ret_params": None if ok is None else float(ok[0]), "ret_flops_tok": None if ok is None else float(ok[1]),
                     "param_ratio": None if ok is None else float(row.n_params / ok[0]),
                     "flop_ratio": None if ok is None else float(row.flops_per_token / ok[1]), "bound": bound if ok else "not reached"})
    return rows


def iso_plot(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fams = ["ladder_cfg3f_rope", "ladder_cfg3f_abs", "pfn_cfg3f", "retro_cfg3f"]
    for f in fams:
        g = df[df.family == f].sort_values("n_params")
        if len(g):
            axes[0].plot(g.n_params, g.gen_kl, "o-", label=f)
            axes[1].plot(g.flops_per_token, g.gen_kl, "o-", label=f)
    knn = df[df.family == "ladder_cfg3f_rope"]
    if "diag.knn.gen_kl_best" in df:
        k = knn.dropna(subset=["diag.knn.gen_kl_best"]).sort_values("n_params")
        if len(k):
            axes[0].plot(k.n_params, k["diag.knn.gen_kl_best"], "s--", label="kNN-LM (rope ladder)")
    for ax, xl in zip(axes, ["params", "inference FLOPs/token"]):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel("held-out KL (nats/token)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "iso_quality.png"), dpi=120)
    plt.close()
    out["iso_quality_params_rope"] = iso_quality(df, "ladder_cfg3f_rope", "pfn_cfg3f")
    out["iso_quality_retro"] = iso_quality(df, "ladder_cfg3f_rope", "retro_cfg3f")


def store_fit(df, out):
    """L(N, D) = E + A N^-a + B D^-b on the mix256 PFN runs (sizes x store sizes); exchange rate = how much
    parameter growth one doubling of the store is worth at the fitted point."""
    g = df[df.name.str.match(r"^(mix256_pfn|dstore_mix256_pfn)")].dropna(subset=["unseen_kl", "gen_kl"])
    res = {"points": g[["name", "n_params", "n_docs", "gen_kl", "unseen_kl"]].to_dict("records")}
    if len(g) >= 5:
        N, D, L = g.n_params.values.astype(float), g.n_docs.values.astype(float), g.gen_kl.values
        f = lambda X, E, A, a, B, b: E + A * X[0] ** -a + B * X[1] ** -b
        try:
            p, _ = curve_fit(f, (N, D), L, p0=[L.min() / 2, 1.0, 0.3, 1.0, 0.3], bounds=(0, [1, 1e6, 2, 1e6, 2]), maxfev=20000)
            E, A, a, B, b = p
            res["fit"] = dict(E=E, A=A, alpha=a, B=B, beta=b)
            N0, D0 = np.median(N), np.median(D)
            dL_dlogN = a * A * N0 ** -a
            dL_dlogD = b * B * D0 ** -b
            res["exchange_rate_logN_per_logD"] = float(dL_dlogD / dL_dlogN)
        except Exception as e:  # too few / degenerate points
            res["fit_error"] = repr(e)
    pa = df[df.name.str.match(r"^(mix256_param|dstore_mix256_param)")]
    res["param_points"] = pa[["name", "n_params", "n_docs", "gen_kl", "unseen_kl"]].to_dict("records")
    fig, ax = plt.subplots(figsize=(5, 4))
    for arm, gg in [("pfn", g), ("param", pa)]:
        for n, h in gg.groupby("n_params"):
            h = h.sort_values("n_docs")
            ax.plot(h.n_docs, h.gen_kl, "o-" if arm == "pfn" else "x--", label=f"{arm} {n / 1e6:.1f}M")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("corpus = datastore docs"); ax.set_ylabel("held-out KL")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "store_scaling.png"), dpi=120)
    plt.close()
    out["store_scaling"] = res


def meta_plot(df, out):
    rows = []
    for arm in ["param", "pfn", "pfnoracle", "retro"]:
        g = df[df.name.str.match(rf"^meta\d+_{arm}_")]
        for _, r in g.iterrows():
            rows.append({"arm": arm, "K": int(re.match(r"meta(\d+)", r["name"]).group(1)),
                         **{m: r.get(m) for m in ["gen_kl", "unseen_kl", "unseen_acc", "gen_acc", "unseen_nll", "unseen_nll_noretr"]}})
    t = pd.DataFrame(rows)
    out["meta"] = t.sort_values(["arm", "K"]).to_dict("records") if len(t) else []
    if len(t):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for arm, g in t.groupby("arm"):
            g = g.sort_values("K")
            axes[0].plot(g.K, g.unseen_kl, "o-", label=arm)
            axes[1].plot(g.K, g.unseen_acc, "o-", label=arm)
        for ax, y in zip(axes, ["unseen-grammar KL", "unseen-grammar completion acc"]):
            ax.set_xscale("log"); ax.set_xlabel("# pretraining grammars K"); ax.set_ylabel(y)
        axes[0].set_yscale("log")
        axes[0].legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "task_diversity.png"), dpi=120)
        plt.close()


def frontier(df, out):
    """Memory cost (fp16 weights + index bytes) vs held-out KL, Pareto front per arm."""
    d = df[df.spec.str.startswith("single:cfg3f") | df.spec.str.startswith("mix:")].copy()
    d["bytes"] = 2 * d.n_params + d.index_bytes
    fig, ax = plt.subplots(figsize=(5, 4))
    for arm, g in d.groupby("arm"):
        g = g.sort_values("bytes")
        ax.scatter(g.bytes, g.gen_kl, label=arm, s=12)
        best, front = np.inf, []
        for _, r in g.iterrows():
            if r.gen_kl < best:
                best = r.gen_kl
                front.append({"name": r["name"], "bytes": int(r.bytes), "weight_bytes": int(2 * r.n_params), "gen_kl": float(r.gen_kl)})
        out.setdefault("frontier", {})[arm] = front
        ax.plot([f["bytes"] for f in front], [f["gen_kl"] for f in front], "-")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("bytes (weights fp16 + index)"); ax.set_ylabel("held-out KL")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "frontier.png"), dpi=120)
    plt.close()


def main():
    df = collect()
    df = df[df.spec != "realtext"].copy()
    df["family"] = df.name.map(fam)
    out = {}
    ladder_plot(df, out)
    iso_plot(df, out)
    store_fit(df, out)
    meta_plot(df, out)
    frontier(df, out)
    json.dump(out, open(os.path.join(ROOT, "analysis", "scaling.json"), "w"), indent=1, default=float)
    for k in ["iso_quality_params_rope", "iso_quality_retro"]:
        if out.get(k):
            print(k); print(pd.DataFrame(out[k]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    if out.get("meta"):
        print(pd.DataFrame(out["meta"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(json.dumps(out.get("store_scaling", {}).get("fit", {}), default=float))


if __name__ == "__main__":
    main()
