"""Core real-text figures of the paper, from whichever result files exist (missing ones are skipped).

    baselines   test-half NLL change against the plain GPT, per arm and slice, one panel per model
    store       NLL against kNN store tokens (r20M), per arm, on FineWeb and Wikipedia validation
    ann         NLL against kNN search FLOPs per token for exact and IVF-PQ search (r20M, 400M store)
    frontier    NLL against inference FLOPs / latency / memory (analysis/cost_frontier.json)
    facts       PopQA accuracy per subject-popularity bucket and arm, per store (r20M)
    grid        plain-GPT parametric fit and retrieval cells (analysis/fit_scaling.json)

Models are seed 0 of the ladder trained on 2B FineWeb-Edu tokens (``runs/rt2B_<size>_s0``).

    python analysis/paper_figs.py [--out paper/figs]
"""
import argparse
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "analysis", "figs")
RUNS = os.path.join(ROOT, "runs")
ARMS = ("knn_fixed", "knn_fixed_in_domain", "knn_adaptive", "ralm_top1", "ralm_top1+knn_fixed", "bma_knn",
        "bma_docs+knn", "bma_all")
LABEL = {"none": "No retrieval", "knn_fixed": "kNN-LM, fixed $\\lambda$",
         "knn_fixed_in_domain": "kNN-LM, $\\lambda$ tuned on test text", "knn_adaptive": "kNN-LM, adaptive $\\lambda$",
         "ralm_top1": "RALM, top-1 document", "ralm_top1+knn_fixed": "RALM + kNN-LM",
         "bma_knn": "MoRS, kNN-LMs only", "bma_docs+knn": "MoRS, documents + kNN-LMs",
         "bma_all": "MoRS (ours)", "bma_docs+adaptive": "MoRS, documents + adaptive kNN-LM"}
COLOR = {"none": "#555555", "knn_fixed": "#1f77b4", "knn_fixed_in_domain": "#9ecae1", "knn_adaptive": "#2ca02c",
         "ralm_top1": "#ff7f0e", "ralm_top1+knn_fixed": "#d62728", "bma_knn": "#bcbd22",
         "bma_docs+knn": "#e377c2", "bma_docs+adaptive": "#8c564b", "bma_all": "#6a0dad"}
DOMAIN = {"fineweb": "FineWeb", "wikipedia": "Wikipedia", "code": "Code"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8})


def slice_label(name):
    text, store = name.split("__")
    short = {"fineweb": "FW", "wikipedia": "Wiki", "code": "Code"}
    return f"text: {short[text.replace('_val', '')]}\nstore: {short[store]}"
SLICES = ("fineweb_val__fineweb", "wikipedia_val__wikipedia", "wikipedia_val__fineweb", "fineweb_val__wikipedia")
STORE = {"s20M": 2e7, "s100M": 1e8, "s400M": 4e8, "s2B": 2e9, "s4B": 4e9}


def load(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p)) if os.path.exists(p) else None


def run_dir(size):
    return f"runs/rt2B_{size}_s0"


def find_slice(slices, name):
    """``name`` or its streamed-store variant (fineweb_val__fineweb -> fineweb_val__fineweb2B)."""
    if name in slices:
        return name
    return next((k for k in slices if k.startswith(name) and k[len(name):] in ("2B", "4B")), None)


def save(fig, name, rect=(0, 0, 1, 1)):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout(rect=rect)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"paper_{name}.{ext}"), dpi=150)
    plt.close(fig)
    print("wrote", name)


def baselines_fig(sizes=("r20M", "r85M", "r300M"), method="exact"):
    res = {s: load(f"{run_dir(s)}/baselines_s20M.json") for s in sizes}
    res = {s: r for s, r in res.items() if r}
    if not res:
        return
    fig, axes = plt.subplots(2, len(res), figsize=(3.0 * len(res) + 2.2, 5.6), sharey="row", squeeze=False)

    def bars(ax, names, groups, get, labels):
        w = 0.8 / len(groups)
        for j, g in enumerate(groups):
            d = [get(x, g) for x in names]
            ax.bar(np.arange(len(names)) + j * w, [v["diff"] for v in d], w, label=labels[j], color=COLOR[g],
                   yerr=np.abs(np.array([v["ci95"] for v in d]).T - [v["diff"] for v in d]), capsize=1.5)
        ax.set_xticks(np.arange(len(names)) + 0.4 - w / 2)
        ax.set_xticklabels([slice_label(x) for x in names], fontsize=7)
        ax.axhline(0, color="k", lw=0.5)

    tuned = ("knn_fixed_in_domain", "knn_adaptive", "ralm_top1+knn_fixed")
    for col, (s, r) in enumerate(res.items()):
        sl = r["methods"][method]["slices"]
        names = [x for x in SLICES if x in sl]
        bars(axes[0][col], names, ARMS, lambda x, g: sl[x]["minus_none"][g], [LABEL[a] for a in ARMS])
        axes[0][col].set_title(f"{s}, 20M-token datastores")
        if all("bma_minus_tuned" in sl[x] for x in names):
            bars(axes[1][col], names, tuned, lambda x, g: sl[x]["bma_minus_tuned"]["bma_all"][g],
                 [LABEL[t] for t in tuned])
    axes[0][0].set_ylabel("NLL change from\nno retrieval (nats)")
    axes[1][0].set_ylabel("MoRS minus\nbaseline (nats)")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    axes[1][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
                       title="MoRS minus:", title_fontsize=7)
    save(fig, "baselines")


def best_method(r):
    m = r["methods"]
    return "exact" if "exact" in m else max(m, key=lambda k: (int(re.search(r"\d+", k).group()), "_r" in k))


def store_fig(size="r40M", arms=("knn_fixed", "knn_adaptive", "ralm_top1+knn_fixed", "bma_docs+knn", "bma_all")):
    pts = {}
    for tag, S in STORE.items():
        r = load(f"{run_dir(size)}/baselines_{tag}.json")
        if r:
            pts[S] = r["methods"][best_method(r)]["slices"]
    if len(pts) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, name in zip(axes, ("fineweb_val__fineweb", "wikipedia_val__fineweb")):
        S = sorted(x for x in pts if find_slice(pts[x], name))
        get = lambda x, arm: pts[x][find_slice(pts[x], name)]["nll"][arm]  # noqa: E731
        ax.axhline(get(S[0], "none"), color="k", ls="--", lw=0.8, label="No retrieval")
        for arm in arms:
            ax.plot(S, [get(x, arm) for x in S], "o-", label=LABEL[arm], color=COLOR[arm])
        ax.set_xscale("log")
        ax.set_xticks(S, [f"{x / 1e9:g}B" if x >= 1e9 else f"{x / 1e6:g}M" for x in S])
        ax.minorticks_off()
        ax.set_xlabel("FineWeb datastore size (tokens)")
        ax.set_title(f"{size}, {DOMAIN[name.split('__')[0].replace('_val', '')]} test text")
    axes[0].set_ylabel("Test NLL (nats)")
    axes[1].legend(fontsize=8)
    save(fig, "store")


def ann_fig(size="r40M", tag="s400M", arm="bma_all", sl="fineweb_val__fineweb"):
    sw = load(f"{run_dir(size)}/sweep_{tag}.json")
    bl = load(f"{run_dir(size)}/baselines_{tag}.json")
    if not (sw and bl):
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for m, r in bl["methods"].items():
        if sl not in r["slices"]:
            continue
        x = sw["methods"][m]["search_flops_per_query"]
        ax.scatter(x, r["slices"][sl]["nll"][arm], marker="*" if m == "exact" else "o", s=60 if m == "exact" else 25)
        ax.annotate(m, (x, r["slices"][sl]["nll"][arm]), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("kNN search FLOPs per token")
    ax.set_ylabel(f"{LABEL[arm]} NLL")
    ax.set_title(f"{size}, {tag} store")
    save(fig, "ann")


def frontier_fig():
    r = load("analysis/cost_frontier_2B.json")
    if not r:
        return
    keys = (("gflops", "Inference GFLOPs per query"), ("ms", "Latency per query (ms)"),
            ("bytes", "Inference memory (GB)"))
    scale = {"gflops": 1, "ms": 1, "bytes": 1e-9}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9))
    arms = sorted({x["arm"] for x in r["rows"]})
    for ax, (k, lab) in zip(axes, keys):
        for arm in arms:
            rows = [x for x in r["rows"] if x["arm"] == arm
                    and (k != "ms" or x.get("ms_source", "dedicated") == "dedicated")]
            ax.scatter([x[k] * scale[k] for x in rows], [x["nll"] for x in rows], s=14, label=LABEL.get(arm, arm),
                       color=COLOR.get(arm), zorder=3 if arm == "bma_all" else 2)
        f = r["frontier"][k]
        ax.step([x[k] * scale[k] for x in f], [x["nll"] for x in f], where="post", color="k", lw=0.8,
                label="Frontier")
        ax.set_xscale("log")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("FineWeb test NLL (nats)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, markerscale=1.5, frameon=False)
    save(fig, "frontier", rect=(0, 0.15, 1, 1))


def facts_fig(size="r85M", arms=("none", "knn_fixed", "knn_adaptive", "ralm_top1", "bma_docs+knn", "bma_all")):
    r = load(f"{run_dir(size)}/facts.json")
    if not r:
        return
    stores = list(r["stores"])
    fig, axes = plt.subplots(1, len(stores), figsize=(4.8 * len(stores), 3.6), sharey=True, squeeze=False)
    w = 0.8 / len(arms)
    for ax, s in zip(axes[0], stores):
        pop = r["stores"][s]["per_popularity"]
        for j, arm in enumerate(arms):
            ax.bar(np.arange(len(pop)) + j * w, [v["acc"][arm] for v in pop.values()], w,
                   label=LABEL.get(arm, "plain GPT"))
        ax.axhline(r["chance"], color="k", ls=":", lw=0.8)
        ax.set_xticks(np.arange(len(pop)) + 0.4 - w / 2)
        ax.set_xticklabels([f"{k}\nn={v['n']}" for k, v in pop.items()], fontsize=7)
        ax.set_xlabel("subject popularity (Wikipedia page views)")
        ax.set_title(f"{size}, {s} store")
    axes[0][0].set_ylabel(f"PopQA accuracy ({round(1 / r['chance'])} candidates)")
    axes[0][-1].legend(fontsize=7)
    save(fig, "facts")


def tokens(S):
    return f"{S / 1e9:g}B" if S >= 1e9 else f"{S / 1e6:g}M"


def grid_fig():
    """(a) NLL against parameters, plain GPT with its fit and one curve per store size; (b) the
    parameter multiplier N'/N of each cell against store tokens, one curve per model size."""
    r = load("analysis/fit_scaling_2B.json")
    if not r or not r["parametric"]:
        return
    par, base = r["parametric"], r["baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    N = np.array([b["N"] for b in base.values()])
    ax.errorbar(N, [b["nll"] for b in base.values()], yerr=[b["seed_sd"] or 0 for b in base.values()],
                fmt="ko", label="No retrieval")
    grid = np.geomspace(N.min() / 1.5, N.max() * 1.5, 100)
    ax.plot(grid, par["E"] + par["A"] * grid ** -par["alpha"], "k--", lw=0.8, label="Fitted law $L_0(N)$")
    for S in sorted({c["S"] for c in r["cells"]}):
        c = sorted((x for x in r["cells"] if x["S"] == S), key=lambda x: x["N"])
        ax.plot([x["N"] for x in c], [x["nll"] for x in c], "o-", label=f"With {tokens(S)}-token datastore")
    ax.set_xscale("log")
    ax.set_xticks(N, [f"{n / 1e6:.0f}M" for n in N])
    ax.minorticks_off()
    ax.set_xlabel("Model size: non-embedding parameters $N$")
    ax.set_ylabel("FineWeb test NLL (nats)")
    h, lab = ax.get_legend_handles_labels()
    order = sorted(range(len(lab)), key=lambda i: (lab[i] != "No retrieval", lab[i] != "Fitted law $L_0(N)$"))
    ax.legend([h[i] for i in order], [lab[i] for i in order], fontsize=8)
    ax = axes[1]
    # filled: N' within the plain models' range; hollow: extrapolated; omitted beyond 10x the largest
    n_max = N.max()
    for size in base:
        c = sorted((x for x in r["cells"] if x["size"] == size and x.get("param_multiplier")
                    and x["equivalent_params"] <= 10 * n_max), key=lambda x: x["S"])
        if c:
            line, = ax.plot([x["S"] for x in c], [x["param_multiplier"] for x in c], "-", label=size)
            for x in c:
                ax.plot(x["S"], x["param_multiplier"], "o", color=line.get_color(),
                        mfc=line.get_color() if x["equivalent_params"] <= n_max else "white")
    ax.set_xscale("log")
    ax.set_yscale("log")
    S = sorted({c["S"] for c in r["cells"]})
    ax.set_xticks(S, [tokens(x) for x in S])
    ys = [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    ax.set_yticks(ys, [f"{y:g}x" for y in ys])
    ax.minorticks_off()
    ax.set_xlabel("Datastore size $S$ (tokens)")
    ax.set_ylabel("Equivalent-parameter multiplier $N'/N$")
    ax.legend(fontsize=8, title="Model")
    save(fig, "grid")


def main():
    global FIG
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=FIG, help="figure directory")
    FIG = os.path.abspath(p.parse_args().out)
    for f in (baselines_fig, store_fig, ann_fig, frontier_fig, facts_fig, grid_fig):
        f()


if __name__ == "__main__":
    main()
