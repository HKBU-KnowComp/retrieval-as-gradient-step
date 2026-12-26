"""Figures for the Qwen3-1.7B continual-pretraining pilot, from whichever result files exist.

    forgetting   validation NLL change against tokens of up-training, per domain (runs/<cpt>/metrics.jsonl)
    compare      in-domain gain and other-domain change: up-training vs. a store over the same text,
                 on the frozen base model (runs/<base>/knn_bma_dense.json)

    python analysis/qwen_pilot_figs.py [--out paper/figs]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
DOMAINS = (("fineweb_val", "FineWeb (up-training domain)", "tab:blue"),
           ("wikipedia_val", "Wikipedia", "tab:orange"),
           ("code_val", "Code", "tab:green"))


def load_val(run):
    path = os.path.join(RUNS, run, "metrics.jsonl")
    cfg = json.load(open(os.path.join(RUNS, run, "train_config.json")))
    tok_per_step = cfg["global_bs"] * cfg["seq"]
    rows = [json.loads(line) for line in open(path)]
    return [(r["step"] * tok_per_step, r["val"]) for r in rows if "val" in r], cfg["tokens"]


def forgetting(run, out):
    vals, total = load_val(run)
    base = vals[0][1]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for key, label, color in DOMAINS:
        ax.plot([t / 1e6 for t, _ in vals], [v[key] - base[key] for _, v in vals], "o-", color=color, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlim(0, total / 1e6)
    ax.set_xlabel("Tokens of up-training (millions)")
    ax.set_ylabel("NLL change vs. base model (nats)\nlower is better")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"pilot_forgetting.{ext}"), dpi=200)
    plt.close(fig)


def compare(cpt, base_run, out):
    vals, _ = load_val(cpt)
    first, last = vals[0][1], vals[-1][1]
    res = json.load(open(os.path.join(RUNS, base_run, "knn_bma_dense.json")))["results"]

    def gain(key):
        n = res[key]["nll"]
        return n["docs+knn"] - n["none"]

    groups = ["FineWeb\n(in-domain)", "Wikipedia\n(other domain)"]
    up = [last["fineweb_val"] - first["fineweb_val"], last["wikipedia_val"] - first["wikipedia_val"]]
    store = [gain("fineweb_val/fineweb_store"), gain("wikipedia_val/fineweb_store")]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = range(len(groups))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], up, w, color="tab:red", label=f"Up-training ({vals[-1][0] / 1e6:.0f}M tokens)")
    b2 = ax.bar([i + w / 2 for i in x], store, w, color="tab:blue", label="Frozen model + 20M-token FineWeb store")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.annotate(f"{v:+.3f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                        va="bottom" if v > 0 else "top", fontsize=8, xytext=(0, 2 if v > 0 else -2),
                        textcoords="offset points")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.set_ylabel("NLL change (nats)\nlower is better")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.02, hi + 0.06)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"pilot_compare.{ext}"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpt", default="qwen3_1.7B_cpt1B")
    ap.add_argument("--base", default="qwen3_1.7B_base")
    ap.add_argument("--out", default=os.path.join(ROOT, "paper", "figs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(RUNS, a.cpt, "metrics.jsonl")):
        forgetting(a.cpt, a.out)
        if os.path.exists(os.path.join(RUNS, a.base, "knn_bma_dense.json")):
            compare(a.cpt, a.base, a.out)


if __name__ == "__main__":
    main()
