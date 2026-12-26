"""Plot the two-panel locality figure for the main text.

Produces `paper/figs/review_summary.pdf`:
  (a) Post-cutoff 2026 News (zero 13-gram overlap test windows): gain (-dNLL) vs. worst
      off-domain forgetting (max of FineWeb, Code dNLL) along step-size sweeps of global steps,
      top-k gradient memory and kNN-LM.
  (b) Cosine gate threshold tau on layer-9 gradient memory: zero-overlap News gain vs. worst
      off-domain forgetting.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.review_tables import load_frontiers

RUN = os.path.join(ROOT, "runs", "qwen3_1.7B_base")
OUT = os.path.join(ROOT, "paper", "figs", "review_summary.pdf")

# Palette of Bai et al. (KDD'24, LSGT), with one color per method role shared by all figures.
OI = {
    "gm": "#003F5B",
    "gm_light": "#58A4B0",
    "knn": "#FFA601",
    "cpt": "#404040",
    "cpt_light": "#9A9A9A",
    "warn": "#D45087",
    "ink": "#1A1A1A",
}


def main():
    curves, _ = load_frontiers()
    gm = json.load(open(os.path.join(RUN, "grad_memory_review_ablations_news2026.json")))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.38), dpi=300)
    fig.subplots_adjust(wspace=0.30, left=0.085, right=0.98, top=0.87, bottom=0.2)

    # (a) gain vs. forgetting along step-size sweeps
    xmax = 0.05
    ax1.grid(True, ls=":", lw=0.5, color="#cccccc", zorder=0)
    styles = [
        ("loc5", "Top-$k$ GM, 5L", OI["gm"], "-", "s"),
        ("loc9", "Top-$k$ GM, L9", OI["gm_light"], "-", "o"),
        ("knn", "kNN-LM", OI["knn"], "-", "P"),
        ("glob5", "Global step, 5L", OI["cpt"], "--", "s"),
        ("glob9", "Global step, L9", OI["cpt_light"], "--", "o"),
    ]
    for key, label, color, ls, marker in styles:
        xy = [(x, y) for x, y in curves[key] if x <= xmax]
        ax1.plot([x for x, _ in xy], [y for _, y in xy], ls=ls, color=color, lw=1.6, marker=marker,
                 ms=4.2, markeredgecolor="black", markeredgewidth=0.3, label=label, zorder=3)
    glob_best = max(y for k in ("glob9", "glob5") for x, y in curves[k] if x <= 0.01)
    loc_best = max(y for x, y in curves["loc9"] if x <= 0.01)
    xa = 0.0075
    ax1.annotate("", xy=(xa, loc_best), xytext=(xa, glob_best),
                 arrowprops=dict(arrowstyle="<->", color=OI["warn"], lw=1.1), zorder=6)
    ax1.text(xa + 0.0012, (loc_best + glob_best) / 2 - 0.006, f"{loc_best / glob_best:.0f}$\\times$ gain at\nsame forgetting",
             color=OI["warn"], fontsize=7.3, fontweight="bold", va="center", ha="left")
    ax1.set_xlim(-0.002, xmax)
    ax1.set_ylim(0.0, 0.13)
    ax1.set_yticks([0.0, 0.02, 0.04, 0.06, 0.08])
    ax1.set_xlabel("Worst forgetting on FineWeb or Code (nats)")
    ax1.set_ylabel("News gain, 0% overlap (nats)")
    ax1.set_title("(a) Local lookups beat global steps", fontweight="bold", pad=6)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, edgecolor="#dddddd",
               handlelength=2.0, columnspacing=0.8, labelspacing=0.25, borderpad=0.35)

    # (b) cosine gate threshold
    taus = ["-1.0", "0.4", "0.5", "0.6", "0.7", "0.8"]
    x = np.arange(len(taus))
    d = gm["gm_deferral"]
    gain = [-d[t]["news2026_val_clean"]["diff"] for t in taus]
    forget = [max(d[t]["fineweb_val"]["diff"], d[t]["code_val"]["diff"]) for t in taus]
    i07 = taus.index("0.7")

    ax2.axvspan(i07 - 0.25, i07 + 0.25, color="#C9DAF8", alpha=0.5, zorder=0)
    ax2.grid(True, ls=":", lw=0.5, color="#cccccc", zorder=0)
    ax2.plot(x, gain, color=OI["gm"], lw=1.7, marker="o", ms=4.5, label="News gain, 0% overlap")
    ax2.plot(x, forget, color=OI["warn"], lw=1.7, ls="--", marker="v", ms=4.5,
             label="Worst forgetting, FineWeb or Code")
    ax2.annotate(f"$\\tau{{=}}0.7$: keeps {gain[i07] / gain[0]:.0%} of the gain,\n"
                 f"forgetting $\\leq${forget[i07]:.3f}",
                 xy=(i07, forget[i07]), xytext=(3.65, 0.026), fontsize=7.1, color=OI["ink"],
                 arrowprops=dict(arrowstyle="->", color=OI["ink"], lw=0.8), ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#bbbbbb", lw=0.5))
    ax2.set_xticks(x)
    ax2.set_xticklabels(["no gate"] + taus[1:])
    ax2.set_ylim(-0.003, 0.068)
    ax2.set_xlabel("Cosine gate threshold $\\tau$ (layer-9 GM)")
    ax2.set_ylabel("$|\\Delta$NLL$|$ (nats)")
    ax2.set_title("(b) The gate removes forgetting", fontweight="bold", pad=6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd",
               handlelength=1.8, labelspacing=0.25, borderpad=0.35)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
