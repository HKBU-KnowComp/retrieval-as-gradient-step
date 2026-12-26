"""Appendix figures that replace trend and sweep tables.

Reads the table bodies already generated into paper/*_tables.tex, so every plotted number is the
number the tables used to print. Run from the repo root: python analysis/appendix_figures.py
"""
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
FIGS = os.path.join(PAPER, "figs")

C = {"base": "#404040", "gm": "#003F5B", "gm1": "#58A4B0", "docs": "#70AD47", "mors": "#BC5090",
     "cpt": "#FFA600", "warn": "#D45087", "grey": "#9a9a9a"}

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})


def body(macro):
    for f in glob.glob(os.path.join(PAPER, "*_tables.tex")):
        s = open(f, encoding="utf-8").read()
        k = s.find("\\" + macro)
        if k < 0:
            continue
        k2 = s.index("{", k)
        depth = 0
        for j in range(k2, len(s)):
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                break
        rows = []
        for line in s[k2 + 1:j].split("\\\\"):
            line = re.sub(r"\\(midrule|addlinespace\[[^\]]*\]|cmidrule\([^)]*\)\{[^}]*\})", "", line).strip()
            line = line.lstrip("%").strip()
            if not line or "multicolumn" in line:
                continue
            rows.append([c.strip() for c in line.split("&")])
        return rows
    raise KeyError(macro)


def num(cell):
    t = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    t = t.replace("$", "").replace("\\,", "").replace(",", "").replace("\\%", "").replace("%", "")
    m = re.search(r"[-+]?\d+(\.\d+)?", t)
    return float(m.group()) if m else None


def style(ax):
    ax.grid(True, ls=":", lw=0.5, color="#cccccc")
    ax.tick_params(length=2, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_newsscalerank():
    rows = body("TabNewsScaleRankBody")
    base = [num(c) for c in rows[0][1:]]
    size = [(r[0].replace("\\quad", "").strip(), [num(c) for c in r[1:]]) for r in rows[1:5]]
    pca = [(r[0].replace("\\quad", "").strip(), [num(c) for c in r[1:]]) for r in rows[5:9]]
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.55))
    xs = [0.5, 1, 5, 20]
    ax = axes[0]
    for col, lab, colr, ls in ((0, "All windows", C["gm"], "-"), (1, "0% overlap", C["gm1"], "-"),
                               (2, "Global step (all)", C["grey"], "--")):
        ax.plot(xs, [v[col] for _, v in size], color=colr, ls=ls, marker="o", ms=2.5, lw=1.0, label=lab)
    ax.axhline(base[0], color=C["base"], lw=0.7, ls=":", label="Base model")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.5M", "", "5M", "20M"])
    ax.minorticks_off()
    ax.set_title("(a) Datastore size", pad=2)
    ax.set_ylabel("News test NLL (nats)", labelpad=1.5)
    style(ax)
    ax = axes[1]
    ranks = [2048, 512, 128, 32]
    for col, lab, colr in ((0, "All windows", C["gm"]), (1, "0% overlap", C["gm1"])):
        ax.plot(ranks, [v[col] for _, v in pca], color=colr, marker="o", ms=2.5, lw=1.0, label=lab)
    ax.axhline(base[0], color=C["base"], lw=0.7, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels(["full", "512", "128", "32"])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_title("(b) PCA rank of stored values", pad=2)
    style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.8, columnspacing=1.0)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "app_newsscalerank.pdf")
    fw = [v[3] for _, v in size + pca]
    return max(abs(x - base[3]) for x in fw)


def fig_gmcomplement():
    rows = body("TabGmComplementBody")
    labels = [re.sub(r"\s*\(\$n\{=\}(\d+)\$\)", r"\n(n=\1)", r[0]) for r in rows]
    vals = np.array([[num(c) for c in r[1:]] for r in rows])
    fig, ax = plt.subplots(figsize=(3.3, 1.6))
    x = np.arange(len(rows))
    w = 0.26
    for i, (lab, colr) in enumerate((("Base + 16 docs", C["docs"]), ("Base + GM 5L", C["gm"]),
                                     ("GM on top of docs", C["mors"]))):
        bars = ax.bar(x + (i - 1) * w, -vals[:, i], w, color=colr, label=lab)
        for b, v in zip(bars, vals[:, i]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003, f"{-v:.3f}", ha="center",
                    va="bottom", fontsize=5.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("NLL gain over base (nats)", labelpad=1.5)
    ax.set_ylim(0, 0.24)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), handlelength=1.2,
              columnspacing=0.9)
    style(ax)
    ax.grid(axis="x", visible=False)
    save(fig, "app_gmcomplement.pdf")


def fig_equalflop():
    rows = body("TabEqualFlopAllBody")
    names = [r[0].replace(" / ", " / ") for r in rows]
    vals = np.array([[num(c) for c in r[1:]] for r in rows])
    delta = vals[:, 1:] - vals[:, :1]
    cols = ["Top-1", "REPLUG", "Concat-8", r"BMA ($\alpha$=0)", r"MoRS ($\alpha$=0.01)"]
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    lim = 0.035
    im = ax.imshow(np.clip(delta, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            d = delta[i, j]
            ax.text(j, i, f"{d:+.3f}", ha="center", va="center", fontsize=5.6,
                    color="white" if abs(d) > 0.6 * lim else "black",
                    fontweight="bold" if j == delta.shape[1] - 1 else "normal")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=20, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_ylabel("Test domain / datastore", labelpad=1.5)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label(r"$\Delta$NLL vs. base (nats)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, length=2)
    save(fig, "app_equalflop.pdf")
    return int((delta > 0).sum(axis=0)[-1])


def fig_scale100m():
    rows = body("TabScaleHundredMBody")
    s = [num(r[0]) for r in rows]
    v = np.array([[num(c) for c in r[1:]] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.55))
    ax = axes[0]
    ax.plot(s, v[:, 0], color=C["gm1"], marker="o", ms=2.5, lw=1.0, label="1 layer")
    ax.plot(s, v[:, 1], color=C["gm"], marker="s", ms=2.5, lw=1.0, label="5 layers")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("Storage (GB)", labelpad=1.5)
    ax.set_title("(a) Storage", pad=2)
    ax.legend(frameon=False, loc="upper left", handlelength=1.5)
    ax = axes[1]
    for col, lab, colr, mk in ((2, "search, nprobe=8", C["gm1"], "o"), (3, "search, nprobe=32", C["gm"], "s"),
                               (4, "1-bit gather", C["docs"], "^"), (5, "total, nprobe=32", C["mors"], "*")):
        ax.plot(s, v[:, col], color=colr, marker=mk, ms=3 if mk == "*" else 2.5, lw=1.0, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("CPU lookup (ms/token)", labelpad=1.5)
    ax.set_title("(b) Lookup latency", pad=2)
    for ax in axes:
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1M", "10M", "100M"])
        ax.minorticks_off()
        ax.set_xlabel("Stored tokens $S$", labelpad=1)
        style(ax)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.5, columnspacing=1.0)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "app_scale100m.pdf")


def fig_mechsens():
    rows = body("TabMechSensBody")
    base_wiki = num(rows[0][2])
    groups, cur = [], None
    keys = {"tau": r"\tau", "k": "k=", "T": r"\beta_", "d": "d=", "c": "c="}
    for r in rows[1:]:
        lab = r[0].replace("\\quad", "").strip()
        g = next(g for g, p in keys.items() if p in lab)
        val = lab.split("=")[-1].strip(" $")
        val = -1.0 if "infty" in val else float(val)
        if cur is None or cur[0] != g:
            cur = (g, [])
            groups.append(cur)
        cur[1].append((val, r))
    fig = plt.figure(figsize=(6.8, 1.65))
    gs = fig.add_gridspec(1, 8, width_ratios=[1, 0.32, 1, 1, 1, 1, 0.24, 1], wspace=0.35)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 2, 3, 4, 5, 7)]
    titles = {"tau": r"(b) Gate $\tau$", "k": r"(c) Neighbors $k$", "T": r"(d) Temp. $\beta_{\mathrm{sm}}$",
              "d": r"(e) Key dim $d$", "c": r"(f) Step size $c$"}
    shown = {"k": [8, 32, 128], "T": [0.1, 1, 3], "d": [64, 128, 512], "c": [0.01, 0.05, 0.35]}
    fw_dev = []
    tau_pts = groups[0][1]
    tau_x = list(range(len(tau_pts)))
    tau_lab = [r"$-\infty$" if p[0] < 0 else (f"{p[0]:g}" if i % 2 == 0 else "")
               for i, p in enumerate(tau_pts)]
    act = np.array([[float(x) for x in re.findall(r"\d+", p[1][1])] for p in tau_pts])
    ax = axes[0]
    for j, (lab, colr, mk) in enumerate((("Wikipedia", C["gm"], "o"), ("FineWeb", C["docs"], "^"),
                                         ("Code", C["cpt"], "s"))):
        ax.plot(tau_x, act[:, j], color=colr, lw=1.0, marker=mk, ms=2.5, label=lab)
    ax.set_xticks(tau_x)
    ax.set_xticklabels(tau_lab)
    ax.set_ylim(-5, 108)
    ax.set_ylabel("Tokens above $\\tau$ (%)", labelpad=1.5)
    ax.set_title(r"(a) Active tokens", pad=4)
    style(ax)
    base_fw = num(rows[0][3])
    for ax, (g, pts) in zip(axes[1:], groups):
        xs = tau_x if g == "tau" else [p[0] for p in pts]
        wiki = [num(p[1][2]) - base_wiki for p in pts]
        ax.plot(xs, wiki, color=C["gm"], marker="o", ms=2.5, lw=1.0, label="Wikipedia")
        fw = [(x, num(p[1][3]) - base_fw) for x, p in zip(xs, pts) if num(p[1][3]) is not None]
        if fw:
            ax.plot(*zip(*fw), color=C["docs"], marker="^", ms=2.5, lw=1.0, label="FineWeb")
        ax.axhline(0, color=C["base"], lw=0.7, ls=":")
        fw_dev += [abs(v) for _, v in fw]
        if g == "tau":
            ax.set_xticks(tau_x)
            ax.set_xticklabels(tau_lab)
            ax.set_ylabel(r"$\Delta$NLL vs. base (nats)", labelpad=1.5)
        else:
            ax.set_xscale("log", base=2 if g in ("k", "d") else 10)
            ax.set_xticks(shown[g])
            ax.set_xticklabels([f"{x:g}" for x in shown[g]])
            ax.minorticks_off()
        if g != "c":
            ax.set_ylim(-0.027, 0.008)
        else:
            ax.set_ylim(-0.027, 0.096)
            ax.set_yticks([-0.02, 0.0, 0.04, 0.08])
        if g in ("k", "T", "d"):
            ax.set_yticklabels([])
        ax.set_title(titles[g], pad=4)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.00), handlelength=1.6, columnspacing=1.5, fontsize=6.8)
    save(fig, "app_mechsens.pdf")
    return max(fw_dev)


if __name__ == "__main__":
    fw = fig_newsscalerank()
    fig_gmcomplement()
    worse = fig_equalflop()
    fig_scale100m()
    fwm = fig_mechsens()
    print(f"newsscalerank max |FineWeb - base| = {fw:.3f}")
    print(f"equalflop MoRS slices worse than base = {worse}")
    print(f"mechsens max |FineWeb - base| = {fwm:.3f}")
