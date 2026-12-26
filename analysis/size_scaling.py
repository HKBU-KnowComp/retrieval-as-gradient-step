"""Memory vs. model size on Qwen3-{0.6B,1.7B,4B}-Base (scripts/size_jobs.sh, scripts/size_facts.sh).

Qwen3-8B is excluded: its bf16-trained activations overflow in fp16, and V100s lack bf16 (fp16 base
FineWeb NLL 2.53, worse than 4B's 2.25).

For every size and domain (News-2026, Wikipedia; 20M-token stores) scores, on the seed-0 test half:
the plain model, five-layer gradient memory, MoRS over 16 documents, and full MoRS (documents + five-layer
gradient memory). The gradient-memory strength c is chosen per model on the tuning half's in-domain NLL
and reused inside MoRS, as in the Qwen3-1.7B tables.
Effective size: the non-embedding parameter count N at which the plain models, interpolated linearly in
log N, reach a memory-augmented model's NLL; reported only inside the plain models' range.

    python analysis/size_scaling.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.review_tables import compute_news2026_overlaps, wnll  # noqa: E402
from npscale.clusterbma import fixed_share_logprobs  # noqa: E402
from npscale.mixvariants import group_prior  # noqa: E402

SIZES = (("0.6B", 0.44), ("1.7B", 1.4), ("4B", 3.6), ("8B", 6.95))
DOMAINS = {"news": ("news20M" if False else "news2026_20M", "news2026_val"), "wiki": ("wiki20M", "wikipedia_val")}
OFF = ("fineweb_val", "code_val")
CS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
PERM = np.random.default_rng(0).permutation(512)
TUNE, TEST = np.sort(PERM[:256]), np.sort(PERM[256:])
ARMS = ("base", "gm5", "docs", "mors")
MID = {"0.6B": "9o", "1.7B": "9o", "4B": "12o", "8B": "12o"}
TAUS = (0.6, 0.7, 0.8)


def _run_dir(size):
    if size == "8B":
        fp32 = os.path.join(ROOT, "runs", "qwen3_8B_fp32")
        if os.path.isdir(fp32):
            return fp32
    return os.path.join(ROOT, "runs", f"qwen3_{size}_base")


def sources(size, dom):
    run = _run_dir(size)
    if size == "1.7B" and dom == "news":
        return os.path.join(run, "grad_memory_news2026_depth.npz"), os.path.join(run, "news2026_s20M_lps.npz")
    return os.path.join(run, f"gm_size_{dom}.npz"), os.path.join(run, f"docs_size_{dom}_lps.npz")


def mean_nll(lp, rows):
    return float(wnll(lp, rows).mean())


def score(size, dom, clean):
    store, ev_in = DOMAINS[dom]
    evs = (ev_in,) + OFF
    anchor_p = os.path.join(_run_dir(size), "base_anchor_lps.npz")
    if os.path.exists(anchor_p):
        za = np.load(anchor_p)
        if all(f"{e}__base" in za.files for e in evs):
            row = {}
            for e in evs:
                lp = za[f"{e}__base"][:, 63:]
                row[e] = mean_nll(lp, TEST)
                if e == ev_in and clean is not None:
                    row[e + "_clean"] = mean_nll(lp, clean)
            return {"base": row}
    gm_p, doc_p = sources(size, dom)
    has_gm = os.path.exists(gm_p)
    if not os.path.exists(doc_p):
        return None
    zd = np.load(doc_p)
    zg = np.load(gm_p) if has_gm else None
    gate_p = os.path.join(_run_dir(size), f"gm_gate_{dom}.npz")
    zt = np.load(gate_p) if os.path.exists(gate_p) else None
    if zt is not None and not all(f"{e}__plain" in zt.files for e in (ev_in,) + OFF):
        zt = None
    mid = MID[size]

    def lp_base(e):
        if zg is not None and f"{e}__plain" in zg.files:
            return zg[f"{e}__plain"][:, 63:]
        return zd[f"{e}__{store}__base"][:, 63:]

    def lp_docs(e):
        return list(zd[f"{e}__{store}__docs"][:, :, 63:])

    def mix_docs(e):
        d = lp_docs(e)
        return fixed_share_logprobs([lp_base(e)] + d, 0.01, group_prior(len(d), 0, 0.5, 0.5, 0.0))

    lps = {"base": lp_base, "docs": mix_docs}
    out = {}
    if has_gm:
        def lp_from(z, group, tag):
            return lambda e, c: z[f"{e}__{store}__{group}:soft0.3{tag}_c{c}"][:, 63:]

        def tuned(f, z, group, tag):
            cs = [c for c in CS if f"{ev_in}__{store}__{group}:soft0.3{tag}_c{c}" in z.files]
            c = min(cs, key=lambda c: mean_nll(f(ev_in, c), TUNE))
            return (lambda e: f(e, c)), c

        gm5, c_gm = tuned(lp_from(zg, "all", ""), zg, "all", "")
        gm1, c_gm1 = tuned(lp_from(zg, mid, ""), zg, mid, "")

        def mix(e, docs=True, gm=False):
            d = lp_docs(e) if docs else []
            g = [gm5(e)] if gm else []
            w = (1 / 3, 1 / 3, 1 / 3) if docs and gm else (0.5, 0.5 if docs else 0.0, 0.5 if gm else 0.0)
            return fixed_share_logprobs([lp_base(e)] + d + g, 0.01, group_prior(len(d), len(g), *w))

        lps.update({"gm1": gm1, "gm5": gm5, "gm5mix": lambda e: mix(e, docs=False, gm=True),
                    "mors": lambda e: mix(e, gm=True)})
        out.update({"c_gm5": c_gm, "c_gm1": c_gm1, "c_mors": c_gm})
        if zt is not None:
            for tau in TAUS:
                g1, out[f"c_gm1_tau{tau}"] = tuned(lp_from(zt, mid, f"_tau{tau}"), zt, mid, f"_tau{tau}")
                g5, out[f"c_gm5_tau{tau}"] = tuned(lp_from(zt, "all", f"_tau{tau}"), zt, "all", f"_tau{tau}")
                lps[f"gm1_tau{tau}"], lps[f"gm5_tau{tau}"] = g1, g5
            s1, _ = tuned(lp_from(zt, mid, ""), zt, mid, "")
            s5, _ = tuned(lp_from(zt, "all", ""), zt, "all", "")
            lps["gm1_stream"], lps["gm5_stream"] = s1, s5
            tj = json.load(open(gate_p.replace(".npz", ".json")))
            out["diag"] = {"active_frac": {e: tj["active_frac"][e] for e in evs},
                           "mean_top1cos": {e: tj["mean_top1cos"][e] for e in evs}}
    for arm, f in lps.items():
        row = {}
        for e in evs:
            lp = f(e)
            row[e] = mean_nll(lp, TEST)
            if e == ev_in and clean is not None:
                row[e + "_clean"] = mean_nll(lp, clean)
        out[arm] = row
    return out


def effective_size(base_nll, ns, nll):
    """(N, extrapolated) at which the plain models, linear in log N, reach ``nll``.

    Below the largest model's NLL the last segment is extended; since NLL is convex in log N under a
    power law, this underestimates N, so extrapolated values are lower bounds. None above the smallest."""
    ln = np.log(ns)
    if np.any(np.diff(base_nll) >= 0) or nll > base_nll[0]:
        return None
    if nll >= base_nll[-1]:
        return float(np.exp(np.interp(nll, base_nll[::-1], ln[::-1]))), False
    slope = (base_nll[-1] - base_nll[-2]) / (ln[-1] - ln[-2])
    return float(np.exp(ln[-1] + (nll - base_nll[-1]) / slope)), True


def facts(size):
    p = os.path.join(_run_dir(size), "facts_docs.json")
    if not os.path.exists(p):
        return None
    w = json.load(open(p))["stores"]["wikipedia"]
    out = {"base": w["acc"]["none"]}
    if "bma_docs" in w["acc"]:
        out["docs"] = w["acc"]["bma_docs"]
        out["ralm_top1"] = w["acc"]["ralm_top1"]
        out["docs_minus_base"] = w["acc_minus_none"]["bma_docs"]
    return out


COLORS = {"base": "#404040", "gm1_tau0.7": "#58A4B0", "gm5": "#003F5B", "docs": "#70AD47", "mors": "#BC5090"}
LABELS = {"base": "No memory", "gm1_tau0.7": r"GM (1L, $\tau$=0.7)", "gm5": "GM (5L)",
          "docs": "MoRS (16 docs)", "mors": "MoRS (docs+GM 5L)"}
MARKERS = {"base": "o", "gm1_tau0.7": "D", "gm5": "s", "docs": "^", "mors": "*"}
PLOT_ARMS = ("base", "gm1_tau0.7", "gm5", "docs", "mors")
# (arm, label, serve cost, storage) with Qwen3-1.7B costs from the compute-cost table (review_tables.py);
# base + GM 5L adds one plain pass to the five-layer hook
GM_ALONE = (
    ("gm1_tau0.7", r"GM 1L, $\tau=0.7$", r"\CostGmNineX{}$\times$", r"\CostGmNineGB{}\,GB"),
    ("gm5", "GM 5L", r"\CostGmFiveX{}$\times$", r"\CostGmFiveGB{}\,GB"),
    ("gm5_tau0.7", r"GM 5L, $\tau=0.7$", r"\CostGmFiveX{}$\times$", r"\CostGmFiveGB{}\,GB"),
    ("gm5mix", r"base + GM 5L", r"34$\times$", r"\CostGmFiveGB{}\,GB"),
    ("docs", r"base + 16 passages", r"\CostMorsDocsX{}$\times$", "117\\,MB"),
    ("mors", r"passages + GM 5L", r"\CostMorsFullX{}$\times$", "257\\,GB"),
)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    panels = [
        ("news", "news2026_val", "(a) News-2026, all windows", "Test NLL (nats)"),
        ("news", "news2026_val_clean", "(b) News-2026, 0% overlap", None),
        ("popqa", "popqa", "(c) PopQA (Wiki store)", "Accuracy (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.02), dpi=300)
    for i, (ax, (dom, key, title, ylab)) in enumerate(zip(axes, panels)):
        rows = [(n, res["sizes"][s]) for s, n in SIZES]
        if dom == "popqa":
            for arm, src in (("base", "base"), ("docs", "docs")):
                pts = [(n, 100 * r["popqa"][src]) for n, r in rows if r["popqa"] and src in r["popqa"]]
                if pts:
                    ax.plot(*zip(*pts), color=COLORS[arm], marker=MARKERS[arm], ms=4.5, lw=1.4,
                            ls="--" if arm == "base" else "-", label=LABELS[arm], zorder=3)
            # Highlight 1.7B + MoRS ~ 2.0x equivalent size
            y_17 = 100 * res["sizes"]["1.7B"]["popqa"]["docs"]
            n_eq = res["effective"]["popqa"]["1.7B"]["docs"][0]
            ax.annotate("", xy=(n_eq, y_17), xytext=(1.4, y_17),
                        arrowprops=dict(arrowstyle="->", color=COLORS["docs"], lw=1.05), zorder=5)
            ax.text(1.44, y_17 - 0.50, r"2.0$\times$", color=COLORS["docs"],
                    fontsize=7.3, fontweight="bold", ha="left", va="top")
        else:
            for arm in PLOT_ARMS:
                pts = [(n, r[dom][arm][key]) for n, r in rows if r[dom] and arm in r[dom]]
                if pts:
                    ax.plot(*zip(*pts), color=COLORS[arm], marker=MARKERS[arm],
                            ms=6.2 if arm == "mors" else 4.0,
                            lw=1.6 if arm == "mors" else 1.2,
                            ls="--" if arm == "base" else "-", label=LABELS[arm], zorder=4 if arm == "mors" else 3)
            # Subtle horizontal reference line at 8B base NLL
            y8 = res["sizes"]["8B"][dom]["base"][key]
            ax.axhline(y8, color="#888888", ls=":", lw=0.85, zorder=1)
            if key == "news2026_val":
                ax.text(0.45, y8 + 0.015, "8B base", color="#555555", fontsize=6.8, va="bottom", ha="left")
                ax.annotate(r"1.7B+MoRS < 8B", xy=(1.4, res["sizes"]["1.7B"]["news"]["mors"][key] - 0.01),
                            xytext=(1.15, 1.94), fontsize=6.9, color=COLORS["mors"], fontweight="bold",
                            ha="center", va="center",
                            arrowprops=dict(arrowstyle="->", color=COLORS["mors"], lw=0.85))
            else:
                ax.set_ylim(2.01, None)
                ax.text(0.45, y8 + 0.015, "8B base", color="#555555", fontsize=6.8, va="bottom", ha="left")
                ax.annotate(r"4B+MoRS $\approx$ 8B", xy=(3.40, res["sizes"]["4B"]["news"]["mors"][key] - 0.010),
                            xytext=(2.35, 2.055), fontsize=6.9, color=COLORS["mors"], fontweight="bold",
                            ha="right", va="center",
                            arrowprops=dict(arrowstyle="->", color=COLORS["mors"], lw=0.85,
                                            shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=0.12"))
        ax.set_xscale("log")
        shown = [(s, n) for s, n in SIZES if res["sizes"][s][dom]]
        ax.set_xticks([n for _, n in shown])
        ax.set_xticklabels([s for s, _ in shown])
        ax.minorticks_off()
        ax.set_xlabel("Model size (non-emb. params)")
        ax.set_title(title, fontweight="bold", pad=5)
        ax.grid(True, ls=":", lw=0.5, color="#cccccc", zorder=0)
        ax.tick_params(length=2.5, pad=2.0)
        if ylab:
            ax.set_ylabel(ylab, labelpad=2.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.19, top=0.77, wspace=0.30)
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.53, 0.865),
               handlelength=1.7, columnspacing=1.0, handletextpad=0.4)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def tex(res, path):
    def f(v, bold=False):
        s = "--" if v is None else f"{v:.3f}"
        return f"\\textbf{{{s}}}" if bold and v is not None else s

    eff = res["effective"]

    def ratio(key, size, arm):
        e = eff.get(key, {}).get(size, {}).get(arm)
        if e is None:
            return "--"
        return ("$\\geq$" if e[1] else "") + f"{e[0] / dict(SIZES)[size]:.1f}"

    rows = []
    gm_sizes = [s for s, _ in SIZES if res["sizes"][s]["news"] and "mors" in res["sizes"][s]["news"]]
    for size, _ in SIZES:
        r = res["sizes"][size]
        if not (r["news"] and r["wiki"]):
            continue
        has_mem = any(a in r["news"] for a in ("mors", "docs"))
        if not has_mem:
            lbl = f"Qwen3-{size}$^\\dagger$"
            cells = [lbl]
            for dom, key in (("news", "news2026_val"), ("news", "news2026_val_clean"), ("wiki", "wikipedia_val")):
                cells += [f(r[dom]["base"][key]), "--", "--"]
            cells.append("--")
            p = r["popqa"]
            cells += ([f"{100 * p['base']:.1f}", "--", "--"] if p else ["--"] * 3)
            rows.append(" & ".join(cells) + r"\\")
            continue
        arm_n = "mors" if "mors" in r["news"] else "docs"
        arm_w = "mors" if "mors" in r["wiki"] else "docs"
        lbl = f"Qwen3-{size}" + ("$^*$" if arm_n == "docs" else "")
        cells = [lbl]
        for dom, key, arm in (("news", "news2026_val", arm_n), ("news", "news2026_val_clean", arm_n),
                              ("wiki", "wikipedia_val", arm_w)):
            cells += [f(r[dom]["base"][key]), f(r[dom][arm][key], True), ratio(key, size, arm) + "$\\times$"]
        cells.append(f"${r['wiki'][arm_w]['fineweb_val'] - r['wiki']['base']['fineweb_val']:+.3f}$")
        p = r["popqa"]
        cells += ([f"{100 * p['base']:.1f}", f"\\textbf{{{100 * p['docs']:.1f}}}",
                   ratio("popqa", size, "docs") + "$\\times$"] if (p and "docs" in p) else ["--"] * 3)
        rows.append(" & ".join(cells) + r"\\")

    lines = ["% generated by analysis/size_scaling.py", "\\def\\TabSizeBody{%", *rows, "}"]

    def worst(arm):
        d = [r[dom][arm][off] - r[dom]["base"][off] for r in res["sizes"].values() for dom in DOMAINS
             if r[dom] and arm in r[dom] for off in OFF]
        return max(d) if d else None

    gm_rows = [r"\multicolumn{8}{@{}l}{\textit{Gradient memory alone}}\\"]
    for arm, label, serve, store in GM_ALONE:
        if all(arm not in (res["sizes"][s]["news"] or {}) for s in gm_sizes):
            continue
        if arm == "gm5mix":
            gm_rows.append(r"\midrule\multicolumn{8}{@{}l}{\textit{Online mixing (\method{})}}\\")
        w = worst(arm)
        cells = [label] + [ratio("news2026_val_clean", s, arm) + "$\\times$" for s in gm_sizes]
        cells += [ratio("wikipedia_val", "1.7B", arm) + "$\\times$",
                  "--" if w is None else f"${w:+.3f}$", serve, store]
        gm_rows.append(" & ".join(cells) + r"\\")
    lines += ["\\def\\TabGmAloneBody{%", *gm_rows, "}"]
    tag_map = {"0.6B": "ZeroSix", "1.7B": "OneSeven", "4B": "Four", "8B": "Eight"}
    for arm, name in (("gm1_tau0.7", "GmNine"), ("gm5", "GmFive"), ("gm5_tau0.7", "GmFiveTau"), ("docs", "Docs"),
                      ("mors", "Mors"), ("gm5mix", "GmFiveMix")):
        w = worst(arm)
        lines.append(f"\\def\\SizeWorst{name}{{{'--' if w is None else f'{w:+.3f}'}}}")
        for size, _ in SIZES:
            tag = tag_map[size]
            lines.append(f"\\def\\SizeEff{name}{tag}{{{ratio('news2026_val_clean', size, arm)}}}")
            r = res["sizes"][size]["news"]
            if r and arm in r:
                lines.append(f"\\def\\SizeGain{name}{tag}{{{r['base']['news2026_val_clean'] - r[arm]['news2026_val_clean']:.3f}}}")
    for key, name, arm in (("news2026_val", "NewsAll", "mors"), ("news2026_val_clean", "NewsClean", "mors"),
                           ("wikipedia_val", "Wiki", "mors"), ("popqa", "PopQA", "docs")):
        for size, _ in SIZES:
            tag = tag_map[size]
            a_use = arm if (key == "popqa" or arm in (res["sizes"][size]["news"] or {})) else "docs"
            lines.append(f"\\def\\SizeEff{name}{tag}{{{ratio(key, size, a_use)}}}")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ov = compute_news2026_overlaps()
    clean = TEST[ov[TEST] == 0.0]
    res = {"sizes": {}, "effective": {}}
    for size, n in SIZES:
        r = {"non_embedding_params_B": n}
        for dom in DOMAINS:
            r[dom] = score(size, dom, clean if dom == "news" else None)
        r["popqa"] = facts(size)
        res["sizes"][size] = r
    done = {dom: [(s, n) for s, n in SIZES if res["sizes"][s][dom]] for dom in DOMAINS}
    for dom, (_, ev_in) in DOMAINS.items():
        sz = done[dom]
        if len(sz) < 2:
            continue
        ns = np.array([n for _, n in sz])
        for key in (ev_in, ev_in + "_clean") if dom == "news" else (ev_in,):
            base = np.array([res["sizes"][s][dom]["base"][key] for s, _ in sz])
            res["effective"][key] = {s: {arm: effective_size(base, ns, res["sizes"][s][dom][arm][key])
                                         for arm in res["sizes"][s][dom] if arm != "diag"
                                         and isinstance(res["sizes"][s][dom][arm], dict) and key in res["sizes"][s][dom][arm] and arm != "base"} for s, _ in sz}
    sz = [(s, n) for s, n in SIZES if res["sizes"][s]["popqa"]]
    if len(sz) >= 2:
        ns = np.array([n for _, n in sz])
        err = np.array([1 - res["sizes"][s]["popqa"]["base"] for s, _ in sz])
        res["effective"]["popqa"] = {
            s: ({"docs": effective_size(err, ns, 1 - res["sizes"][s]["popqa"]["docs"])}
                if "docs" in res["sizes"][s]["popqa"] else {})
            for s, _ in sz
        }
    json.dump(res, open(os.path.join(ROOT, "analysis", "size_scaling.json"), "w"), indent=1)
    figure(res, os.path.join(ROOT, "paper", "figs", "size_scaling.pdf"))
    tex(res, os.path.join(ROOT, "paper", "size_tables.tex"))
    for size, _ in SIZES:
        r = res["sizes"][size]
        for dom, (_, ev_in) in DOMAINS.items():
            if r[dom]:
                for key in (ev_in, ev_in + "_clean") if dom == "news" else (ev_in,):
                    print(size, key, {a: round(v[key], 3) for a, v in r[dom].items() if a != "diag" and isinstance(v, dict) and key in v})
                for off in OFF:
                    print(size, dom, off, {a: round(v[off], 3) for a, v in r[dom].items() if a != "diag" and isinstance(v, dict) and off in v})
        if r["popqa"]:
            print(size, "popqa", {k: round(v, 4) for k, v in r["popqa"].items() if isinstance(v, float)})
    print(json.dumps(res["effective"], indent=1))


if __name__ == "__main__":
    main()
