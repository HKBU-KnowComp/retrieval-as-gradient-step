"""Paper table and figure for retrieval as a gradient step (Qwen3-1.7B-Base, 20M-token Wikipedia store).

Reads analysis/grad_memory_summary.json and analysis/layer_cpt_summary.json and writes
paper/gradmem_tables.tex (\\TabGradMemBody) and paper/figs/gradmem_depth.pdf.

    python analysis/gradmem_tables.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALS = ("wikipedia_val", "fineweb_val", "code_val")
N_LAYERS = 28
O_LAYERS = (2, 9, 16, 23, 27)


def cell(r, base):
    if not r or r["diff"] != r["diff"]:
        return "--"
    return f"{base + r['diff']:.3f}"


def memory_row(g, layer, var="soft0.3"):
    for k in ("multi o3", "multi o2327"):
        r = g.get(k, {}).get(f"{layer}o:{var}")
        if r:
            return r
    return None


def table(g):
    ref = g["references"]
    o3 = g.get("multi o3", {})
    pl = g["plain"]
    rows = [
        ("Final layer", None),
        ("kNN-LM (one-hot, probs)", ref.get("kNN-LM (final layer)")),
        ("One-hot, in logits", ref.get("one-hot kNN (logits)")),
        (r"Gradient $e_y-p$, logits", ref.get("residual kNN (logits)")),
        ("Gradient, output emb.", ref.get("residual + spread kNN")),
        (r"Gradient memory at \textit{o\_proj} (ours)", None),
    ]
    rows += [(f"Layer {l}", memory_row(g, l)) for l in O_LAYERS if memory_row(g, l)]
    rows += [
        ("Layers 2, 9, and 16", o3.get("all:soft0.3")),
        ("Global steps", None),
        ("1 full-batch step, L9", o3.get("9o:dense")),
        ("1 full-batch step, L2/9/16", o3.get("all:dense")),
        (r"CPT of L9 \textit{o\_proj} only", ref.get("single-layer CPT (L9 o_proj, lr 3e-4)")),
        ("CPT of all weights", ref.get("full CPT (all weights)")),
        (r"Online mixture with \method{}", None),
        ("Base + 16 passages", ref.get("16 documents in context (MoRS)")),
        ("Base + memory", o3.get("MoRS(plain, memory)")),
        ("Base + 16 passages + GM", o3.get("MoRS(plain, docs, memory)")),
    ]
    lines = [
        "Base Qwen3-1.7B & " + " & ".join(f"{pl[e]:.3f}" for e in EVALS) + r"\\",
        r"\midrule",
    ]
    for label, r in rows:
        if r is None:
            lines.append(r"\multicolumn{4}{@{}l}{\emph{" + label + r"}}\\")
        else:
            lines.append(r"\quad " + label + " & " + " & ".join(cell(r.get(e), pl[e]) for e in EVALS) + r"\\")
    return "\n".join(lines)


def figure(g, lc, path):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
                         "font.size": 8.0, "axes.titlesize": 8.8, "axes.labelsize": 8.0,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    full_g = g["references"]["full CPT (all weights)"]
    full_l = lc["full_cpt"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35), dpi=300)
    for ax, e, title in ((axes[0], "wikipedia_val", "(a) Wikipedia (store domain)"),
                         (axes[1], "fineweb_val", "(b) FineWeb (other domain)")):
        ax.grid(True, ls=":", lw=0.5, color="#cccccc", zorder=0)
        mem = [(l, memory_row(g, l)) for l in O_LAYERS]
        mem = [(l, r[e]["diff"]) for l, r in mem if r]
        for kind, lr, mk, lab in (("o", 3e-4, "s", "CPT of one o_proj"), ("down", 3e-4, "^", "CPT of one down_proj")):
            pts = sorted((r["layer"], r[f"d_{e}"]) for r in lc["rows"]
                         if r["matrix"] == kind and r["lr"] == lr and r["layer"] != "all")
            ax.plot([p[0] for p in pts], [(-p[1] / abs(full_l[e]) if e == "wikipedia_val" else p[1]) for p in pts],
                    mk + "--", color="#8C8C8C", mec="black", mew=0.4, ms=4.2, lw=1.1, label=lab, zorder=2)
        ax.plot([p[0] for p in mem], [(-p[1] / abs(full_g[e]["diff"]) if e == "wikipedia_val" else p[1]) for p in mem],
                "o-", color="#003F5B", mec="black", mew=0.4, ms=5.0, lw=1.6, label="Gradient memory", zorder=3)
        knn = g["references"]["kNN-LM (final layer)"][e]["diff"]
        ax.plot([N_LAYERS], [-knn / abs(full_g[e]["diff"]) if e == "wikipedia_val" else knn],
                "*", color="#FFA601", mec="black", mew=0.5, ms=9.5, label="kNN-LM (output)", zorder=4)
        if e == "wikipedia_val":
            ax.set_ylabel("Share of full-CPT gain")
            ax.set_ylim(-0.02, 0.78)
            ax.set_yticks([0, 0.25, 0.5, 0.75])
            ax.set_yticklabels(["0", "25%", "50%", "75%"])
        else:
            ax.set_ylabel(r"$\Delta$NLL (nats)")
            ax.axhline(full_g[e]["diff"], color="#404040", lw=0.9, ls=":")
            ax.text(1, full_g[e]["diff"] * 0.93, "full CPT", fontsize=7.5, va="top", color="#404040")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("Layer")
        ax.set_xticks([0, 7, 14, 21, 28])
        ax.set_title(title, fontweight="bold", pad=5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.98), handlelength=1.8, columnspacing=1.1)
    fig.subplots_adjust(wspace=0.28, left=0.09, right=0.98, top=0.84, bottom=0.19)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def rank_table(g):
    rk = g.get("multi 9o_rank", {})
    ve = g.get("val_energy", {}).get("9o_rank", {}).get("9o", {})
    pl = g["plain"]
    rows = [
        ("Full (2048, int8)", "100\\%", "2,564", rk.get("9o:soft0.3")),
        ("Top-512 (fp16)", f"{100 * ve.get('512', 0):.0f}\\%", "1,536", rk.get("9o:soft0.3_r512")),
        ("Top-128 (fp16)", f"{100 * ve.get('128', 0):.0f}\\%", "768", rk.get("9o:soft0.3_r128")),
        ("Top-32 (fp16)", f"{100 * ve.get('32', 0):.0f}\\%", "576", rk.get("9o:soft0.3_r32")),
    ]
    lines = [
        "Base Qwen3-1.7B & -- & -- & " + " & ".join(f"{pl[e]:.3f}" for e in EVALS) + r"\\",
        r"\midrule",
    ]
    lines += [
        f"{lab} & {en} & {b} & " + " & ".join(cell(r.get(e), pl[e]) for e in EVALS) + r"\\"
        for lab, en, b, r in rows if r
    ]
    return "\n".join(lines)


def code_table(gc):
    ref = gc["references"]
    o3 = gc.get("multi o3", {})
    c9 = gc.get("multi 9o_cos", {})
    pl = gc["plain"]
    code_evals = ("code_val", "wikipedia_val", "fineweb_val")
    rows = [
        ("Final layer", None),
        ("kNN-LM (one-hot, probs)", ref.get("kNN-LM (final layer)")),
        (r"Gradient $e_y-p$, logits", ref.get("residual kNN (logits)")),
        (r"Gradient memory at \textit{o\_proj}", None),
        ("Layer 2 (centered keys)", o3.get("2o:soft0.3")),
        ("Layer 9 (centered keys)", o3.get("9o:soft0.3")),
        ("Layer 9 (unit-norm keys)", c9.get("9o:soft0.3")),
        ("Layer 16 (centered keys)", o3.get("16o:soft0.3")),
        ("Global steps", None),
        ("1 full-batch step, L9", o3.get("9o:dense")),
        ("1 full-batch step, L2/9/16", o3.get("all:dense")),
        ("CPT of all weights", ref.get("full CPT (all weights)")),
        (r"Online mixture with \method{}", None),
        ("Base + 16 passages", ref.get("16 documents in context (MoRS)")),
        ("Base + 1 step (L2/9/16)", o3.get("MoRS(plain, memory)")),
        ("Base + 16 passages + 1 step", o3.get("MoRS(plain, docs, memory)")),
    ]
    lines = [
        "Base Qwen3-1.7B & " + " & ".join(f"{pl[e]:.3f}" for e in code_evals) + r"\\",
        r"\midrule",
    ]
    for label, r in rows:
        if r is None:
            lines.append(r"\multicolumn{4}{@{}l}{\emph{" + label + r"}}\\")
        else:
            lines.append(r"\quad " + label + " & " + " & ".join(cell(r.get(e), pl[e]) for e in code_evals) + r"\\")
    return "\n".join(lines)


def gpt_table(gr):
    lay = gr["layers"]
    ref = gr["references"]
    pl = gr["plain"]
    rows = [
        (r"Gradient memory at \textit{o\_proj} (local, unit-norm keys)", None),
        ("layer 2 (8\\% depth)", lay.get("2o:soft0.3")),
        ("layer 8 (33\\% depth)", lay.get("8o:soft0.3")),
        ("layer 14 (58\\% depth)", lay.get("14o:soft0.3")),
        ("layer 20 (83\\% depth)", lay.get("20o:soft0.3")),
        ("layer 23 (96\\% depth, final block)", lay.get("23o:soft0.3")),
        ("layers 20 and 23", lay.get("b_all:soft0.3")),
        ("Global one-step updates (same layers)", None),
        ("one full-batch step, layer 2", lay.get("2o:dense")),
        ("one full-batch step, layer 8", lay.get("8o:dense")),
        ("one full-batch step, layer 14", lay.get("14o:dense")),
        ("one full-batch step, layer 20", lay.get("20o:dense")),
        ("one full-batch step, layer 23", lay.get("23o:dense")),
        (r"Baselines and \method{} on the same 20M store", None),
        (r"\method{} (base + layer 20 memory)", lay.get("MoRS(plain, 20o)")),
        (r"\method{} (base + layers 20, 23 memory)", lay.get("MoRS(plain, 20o+23o)")),
        ("kNN-LM (tuned on FineWeb)", ref.get("kNN-LM (tuned on FineWeb)")),
        ("kNN-LM (tuned on Wikipedia)", ref.get("kNN-LM (tuned on Wikipedia)")),
        ("RALM top-1", ref.get("RALM top-1")),
        (r"\method{} (kNN + 16 passages)", ref.get("MoRS (kNN + 16 docs)")),
    ]
    lines = [
        "Base model & " + " & ".join(f"{pl[e]:.3f}" for e in EVALS) + r"\\",
        r"\midrule",
    ]
    for label, r in rows:
        if r is None:
            lines.append(r"\multicolumn{4}{@{}l}{\emph{" + label + r"}}\\")
        else:
            lines.append(r"\quad " + label + " & " + " & ".join(cell(r.get(e), pl[e]) for e in EVALS) + r"\\")
    return "\n".join(lines)


def tasks_table(gt):
    base_r = gt["wikipedia"]["rows"]["none"]
    lines = [
        f"Base Qwen3-1.7B & {base_r['popqa']*100:.2f} & {base_r['knowledge_avg']*100:.2f} & "
        f"{base_r['commonsense_avg']*100:.2f} & {base_r['lambada']:.2f}\\\\",
        r"\midrule",
    ]
    for st, title in (("wikipedia", "20M Wikipedia datastore"), ("fineweb", "20M FineWeb datastore")):
        rows = gt[st]["rows"]
        if st == "fineweb":
            lines.append(r"\addlinespace[2pt]\multicolumn{5}{@{}l}{\emph{" + title + r"}}\\")
        else:
            lines.append(r"\multicolumn{5}{@{}l}{\emph{" + title + r"}}\\")
        specs = [
            ("kNN-LM (output)", "knn_fixed"),
            ("RALM top-1 (1 passage)", "ralm_top1"),
            (r"\method{} (kNN + 16 passages)", "bma_all"),
            (f"GM L9 ($c={gt[st]['best_soft'].split('_c')[-1]}$)", "gm_soft"),
            (f"Global 1-step L9 ($c={gt[st]['best_dense'].split('_c')[-1]}$)", "gm_dense"),
        ]
        if st == "wikipedia":
            specs.insert(4, ("GM L9 ($c=0.02$)", "gm_soft_c0.02"))
        vals = [(label, rows[key]) for label, key in specs]
        best_p = max(round(r["popqa"] * 100, 2) for _, r in vals)
        best_k = max(round(r["knowledge_avg"] * 100, 2) for _, r in vals)
        best_c = max(round(r["commonsense_avg"] * 100, 2) for _, r in vals)
        best_l = min(round(r["lambada"], 2) for _, r in vals)
        for label, r in vals:
            vp = f"{r['popqa']*100:.2f}"
            vk = f"{r['knowledge_avg']*100:.2f}"
            vc = f"{r['commonsense_avg']*100:.2f}"
            vl = f"{r['lambada']:.2f}"
            if round(r["popqa"] * 100, 2) == best_p:
                vp = f"\\textbf{{{vp}}}"
            if round(r["knowledge_avg"] * 100, 2) == best_k:
                vk = f"\\textbf{{{vk}}}"
            if round(r["commonsense_avg"] * 100, 2) == best_c:
                vc = f"\\textbf{{{vc}}}"
            if round(r["lambada"], 2) == best_l:
                vl = f"\\textbf{{{vl}}}"
            lines.append(f"\\quad {label} & {vp} & {vk} & {vc} & {vl}\\\\")
    return "\n".join(lines)


def main():
    g = json.load(open(os.path.join(ROOT, "analysis", "grad_memory_summary.json")))
    lc = json.load(open(os.path.join(ROOT, "analysis", "layer_cpt_summary.json")))
    cp = os.path.join(ROOT, "analysis", "grad_memory_summary_code20M.json")
    gc = json.load(open(cp)) if os.path.exists(cp) else None
    rp = os.path.join(ROOT, "analysis", "grad_memory_summary_r300M.json")
    gr = json.load(open(rp)) if os.path.exists(rp) else None
    tp = os.path.join(ROOT, "analysis", "grad_memory_summary_tasks.json")
    gt = json.load(open(tp)) if os.path.exists(tp) else None
    with open(os.path.join(ROOT, "paper", "gradmem_tables.tex"), "w") as f:
        f.write("% generated by analysis/gradmem_tables.py\n")
        f.write("\\def\\TabGradMemBody{%\n" + table(g) + "\n}\n")
        f.write("\\def\\TabGradMemRankBody{%\n" + rank_table(g) + "\n}\n")
        if gc:
            f.write("\\def\\TabGradMemCodeBody{%\n" + code_table(gc) + "\n}\n")
            f.write("\\def\\GmPlainCode{%.3f}\n" % gc["plain"]["code_val"])
        if gr:
            f.write("\\def\\TabGradMemGptBody{%\n" + gpt_table(gr) + "\n}\n")
            f.write("\\def\\GmPlainGptWiki{%.3f}\n" % gr["plain"]["wikipedia_val"])
        if gt:
            f.write("\\def\\TabGradMemTasksBody{%\n" + tasks_table(gt) + "\n}\n")
        f.write("\\def\\GmPlainWiki{%.3f}\n" % g["plain"]["wikipedia_val"])
    figure(g, lc, os.path.join(ROOT, "paper", "figs", "gradmem_depth.pdf"))


if __name__ == "__main__":
    main()
