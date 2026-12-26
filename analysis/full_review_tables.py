"""Generate LaTeX tables and macros for the full-review experiments:
  1. News-2026 CPT / LoRA LR sweep, 50% FineWeb replay, and 3-seed variance
  2. News-2026 thorough TTT-NN sweep (layer-9, LoRA-16, full-weights x SGD/AdamW x steps)
  3. Post-cutoff News-2026 official Event QA (10-way forced choice + 3-shot EM/F1)
  4. 1M -> 100M-token GM + MoRS scaling (exact Wiki NLL + measured FAISS IVF-PQ64 storage & latency)
  5. Cross-domain step-size c transfer (standalone 5L GM vs inside MoRS vs multi-c MoRS)

    python analysis/full_review_tables.py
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

RUN = os.path.join(ROOT, "runs", "qwen3_1.7B_base")
PERM = np.random.default_rng(0).permutation(512)
TUNE, TEST = np.sort(PERM[:256]), np.sort(PERM[256:])


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def fmt(v, bold=False, d=3):
    if v is None:
        return "--"
    s = f"{v:.{d}f}"
    return f"\\textbf{{{s}}}" if bold else s


def fmt_d(v, d=3):
    if v is None:
        return "--"
    return f"${v:+.{d}f}$"


def build_cpt_replay_section():
    """Collect News-2026 CPT/LoRA LR sweep, 50% FineWeb replay, and 3-seed variance."""
    files = {
        "full_3e-6": "cpt_full_lr3e-6_news2026_lps.npz",
        "full_1e-5": "cpt_full_lr1e-5_news2026_lps.npz",
        "full_3e-5_s0": "cpt_full_lr3e-5_news2026_lps.npz",
        "full_3e-5_s1": "cpt_full_lr3e-5_s1_news2026_lps.npz",
        "full_3e-5_s2": "cpt_full_lr3e-5_s2_news2026_lps.npz",
        "full_3e-5_rep50": "cpt_full_lr3e-5_replay50_news2026_lps.npz",
        "full_1e-4": "cpt_full_lr1e-4_news2026_lps.npz",
        "full_3e-5_ep3": "cpt_full_lr3e-5_ep3_news2026_lps.npz",
        "full_3e-5_ep3_rep50": "cpt_full_lr3e-5_replay50_ep3_news2026_lps.npz",
        "lora_1e-4_s0": "cpt_lora_r16_lr1e-4_news2026_lps.npz",
        "lora_1e-4_s1": "cpt_lora_r16_lr1e-4_s1_news2026_lps.npz",
        "lora_1e-4_s2": "cpt_lora_r16_lr1e-4_s2_news2026_lps.npz",
        "lora_3e-4": "cpt_lora_r16_lr3e-4_news2026_lps.npz",
        "lora_1e-4_rep50": "cpt_lora_r16_replay50_news2026_lps.npz",
    }
    ov = compute_news2026_overlaps()
    clean = TEST[ov[TEST] == 0.0]

    def load_lps(fn):
        p = os.path.join(RUN, fn)
        if not os.path.exists(p):
            return None
        z = np.load(p)
        def get(ev, suffix):
            k = f"{ev}__{suffix}"
            return z[k][:, 63:] if z[k].shape[1] == 256 else z[k]
        return (
            float(wnll(get("news2026_val", "final"), TEST).mean()),
            float(wnll(get("news2026_val", "final"), clean).mean()),
            float(wnll(get("fineweb_val", "final"), TEST).mean()),
            float(wnll(get("code_val", "final"), TEST).mean()),
        )

    data = {k: load_lps(fn) for k, fn in files.items()}
    z_ref_p = os.path.join(RUN, "grad_memory_news2026_depth.npz")
    if not os.path.exists(z_ref_p):
        return [], {}
    zr = np.load(z_ref_p)
    b_all = float(wnll(zr["news2026_val__plain"][:, 63:], TEST).mean())
    b_cl = float(wnll(zr["news2026_val__plain"][:, 63:], clean).mean())
    b_fw = float(wnll(zr["fineweb_val__plain"][:, 63:], TEST).mean())
    b_cd = float(wnll(zr["code_val__plain"][:, 63:], TEST).mean())

    specs = [
        ("Base Qwen3-1.7B", (b_all, b_cl, b_fw, b_cd)),
        ("Full CPT (lr $3\\times 10^{-6}$)", data["full_3e-6"]),
        ("Full CPT (lr $1\\times 10^{-5}$)", data["full_1e-5"]),
        ("Full CPT (lr $3\\times 10^{-5}$, seed 0)", data["full_3e-5_s0"]),
        ("Full CPT (lr $3\\times 10^{-5}$) + 50\\% FW replay", data["full_3e-5_rep50"]),
        ("Full CPT (lr $1\\times 10^{-4}$)", data["full_1e-4"]),
        ("Full CPT (lr $3\\times 10^{-5}$, 3 epochs)", data["full_3e-5_ep3"]),
        ("Full CPT (3 epochs) + 50\\% FW replay", data["full_3e-5_ep3_rep50"]),
        ("LoRA $r{=}16$ (lr $1\\times 10^{-4}$, seed 0)", data["lora_1e-4_s0"]),
        ("LoRA $r{=}16$ (lr $3\\times 10^{-4}$)", data["lora_3e-4"]),
        ("LoRA $r{=}16$ (lr $1\\times 10^{-4}$) + 50\\% FW replay", data["lora_1e-4_rep50"]),
    ]
    rows = []
    macros = {}
    for lbl, v in specs:
        if v is None:
            continue
        rows.append(f"{lbl} & {fmt(v[0])} & {fmt(v[1])} & {fmt(v[2])} & {fmt(v[3])} \\\\")
        if "Base" in lbl:
            rows.append(r"\midrule")

    full_seeds = [data[f"full_3e-5_s{s}"] for s in (0, 1, 2) if data[f"full_3e-5_s{s}"]]
    lora_seeds = [data[f"lora_1e-4_s{s}"] for s in (0, 1, 2) if data[f"lora_1e-4_s{s}"]]
    if len(full_seeds) >= 2 or len(lora_seeds) >= 2:
        rows.append(r"\midrule")
    for tag, mkey, arr in [("Full CPT (lr $3\\times 10^{-5}$, 3-seed mean)", "FullCptSeed", full_seeds),
                           ("LoRA $r{=}16$ (lr $1\\times 10^{-4}$, 3-seed mean)", "LoraSeed", lora_seeds)]:
        if len(arr) >= 2:
            a = np.array(arr)
            mu, sd = a.mean(0), a.std(0, ddof=1)
            rows.append(
                f"{tag} & {mu[0]:.3f} & {mu[1]:.3f} & {mu[2]:.3f} & {mu[3]:.3f} \\\\"
            )
            rows.append(
                f"\\quad Standard deviation & {sd[0]:.3f} & {sd[1]:.3f} & {sd[2]:.3f} & {sd[3]:.3f} \\\\"
            )
            macros[f"{mkey}AllMean"] = f"{mu[0]:.3f}"
            macros[f"{mkey}CleanMean"] = f"{mu[1]:.3f}"
            macros[f"{mkey}CleanSd"] = f"{sd[1]:.3f}"
            macros[f"{mkey}FwMean"] = f"{mu[2]:.3f}"
            macros[f"{mkey}CodeMean"] = f"{mu[3]:.3f}"

    if data["full_3e-5_rep50"]:
        v = data["full_3e-5_rep50"]
        macros["FullCptRepAll"] = f"{v[0]:.3f}"
        macros["FullCptRepClean"] = f"{v[1]:.3f}"
        macros["FullCptRepFw"] = f"{v[2]:.3f}"
        macros["FullCptRepCode"] = f"{v[3]:.3f}"
        macros["FullCptRepCodeDiff"] = f"{v[3] - b_cd:+.3f}"
        macros["FullCptRepFwDiff"] = f"{v[2] - b_fw:+.3f}"
    for key, mk in [("full_1e-4", "FullCptHiLr"), ("full_3e-5_ep3", "FullCptEpThree"),
                    ("full_3e-5_ep3_rep50", "FullCptEpThreeRep")]:
        if data[key]:
            v = data[key]
            macros[f"{mk}Clean"] = f"{v[1]:.3f}"
            macros[f"{mk}FwDiff"] = f"{v[2] - b_fw:+.3f}"
            macros[f"{mk}CodeDiff"] = f"{v[3] - b_cd:+.3f}"
    if data["lora_1e-4_rep50"]:
        v = data["lora_1e-4_rep50"]
        macros["LoraRepAll"] = f"{v[0]:.3f}"
        macros["LoraRepClean"] = f"{v[1]:.3f}"
        macros["LoraRepFw"] = f"{v[2]:.3f}"
        macros["LoraRepCode"] = f"{v[3]:.3f}"
    return rows, macros


def build_ttt_section():
    """Collect thorough News-2026 TTT-NN sweep results."""
    tdir = os.path.join(RUN, "tttnn_sweep")
    rows = []
    macros = {}
    best_overall = None
    for scope, slabel in [("layer9", "L9 \\textit{o\\_proj}"), ("lora16", "LoRA $r{=}16$ (all)"), ("full", "Full weights")]:
        d = _load(os.path.join(tdir, f"{scope}.json"))
        if not d:
            continue
        base = d["base"]
        if not rows:
            rows.append(
                f"Base Qwen3-1.7B & -- & -- & -- & -- & {fmt(base['news2026_val'])} & "
                f"{fmt(base['clean'])} & {fmt(base['fineweb_val'])} & {fmt(base['code_val'])} \\\\"
            )
            rows.append(r"\midrule")
        for key, rec in d["results"].items():
            opt = rec["opt"].upper() if rec["opt"] == "sgd" else "AdamW"
            st = rec["steps"]
            lr = f"{rec['lr']:.0e}".replace("e-0", "e-").replace("e+0", "e+")
            n_all = rec["news2026_val"]["nll"]
            n_cl = rec["news2026_val"]["clean_nll"]
            fw = rec["fineweb_val"]["nll"]
            cd = rec["code_val"]["nll"]
            ms = rec["news2026_val"]["ms"]
            rows.append(
                f"{slabel} & {opt} & {st} & {lr} & {ms:,.0f} & "
                f"{fmt(n_all)} & {fmt(n_cl)} & {fmt(fw)} & {fmt(cd)} \\\\"
            )
            if best_overall is None or n_cl < best_overall["news_clean"]:
                best_overall = {
                    "scope": scope, "opt": opt, "steps": st, "lr": lr,
                    "news_all": n_all, "news_clean": n_cl, "fineweb": fw, "code": cd, "ms": ms,
                }
    if best_overall:
        macros["BestTttAll"] = f"{best_overall['news_all']:.3f}"
        macros["BestTttClean"] = f"{best_overall['news_clean']:.3f}"
        macros["BestTttFw"] = f"{best_overall['fineweb']:.3f}"
        macros["BestTttCode"] = f"{best_overall['code']:.3f}"
        macros["BestTttMs"] = f"{best_overall['ms']:.0f}"
        macros["BestTttScope"] = best_overall["scope"]
    return rows, macros


def build_newsqa_section():
    """Aggregate News-2026 official Event QA arms."""
    qdir = os.path.join(RUN, "news_qa")
    rep = _load(os.path.join(qdir, "report.json"))
    if os.path.isdir(qdir):
        # Refresh report.json from all arm_*.npz files currently on disk
        from npscale.news_qa import report_main
        try:
            report_main(None)
            rep = _load(os.path.join(qdir, "report.json"))
        except Exception:
            pass
    if not rep:
        return [], {}
    order = [
        ("base", "Base Qwen3-1.7B"),
        ("full_cpt", "Full CPT (lr $3\\times 10^{-5}$)"),
        ("full_cpt_replay50", "Full CPT + 50\\% FW replay"),
        ("lora_cpt", "LoRA $r{=}16$ CPT"),
        ("lora_cpt_replay50", "LoRA $r{=}16$ + 50\\% FW replay"),
        ("gm_l9", "GM L9 ($\\tau{=}0.7$)"),
        ("gm_5l", "GM 5L ($\\tau{=}0.7$)"),
        ("mors_gm5", "\\method{} (base + GM 5L)"),
        ("top1_ralm", "Top-1 RALM"),
        ("concat4_rag", "Concat-4 RAG"),
        ("concat8_rag", "Concat-8 RAG"),
        ("replug_16", "REPLUG (16 passages)"),
        ("mors_docs16", "\\method{} (base + 16 passages)"),
        ("mors_concat8", "\\method{} (base + concat-8)"),
        ("mors_docs16_gm5", "\\method{} (base + 16 passages + GM 5L)"),
        ("mors_concat8_gm5", "\\method{} (base + concat-8 + GM 5L)"),
    ]
    arms = rep["arms"]
    hard = _load(os.path.join(RUN, "news_qa_hard", "report.json"))
    hard_arms = hard.get("arms", {}) if hard else {}
    cols = {
        "all": lambda k: arms[k]["acc_all"],
        "in": lambda k: arms[k]["acc_in"],
        "out": lambda k: arms[k]["acc_out"],
        "hard": lambda k: hard_arms[k]["acc_all"] if k in hard_arms else None,
        "em": lambda k: arms[k].get("em_all"),
        "f1": lambda k: arms[k].get("f1_all"),
    }
    best = {c: max((f(k) for k, _ in order if k in arms and f(k) is not None), default=0.0)
            for c, f in cols.items()}
    rows = []
    macros = {"NewsQaN": str(rep["n_total"]), "NewsQaNIn": str(rep["n_in_store"])}

    def _alpha(s):
        for d, w in [("16", "Sixteen"), ("50", "Fifty"), ("1", "One"), ("4", "Four"), ("5", "Five"), ("8", "Eight"), ("9", "Nine")]:
            s = s.replace(d, w)
        return s

    for k, lbl in order:
        if k not in arms:
            continue
        cells = []
        for c, f in cols.items():
            v = f(k)
            cells.append("--" if v is None else fmt(100 * v, abs(v - best[c]) < 1e-9, d=1))
        rows.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        if k == "base":
            rows.append(r"\midrule")
        mk = "".join(_alpha(w).capitalize() if not w.isdigit() else _alpha(w) for w in k.split("_"))
        r = arms[k]
        macros[f"NewsQa{mk}All"] = f"{100 * r['acc_all']:.1f}"
        macros[f"NewsQa{mk}In"] = f"{100 * r['acc_in']:.1f}"
        macros[f"NewsQa{mk}Out"] = f"{100 * r['acc_out']:.1f}"
        macros[f"NewsQa{mk}Mean"] = f"{100 * r['acc_mean_all']:.1f}"
        if k in hard_arms:
            macros[f"NewsQa{mk}Hard"] = f"{100 * hard_arms[k]['acc_all']:.1f}"
            macros[f"NewsQa{mk}HardMean"] = f"{100 * hard_arms[k]['acc_mean_all']:.1f}"
        if "em_all" in r:
            macros[f"NewsQa{mk}Em"] = f"{100 * r['em_all']:.1f}"
            macros[f"NewsQa{mk}Fone"] = f"{100 * r['f1_all']:.1f}"
        for split, key in [("", "acc_diff_all"), ("In", "acc_diff_in"), ("Out", "acc_diff_out")]:
            d = r.get(key)
            if d:
                macros[f"NewsQa{mk}Diff{split}"] = f"{100 * d['diff']:+.1f}"
                macros[f"NewsQa{mk}Diff{split}Ci"] = f"[{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
    return rows, macros


def build_scale_100m_section():
    """Combine exact 100M Wikipedia GM+MoRS NLL with real measured 1M->100M FAISS IVF-PQ64 storage & latency."""
    ann = _load(os.path.join(RUN, "gm_100m_ann_bench.json"))
    rows = []
    macros = {}
    if ann:
        for s_str in ["1000000", "5000000", "20000000", "50000000", "100000000"]:
            if s_str not in ann["scales"]:
                continue
            r = ann["scales"][s_str]
            sm = int(s_str) // 1_000_000
            p8 = r["per_nprobe"]["8"]
            p32 = r["per_nprobe"]["32"]
            rows.append(
                f"{sm}M & {r['total_gb']:.2f} & {r['total_5L_gb']:.1f} & "
                f"{p8['search_ms_per_tok']:.2f} & {p32['search_ms_per_tok']:.2f} & "
                f"{p32['gather_1bit_ms_per_tok']:.2f} & {p32['total_ms_per_tok']:.2f} \\\\"
            )
            if sm == 100:
                macros["ScaleHundredOneLGB"] = f"{r['total_gb']:.1f}"
                macros["ScaleHundredFiveLGB"] = f"{r['total_5L_gb']:.0f}"
                macros["ScaleHundredSearchMs"] = f"{p32['search_ms_per_tok']:.2f}"
                macros["ScaleHundredTotalMs"] = f"{p32['total_ms_per_tok']:.2f}"

    # Exact 100M Wikipedia L9 GM + 16-doc MoRS
    zgm100_p = os.path.join(RUN, "grad_memory_wiki100M_9o.npz")
    zd100_p = os.path.join(RUN, "domain_s100M_lps.npz")
    if os.path.exists(zgm100_p) and os.path.exists(zd100_p):
        zgm100 = np.load(zgm100_p)
        zd100 = np.load(zd100_p)
        cs = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
        c_best = min(cs, key=lambda c: float(wnll(zgm100[f"wikipedia_val__wiki100M__9o:soft0.3_c{c}"][:, 63:], TUNE).mean()))
        for ev, tag in [("wikipedia_val", "Wiki"), ("fineweb_val", "Fw")]:
            base = zgm100[f"{ev}__plain"][:, 63:]
            gm = zgm100[f"{ev}__wiki100M__9o:soft0.3_c{c_best}"][:, 63:]
            docs = list(zd100[f"{ev}__wiki100M__docs"][:, :, 63:])
            mors_d = fixed_share_logprobs([base] + docs, 0.01, group_prior(len(docs), 0, 0.5, 0.5, 0.0))
            mors_f = fixed_share_logprobs([base] + docs + [gm], 0.01, group_prior(len(docs), 1, 1 / 3, 1 / 3, 1 / 3))
            b, g, d, f_ = [float(wnll(x, TEST).mean()) for x in (base, gm, mors_d, mors_f)]
            macros[f"WikiHundred{tag}Base"] = f"{b:.3f}"
            macros[f"WikiHundred{tag}Gm"] = f"{g:.3f}"
            macros[f"WikiHundred{tag}GmDiff"] = f"{g - b:+.3f}"
            macros[f"WikiHundred{tag}Docs"] = f"{d:.3f}"
            macros[f"WikiHundred{tag}Mors"] = f"{f_:.3f}"
            macros[f"WikiHundred{tag}MorsDiff"] = f"{f_ - b:+.3f}"
    return rows, macros


def build_cross_domain_c_section():
    """Quantify cross-domain step-size c transfer: standalone 5L GM vs inside MoRS vs zero-tuning multi-c MoRS."""
    zg_n_p = os.path.join(RUN, "grad_memory_news2026_depth.npz")
    zg_w_p = os.path.join(RUN, "gm_size_wiki.npz")
    zd_n_p = os.path.join(RUN, "news2026_s20M_lps.npz")
    zd_w_p = os.path.join(RUN, "docs_size_wiki_lps.npz")
    if not all(os.path.exists(p) for p in (zg_n_p, zg_w_p, zd_n_p, zd_w_p)):
        return [], {}
    zg_n, zg_w = np.load(zg_n_p), np.load(zg_w_p)
    zd_n, zd_w = np.load(zd_n_p), np.load(zd_w_p)
    ov = compute_news2026_overlaps()
    clean = TEST[ov[TEST] == 0.0]

    def eval_dom(zg, zd, store, ev, rows_eval):
        base = zg[f"{ev}__plain"][:, 63:]
        docs = list(zd[f"{ev}__{store}__docs"][:, :, 63:])
        b = float(wnll(base, rows_eval).mean())
        res = {}
        for c in (0.02, 0.05, 0.10):
            gm = zg[f"{ev}__{store}__all:soft0.3_c{c}"][:, 63:]
            mors = fixed_share_logprobs([base] + docs + [gm], 0.01, group_prior(len(docs), 1, 1 / 3, 1 / 3, 1 / 3))
            res[c] = (float(wnll(gm, rows_eval).mean()) - b, float(wnll(mors, rows_eval).mean()) - b)
        gms = [zg[f"{ev}__{store}__all:soft0.3_c{c}"][:, 63:] for c in (0.02, 0.05, 0.10)]
        mm = fixed_share_logprobs([base] + docs + gms, 0.01, group_prior(len(docs), len(gms), 1 / 3, 1 / 3, 1 / 3))
        res["multi"] = float(wnll(mm, rows_eval).mean()) - b
        return res

    rn_all = eval_dom(zg_n, zd_n, "news2026_20M", "news2026_val", TEST)
    rn_cl = eval_dom(zg_n, zd_n, "news2026_20M", "news2026_val", clean)
    rw = eval_dom(zg_w, zd_w, "wiki20M", "wikipedia_val", TEST)
    rows = []
    for c, note in [(0.02, "Wiki"), (0.05, "News"), (0.10, "high")]:
        rows.append(
            f"$c={c:.2f}$ ({note}) & {fmt_d(rn_cl[c][0])} & {fmt_d(rn_cl[c][1])} & "
            f"{fmt_d(rw[c][0])} & {fmt_d(rw[c][1])} \\\\"
        )
    rows.append(r"\midrule")
    rows.append(
        f"Multi-$c$ \\method{{}}, no tuning & -- & "
        f"\\textbf{{{fmt_d(rn_cl['multi'])}}} & -- & \\textbf{{{fmt_d(rw['multi'])}}} \\\\"
    )
    macros = {
        "CTransWikiAloneAtNewsC": f"{rw[0.05][0]:+.3f}",
        "CTransWikiAloneAtWikiC": f"{rw[0.02][0]:+.3f}",
        "CTransWikiMorsAtNewsC": f"{rw[0.05][1]:+.3f}",
        "CTransWikiMorsAtWikiC": f"{rw[0.02][1]:+.3f}",
        "CTransWikiAloneAtHighC": f"{rw[0.10][0]:+.3f}",
        "CTransWikiMorsAtHighC": f"{rw[0.10][1]:+.3f}",
        "CTransMultiNewsClean": f"{rn_cl['multi']:+.3f}",
        "CTransMultiWiki": f"{rw['multi']:+.3f}",
    }
    return rows, macros


def main():
    lines = ["% generated by analysis/full_review_tables.py"]
    all_macros = {}
    for name, fn in [
        ("TabNewsCptReplayBody", build_cpt_replay_section),
        ("TabNewsTttSweepBody", build_ttt_section),
        ("TabNewsQaBody", build_newsqa_section),
        ("TabScaleHundredMBody", build_scale_100m_section),
        ("TabCrossDomainCBody", build_cross_domain_c_section),
    ]:
        rows, macros = fn()
        lines.append(f"\\def\\{name}{{%")
        lines.extend(rows)
        lines.append("}")
        all_macros.update(macros)
        print(f"{name}: {len(rows)} rows, {len(macros)} macros")
    for k, v in sorted(all_macros.items()):
        lines.append(f"\\def\\{k}{{{v}}}")
    out_p = os.path.join(ROOT, "paper", "full_review_tables.tex")
    with open(out_p, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_p} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
