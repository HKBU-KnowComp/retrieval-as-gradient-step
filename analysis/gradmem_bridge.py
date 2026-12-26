"""Summarize and plot bridging experiments connecting Gradient Memory with MoRS & Datastore Scaling.

Reads:
  - FineWeb 20M gradient-memory runs across the GPT scaling ladder (r20M, r40M, r85M, r150M, r300M)
  - Store-size scaling runs:
      * Domain-shift regime: Qwen3-1.7B Wikipedia (0.5M, 1M, 5M, 20M)
      * In-domain regime: r85M FineWeb (5M, 20M, 100M) and r20M FineWeb (5M, 20M)
  - Existing baselines_s20M.json / baselines_s100M.json and log-prob archives for MoRS+GM integration

Writes:
  - analysis/gradmem_bridge_summary.json
  - paper/gradmem_bridge_tables.tex
  - paper/figs/gradmem_scaling.pdf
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
from npscale.clusterbma import fixed_share_logprobs  # noqa: E402
from npscale.mixvariants import group_prior  # noqa: E402
from npscale.rt_baselines import all_prior, apply_adaptive, interp  # noqa: E402
from npscale.rt_evidence import paired_ci  # noqa: E402

MAIN_RUNS = os.path.join(ROOT, "runs")
GPT_MODELS = [
    ("r20M", 18.9, 6, ["1o", "4o", "5o"]),
    ("r40M", 39.4, 8, ["2o", "6o", "7o"]),
    ("r85M", 85.1, 12, ["3o", "9o", "11o"]),
    ("r150M", 154.3, 16, ["5o", "12o", "15o"]),
    ("r300M", 302.3, 24, ["8o", "20o", "23o"]),
]
EVALS = ("fineweb_val", "wikipedia_val", "code_val")


def run_path(*parts):
    p = os.path.join(ROOT, "runs", *parts)
    return p if os.path.exists(p) else os.path.join(MAIN_RUNS, *parts)


def window_nll(lp, rows):
    lp = lp[rows].astype(np.float64)
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0.0).sum(1) / m.sum(1)


def split(n=512):
    perm = np.random.default_rng(0).permutation(n)
    return np.sort(perm[:n // 2]), np.sort(perm[n // 2:])


def eval_gm_file(npz_path, store_tag, tune_eval, tune, test):
    """Select best setting per family on tune_eval tuning half; report test CIs on all evals."""
    z = np.load(npz_path)
    evals = [e for e in EVALS if f"{e}__plain" in z.files]
    plain = {e: z[f"{e}__plain"] for e in evals}
    plain_nll = {e: float(window_nll(plain[e], test).mean()) for e in evals}
    pre = f"{tune_eval}__{store_tag}__"
    settings = [k[len(pre):] for k in z.files if k.startswith(pre)]
    fams = sorted({s.rsplit("_c", 1)[0] for s in settings})
    out = {}
    for fam in fams:
        names = [s for s in settings if s.rsplit("_c", 1)[0] == fam]
        scores = {s: window_nll(z[f"{pre}{s}"], tune).mean() for s in names}
        best = min(scores, key=scores.get)
        row = {"setting": best, "tune_gain": float(window_nll(plain[tune_eval], tune).mean() - scores[best])}
        for e in evals:
            row[e] = paired_ci(window_nll(z[f"{e}__{store_tag}__{best}"], test), window_nll(plain[e], test))
        out[fam] = row
    return z, plain, plain_nll, out


def combine_mors_with_gm(model_tag, store_size_tag, gm_lps_by_eval, tune, test):
    """Integrate a gradient-memory arm into exact MoRS (bma_all) on fineweb_val and wikipedia_val."""
    b_path = run_path(f"rt2B_{model_tag}_s0", f"baselines_{store_size_tag}.json")
    s_path = run_path(f"rt2B_{model_tag}_s0", f"sweep_{store_size_tag}.npz")
    d_path = run_path(f"rt2B_{model_tag}_s0", "knn_bma_dense_lps.npz")
    if not (os.path.exists(b_path) and os.path.exists(s_path) and os.path.exists(d_path)):
        return None
    b = json.load(open(b_path))
    mb = b["methods"]["exact"]
    tuned = mb["tuned"]
    sz = np.load(s_path)
    dz = np.load(d_path)
    w_ad = tuned["bma_all_w_adaptive"]
    ad_w = np.asarray(tuned["knn_adaptive_weights"], dtype=np.float64)
    ad_mu = np.asarray(tuned["knn_adaptive_mu"], dtype=np.float64)
    ad_sd = np.asarray(tuned["knn_adaptive_sd"], dtype=np.float64)
    temps = list(b["config"].get("temps", [0.1, 0.3, 1.0, 3.0]))
    ti_bma = temps.index(0.3) if 0.3 in temps else 0
    ti_ad = temps.index(tuned["knn_fixed"]["temp"]) if tuned["knn_fixed"]["temp"] in temps else ti_bma
    lams_bma = (0.1, 0.25, 0.5, 0.9)

    out = {}
    for ev in ("fineweb_val", "wikipedia_val"):
        if ev not in gm_lps_by_eval:
            continue
        sl = f"{ev}__fineweb"
        lm = sz[f"{sl}__lm"]
        pk = sz[f"{sl}__exact__pk"]
        feat = sz[f"{sl}__exact__feat"]
        docs_arr = dz[f"{sl}__docs"]
        docs = [docs_arr[i] for i in range(len(docs_arr))]
        kh = [interp(lm, pk[ti_bma], la) for la in lams_bma]
        adaptive = apply_adaptive(lm, pk[ti_ad], feat, (ad_w, ad_mu, ad_sd))
        gm = gm_lps_by_eval[ev]

        p_base = all_prior(len(docs), len(kh), w_ad)
        base_mors = fixed_share_logprobs([lm] + docs + kh + [adaptive], 0.01, p_base)
        if ev == "fineweb_val":
            cand = {}
            for w_gm in (0.15, 0.25, 0.5):
                p_gm = np.concatenate([p_base + np.log(1.0 - w_gm), [np.log(w_gm)]])
                mix = fixed_share_logprobs([lm] + docs + kh + [adaptive, gm], 0.01, p_gm)
                cand[w_gm] = window_nll(mix, tune).mean()
            best_w_gm = min(cand, key=cand.get)
            out["w_gm"] = best_w_gm
        w_gm = out.get("w_gm", 0.25)
        p_gm = np.concatenate([p_base + np.log(1.0 - w_gm), [np.log(w_gm)]])
        mix_gm = fixed_share_logprobs([lm] + docs + kh + [adaptive, gm], 0.01, p_gm)
        mix_plain_gm = fixed_share_logprobs([lm, gm], 0.01, group_prior(0, 1, 0.5, 0, 0.5))
        out[ev] = {
            "mors_base": paired_ci(window_nll(base_mors, test), window_nll(lm, test)),
            "mors_plus_gm": paired_ci(window_nll(mix_gm, test), window_nll(lm, test)),
            "mors_gm_minus_base": paired_ci(window_nll(mix_gm, test), window_nll(base_mors, test)),
            "mors_plain_gm": paired_ci(window_nll(mix_plain_gm, test), window_nll(lm, test)),
        }
    return out


def cell(r):
    if not r or r["diff"] != r["diff"]:
        return "--"
    lo, hi = r["ci95"]
    s = f"{r['diff']:+.3f}".replace("+0.000", "0.000").replace("-0.000", "0.000").replace("-", "$-$")
    return s + ("$^*$" if (lo > 0 or hi < 0) and abs(r["diff"]) >= 0.0005 else "")


def fit_power(xs, ys):
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    slope, intercept = np.polyfit(np.log(xs), np.log(ys), 1)
    return float(slope), float(np.exp(intercept))


def main():
    tune, test = split()
    summary = {
        "gpt_fw20M": {},
        "r85M_fw_scale": {},
        "r20M_fw_scale": {},
        "qwen_wiki_scale": {},
        "fits": {},
    }

    # 1. GPT scaling ladder on FineWeb 20M
    print("=== GPT Scaling Ladder on FineWeb 20M (test half) ===")
    for m, n_m, n_l, targets in GPT_MODELS:
        p = run_path(f"rt2B_{m}_s0", "grad_memory_fw20M.npz")
        if not os.path.exists(p):
            print(f"  [missing] {m}: {p}")
            continue
        z, plain, plain_nll, fams = eval_gm_file(p, "fineweb", "fineweb_val", tune, test)
        single_soft = {t: fams[f"{t}:soft0.3"] for t in targets if f"{t}:soft0.3" in fams}
        best_t = max(single_soft, key=lambda t: single_soft[t]["tune_gain"])
        # Use best of single-layer or 3-layer 'all' (selected on tuning half) for MoRS+GM
        all_soft = fams.get("all:soft0.3")
        best_gm_key = "all:soft0.3" if (all_soft and all_soft["tune_gain"] > single_soft[best_t]["tune_gain"]) else f"{best_t}:soft0.3"
        best_setting = fams[best_gm_key]["setting"]
        gm_lps = {e: z[f"{e}__fineweb__{best_setting}"] for e in ("fineweb_val", "wikipedia_val") if f"{e}__fineweb__{best_setting}" in z.files}
        mors_res = combine_mors_with_gm(m, "s20M", gm_lps, tune, test)

        b = json.load(open(run_path(f"rt2B_{m}_s0", "baselines_s20M.json")))
        sl_fw = b["methods"]["exact"]["slices"]["fineweb_val__fineweb"]["minus_none"]
        sl_wk = b["methods"]["exact"]["slices"]["wikipedia_val__fineweb"]["minus_none"]

        summary["gpt_fw20M"][m] = {
            "N_M": n_m,
            "n_layer": n_l,
            "plain_nll": plain_nll,
            "best_layer": best_t,
            "best_depth_frac": int(best_t[:-1]) / n_l,
            "best_gm_fam": best_gm_key,
            "layers": fams,
            "refs_fw": {k: sl_fw[k] for k in ("knn_fixed", "knn_adaptive", "ralm_top1", "bma_all")},
            "refs_wk": {k: sl_wk[k] for k in ("knn_fixed", "knn_adaptive", "ralm_top1", "bma_all")},
            "mors_gm": mors_res,
        }
        r_1l = single_soft[best_t]
        r_3l = all_soft or r_1l
        mg = mors_res["fineweb_val"]["mors_plus_gm"]["diff"] if mors_res else float("nan")
        mb = sl_fw["bma_all"]["diff"]
        print(f"  {m:5s} ({best_t:3s}, {100*int(best_t[:-1])/n_l:2.0f}%) | "
              f"kNN={sl_fw['knn_fixed']['diff']:+.4f} adkNN={sl_fw['knn_adaptive']['diff']:+.4f} "
              f"GM1={r_1l['fineweb_val']['diff']:+.4f} GM3={r_3l['fineweb_val']['diff']:+.4f} "
              f"(wk {r_3l['wikipedia_val']['diff']:+.4f}) "
              f"MoRS={mb:+.4f} MoRS+GM={mg:+.4f} (d={mg-mb:+.4f})")

    # Fit model-size decay gamma on GPT ladder (FineWeb 20M)
    ms_done = [m for m, *_ in GPT_MODELS if m in summary["gpt_fw20M"]]
    if len(ms_done) >= 3:
        ns = [summary["gpt_fw20M"][m]["N_M"] for m in ms_done]
        g1 = [-summary["gpt_fw20M"][m]["layers"][f"{summary['gpt_fw20M'][m]['best_layer']}:soft0.3"]["fineweb_val"]["diff"] for m in ms_done]
        g3 = [-summary["gpt_fw20M"][m]["layers"]["all:soft0.3"]["fineweb_val"]["diff"] for m in ms_done]
        g_mors = [-summary["gpt_fw20M"][m]["refs_fw"]["bma_all"]["diff"] for m in ms_done]
        g_ad = [-summary["gpt_fw20M"][m]["refs_fw"]["knn_adaptive"]["diff"] for m in ms_done]
        summary["fits"]["gamma_gm1"] = -fit_power(ns, g1)[0]
        summary["fits"]["gamma_gm3"] = -fit_power(ns, g3)[0]
        summary["fits"]["gamma_mors_20M"] = -fit_power(ns, g_mors)[0]
        summary["fits"]["gamma_adknn_20M"] = -fit_power(ns, g_ad)[0]
        print(f"  Model-scale decay gamma (FW 20M): GM1={summary['fits']['gamma_gm1']:.2f}, "
              f"GM3={summary['fits']['gamma_gm3']:.2f}, adkNN={summary['fits']['gamma_adknn_20M']:.2f}, "
              f"MoRS={summary['fits']['gamma_mors_20M']:.2f}")

    # 2. Store-size scaling: r85M FineWeb (0.5M, 1M, 5M, 20M, 100M) & r20M FineWeb (5M, 20M)
    print("\n=== Store-Size Scaling (In-Domain): r85M FineWeb (9o) ===")
    for tag, s_tok, fname in [
        ("0.5M", 0.5e6, "grad_memory_fw0.5M_9o.npz"),
        ("1M", 1e6, "grad_memory_fw1M_9o.npz"),
        ("5M", 5e6, "grad_memory_fw5M_9o.npz"),
        ("20M", 20e6, "grad_memory_fw20M.npz"),
        ("100M", 100e6, "grad_memory_fw100M_9o.npz"),
    ]:
        p = run_path("rt2B_r85M_s0", fname)
        if not os.path.exists(p):
            print(f"  [missing] r85M {tag}: {p}")
            continue
        z, plain, plain_nll, fams = eval_gm_file(p, "fineweb", "fineweb_val", tune, test)
        row = {"S": s_tok, "soft": fams["9o:soft0.3"], "dense": fams["9o:dense"]}
        b_path = run_path("rt2B_r85M_s0", f"baselines_s{tag}.json")
        if os.path.exists(b_path):
            best_s = fams["9o:soft0.3"]["setting"]
            gm_lps = {e: z[f"{e}__fineweb__{best_s}"] for e in ("fineweb_val", "wikipedia_val") if f"{e}__fineweb__{best_s}" in z.files}
            row["mors_gm"] = combine_mors_with_gm("r85M", f"s{tag}", gm_lps, tune, test)
            b = json.load(open(b_path))
            sl = b["methods"]["exact"]["slices"]["fineweb_val__fineweb"]["minus_none"]
            row["refs_fw"] = {k: sl[k] for k in ("knn_fixed", "knn_adaptive", "bma_all")}
        summary["r85M_fw_scale"][tag] = row
        print(f"  r85M {tag:4s} | GM(9o)={row['soft']['fineweb_val']['diff']:+.4f} "
              f"(wk {row['soft']['wikipedia_val']['diff']:+.4f}) "
              f"dense={row['dense']['fineweb_val']['diff']:+.4f}"
              + (f" | kNN={row['refs_fw']['knn_fixed']['diff']:+.4f} "
                 f"adkNN={row['refs_fw']['knn_adaptive']['diff']:+.4f} "
                 f"MoRS={row['refs_fw']['bma_all']['diff']:+.4f} "
                 f"MoRS+GM={row['mors_gm']['fineweb_val']['mors_plus_gm']['diff']:+.4f}"
                 if "refs_fw" in row else ""))

    print("\n=== Store-Size Scaling (In-Domain): r20M FineWeb (4o) ===")
    for tag, s_tok, fname in [
        ("5M", 5e6, "grad_memory_fw5M_4o.npz"),
        ("20M", 20e6, "grad_memory_fw20M.npz"),
    ]:
        p = run_path("rt2B_r20M_s0", fname)
        if not os.path.exists(p):
            continue
        z, plain, plain_nll, fams = eval_gm_file(p, "fineweb", "fineweb_val", tune, test)
        row = {"S": s_tok, "soft": fams["4o:soft0.3"], "dense": fams["4o:dense"]}
        summary["r20M_fw_scale"][tag] = row
        print(f"  r20M {tag:4s} | GM(4o)={row['soft']['fineweb_val']['diff']:+.4f} "
              f"(wk {row['soft']['wikipedia_val']['diff']:+.4f}) "
              f"dense={row['dense']['fineweb_val']['diff']:+.4f}")

    # 3. Store-size scaling (Domain Shift): Qwen3-1.7B Wikipedia (0.5M, 1M, 5M, 20M, 100M)
    print("\n=== Store-Size Scaling (Domain Shift): Qwen3-1.7B Wikipedia (9o, cos) ===")
    for tag, s_tok, store_tag, fname in [
        ("0.5M", 0.5e6, "wiki100M", "grad_memory_wiki0.5M_9o.npz"),
        ("1M", 1e6, "wiki100M", "grad_memory_wiki1M_9o.npz"),
        ("5M", 5e6, "wiki100M", "grad_memory_wiki5M_9o.npz"),
        ("20M", 20e6, "wiki20M", "grad_memory_multi_9o_rank.npz"),
        ("100M", 100e6, "wiki100M", "grad_memory_wiki100M_9o.npz"),
    ]:
        p = run_path("qwen3_1.7B_base", fname)
        if not os.path.exists(p):
            print(f"  [missing] Qwen3 {tag}: {p}")
            continue
        z, plain, plain_nll, fams = eval_gm_file(p, store_tag, "wikipedia_val", tune, test)
        row = {"S": s_tok, "soft": fams["9o:soft0.3"], "dense": fams["9o:dense"]}
        summary["qwen_wiki_scale"][tag] = row
        print(f"  Qwen3 {tag:4s} | GM(9o)={row['soft']['wikipedia_val']['diff']:+.4f} "
              f"(fw {row['soft']['fineweb_val']['diff']:+.4f}) "
              f"dense={row['dense']['wikipedia_val']['diff']:+.4f}")

    for key, ev in (("r85M_fw_scale", "fineweb_val"), ("r20M_fw_scale", "fineweb_val"), ("qwen_wiki_scale", "wikipedia_val")):
        pts = sorted([(v["S"], -v["soft"][ev]["diff"]) for v in summary[key].values() if v["soft"][ev]["diff"] < 0])
        if len(pts) >= 2:
            beta, _ = fit_power([p[0] for p in pts], [p[1] for p in pts])
            summary["fits"][f"{key}_beta"] = beta
            print(f"  Store-size fit {key}: beta_gm = {beta:.3f} (n={len(pts)})")

    json.dump(summary, open(os.path.join(ROOT, "analysis", "gradmem_bridge_summary.json"), "w"), indent=1)

    # Generate LaTeX tables & macros
    bridge_lines = []
    for m, n_m, n_l, _ in GPT_MODELS:
        if m not in summary["gpt_fw20M"]:
            continue
        d = summary["gpt_fw20M"][m]
        bt = d["best_layer"]
        gm1 = d["layers"][f"{bt}:soft0.3"]
        gm3 = d["layers"]["all:soft0.3"]
        rf = d["refs_fw"]
        mg = d["mors_gm"]["fineweb_val"]["mors_plus_gm"] if d["mors_gm"] else None
        bridge_lines.append(
            f"{m} ({bt}) & {cell(rf['knn_fixed'])} & {cell(rf['knn_adaptive'])} & "
            f"{cell(gm1['fineweb_val'])} & {cell(gm3['fineweb_val'])} & {cell(gm3['wikipedia_val'])} & "
            f"{cell(rf['bma_all'])} & {cell(mg)}\\\\"
        )

    store_lines = []
    if summary["qwen_wiki_scale"]:
        store_lines.append(r"\multicolumn{5}{@{}l}{\emph{Domain shift: Qwen3-1.7B on Wikipedia (layer 9, cosine keys)}}\\")
        for tag in ("0.5M", "1M", "5M", "20M", "100M"):
            if tag not in summary["qwen_wiki_scale"]:
                continue
            r = summary["qwen_wiki_scale"][tag]
            mb_raw = r["S"] * 2560 / 1e9
            mb_r32 = r["S"] * 576 / 1e9
            store_lines.append(
                f"\\quad {tag} & {mb_r32:.2f} / {mb_raw:.1f}\\,GB & "
                f"{cell(r['soft']['wikipedia_val'])} & {cell(r['dense']['wikipedia_val'])} & "
                f"{cell(r['soft']['fineweb_val'])}\\\\"
            )
    if summary["r85M_fw_scale"]:
        store_lines.append(r"\multicolumn{5}{@{}l}{\emph{In-domain: GPT r85M on FineWeb (layer 9, cosine keys)}}\\")
        for tag in ("0.5M", "1M", "5M", "20M", "100M"):
            if tag not in summary["r85M_fw_scale"]:
                continue
            r = summary["r85M_fw_scale"][tag]
            mb_raw = r["S"] * (512 + 768) / 1e9
            mb_r32 = r["S"] * (512 + 64) / 1e9
            store_lines.append(
                f"\\quad {tag} & {mb_r32:.2f} / {mb_raw:.1f}\\,GB & "
                f"{cell(r['soft']['fineweb_val'])} & {cell(r['dense']['fineweb_val'])} & "
                f"{cell(r['soft']['wikipedia_val'])}\\\\"
            )

    tex_path = os.path.join(ROOT, "paper", "gradmem_bridge_tables.tex")
    with open(tex_path, "w") as f:
        f.write("% generated by analysis/gradmem_bridge.py\n")
        f.write("\\def\\TabGradMemBridgeBody{%\n" + "\n".join(bridge_lines) + "\n}\n")
        f.write("\\def\\TabGradMemStoreScaleBody{%\n" + "\n".join(store_lines) + "\n}\n")
        for k, macro in (
            ("gamma_gm3", "GammaGmThree"),
            ("gamma_gm1", "GammaGmOne"),
            ("qwen_wiki_scale_beta", "BetaGmWiki"),
            ("r85M_fw_scale_beta", "BetaGmFw"),
        ):
            if k in summary["fits"]:
                f.write(f"\\def\\{macro}{{{summary['fits'][k]:.2f}}}\n")

    # Generate clean 2-panel bridging figure matching gradmem_depth.pdf style (single-column width)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55))

    # Panel A: Model scale N on FineWeb 20M
    ax = axes[0]
    if ms_done:
        ns = [summary["gpt_fw20M"][m]["N_M"] for m in ms_done]
        g_knn = [-summary["gpt_fw20M"][m]["refs_fw"]["knn_fixed"]["diff"] for m in ms_done]
        g_ad = [-summary["gpt_fw20M"][m]["refs_fw"]["knn_adaptive"]["diff"] for m in ms_done]
        g_gm3 = [-summary["gpt_fw20M"][m]["layers"]["all:soft0.3"]["fineweb_val"]["diff"] for m in ms_done]
        g_mors = [-summary["gpt_fw20M"][m]["refs_fw"]["bma_all"]["diff"] for m in ms_done]
        g_mgm = [-summary["gpt_fw20M"][m]["mors_gm"]["fineweb_val"]["mors_plus_gm"]["diff"] for m in ms_done]
        ax.plot(ns, g_mgm, "D-", color="C2", ms=4.5, lw=1.6, label="MoRS + grad. mem.")
        ax.plot(ns, g_mors, "d:", color="0.45", ms=4.0, lw=1.2, label="MoRS (kNN+docs)")
        ax.plot(ns, g_gm3, "o-", color="C0", ms=4.8, lw=1.7, label="Grad. mem. (3L)")
        ax.plot(ns, g_ad, "^--", color="C1", ms=4.2, lw=1.2, label="Adaptive kNN-LM")
        ax.plot(ns, g_knn, "s:", color="C3", ms=4.0, lw=1.1, label="Fixed kNN-LM")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([m[1:] for m in ms_done], fontsize=8.5)
        ax.set_ylim(-0.005, 0.044)
        ax.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04])
        ax.tick_params(axis="y", labelsize=8.5)
        ax.minorticks_off()
        ax.set_xlabel("Model size $N$ (FW 20M)", fontsize=9.5)
        ax.set_ylabel("NLL reduction (nats)", fontsize=9.5)
        ax.set_title("Model scale $N$ (in-domain)", fontsize=9.5)
        ax.legend(fontsize=7.0, loc="upper right", frameon=True, facecolor="white", framealpha=0.85,
                  edgecolor="none", handlelength=1.5, labelspacing=0.20, borderpad=0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel B: Two regimes of datastore scaling S
    ax = axes[1]
    if summary["qwen_wiki_scale"]:
        pts = sorted(summary["qwen_wiki_scale"].values(), key=lambda v: v["S"])
        ss = [v["S"] / 1e6 for v in pts]
        gg = [-v["soft"]["wikipedia_val"]["diff"] for v in pts]
        beta = summary["fits"].get("qwen_wiki_scale_beta")
        lab = "Qwen3 Wiki GM" + (f" ($\\beta$={beta:.2f})" if beta is not None else "")
        ax.plot(ss, gg, "s-", color="C4", ms=4.8, lw=1.7, label=lab)
    if summary["r85M_fw_scale"]:
        pts = sorted(summary["r85M_fw_scale"].values(), key=lambda v: v["S"])
        ss = [v["S"] / 1e6 for v in pts]
        gg = [-v["soft"]["fineweb_val"]["diff"] for v in pts]
        beta = summary["fits"].get("r85M_fw_scale_beta")
        lab = "r85M FW GM" + (f" ($\\beta$={beta:.2f})" if beta is not None else "")
        ax.plot(ss, gg, "o-", color="C0", ms=4.8, lw=1.7, label=lab)
        pts_k = [v for v in pts if "refs_fw" in v]
        if pts_k:
            pts_ad = [v for v in pts_k if -v["refs_fw"]["knn_adaptive"]["diff"] > 0]
            if pts_ad:
                ax.plot([v["S"] / 1e6 for v in pts_ad], [-v["refs_fw"]["knn_adaptive"]["diff"] for v in pts_ad],
                        "^--", color="C1", ms=4.2, lw=1.2, label="r85M FW ad. kNN")
            ax.plot([v["S"] / 1e6 for v in pts_k], [-v["refs_fw"]["bma_all"]["diff"] for v in pts_k],
                    "d:", color="0.40", mfc="white", mec="0.35", mew=1.0, ms=4.5, lw=1.2, zorder=4,
                    label="r85M FW MoRS")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.5, 1, 5, 20, 100])
    ax.set_xticklabels(["0.5M", "1M", "5M", "20M", "100M"], fontsize=8.0)
    ax.set_ylim(1.0e-4, 0.085)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.minorticks_off()
    ax.set_xlabel("Datastore size $S$ (tokens)", fontsize=9.5)
    ax.set_title("Datastore scale $S$ (two regimes)", fontsize=9.5)
    ax.legend(fontsize=6.4, loc="lower right", bbox_to_anchor=(1.01, -0.01), frameon=True, facecolor="white",
              framealpha=0.90, edgecolor="none", handlelength=1.4, labelspacing=0.18, borderpad=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.3, w_pad=0.85)
    fig.savefig(os.path.join(ROOT, "paper", "figs", "gradmem_scaling.pdf"))
    print("\nWrote analysis/gradmem_bridge_summary.json, paper/gradmem_bridge_tables.tex, paper/figs/gradmem_scaling.pdf")


if __name__ == "__main__":
    main()
