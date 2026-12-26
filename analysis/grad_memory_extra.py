"""Summarize second-architecture (rt2B_r300M_s0) and downstream-task (Qwen3-1.7B) gradient-memory runs.

Writes analysis/grad_memory_summary_r300M.json and analysis/grad_memory_summary_tasks.json.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npscale.clusterbma import fixed_share_logprobs  # noqa: E402
from npscale.mixvariants import group_prior  # noqa: E402
from npscale.rt_evidence import paired_ci  # noqa: E402

MAIN_RUNS = os.path.join(ROOT, "runs")
EVALS = ("wikipedia_val", "fineweb_val", "code_val")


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


def summarize_r300m():
    tune, test = split()
    out = {"plain": {}, "layers": {}, "references": {}}
    plain = None
    best_20o = None
    z_b = None
    for tag in ("a", "b"):
        p = run_path("rt2B_r300M_s0", f"grad_memory_multi_wiki_{tag}.npz")
        z = np.load(p)
        if tag == "b":
            z_b = z
        if plain is None:
            plain = {e: z[f"{e}__plain"] for e in EVALS}
            out["plain"] = {e: float(window_nll(plain[e], test).mean()) for e in EVALS}
        pre = "wikipedia_val__wikipedia__"
        settings = [k[len(pre):] for k in z.files if k.startswith(pre)]
        fams = sorted({s.rsplit("_c", 1)[0] for s in settings})
        for fam in fams:
            names = [s for s in settings if s.rsplit("_c", 1)[0] == fam]
            score = {s: window_nll(z[f"wikipedia_val__wikipedia__{s}"], tune).mean() for s in names}
            best = min(score, key=score.get)
            key = fam if not fam.startswith("all:") else f"{tag}_{fam}"
            row = {"setting": best}
            for e in EVALS:
                row[e] = paired_ci(window_nll(z[f"{e}__wikipedia__{best}"], test), window_nll(plain[e], test))
            out["layers"][key] = row
            if fam == "20o:soft0.3":
                best_20o = best

    # MoRS(plain, 20o soft) and MoRS(plain, 20o+23o soft)
    for mname, setting in (("MoRS(plain, 20o)", best_20o),
                           ("MoRS(plain, 20o+23o)", out["layers"]["b_all:soft0.3"]["setting"])):
        row = {"setting": setting}
        for e in EVALS:
            mem = z_b[f"{e}__wikipedia__{setting}"]
            mix = fixed_share_logprobs([plain[e], mem], 0.01, group_prior(0, 1, 0.5, 0, 0.5))
            row[e] = paired_ci(window_nll(mix, test), window_nll(plain[e], test))
        out["layers"][mname] = row

    # References from baselines_s20M.json (exact search on same 20M Wikipedia store & test split)
    b = json.load(open(run_path("rt2B_r300M_s0", "baselines_s20M.json")))
    sl = b["methods"]["exact"]["slices"]
    for ref_key, label in (("knn_fixed", "kNN-LM (tuned on FineWeb)"),
                           ("knn_fixed_in_domain", "kNN-LM (tuned on Wikipedia)"),
                           ("knn_adaptive", "kNN-LM (adaptive)"),
                           ("ralm_top1", "RALM top-1"),
                           ("bma_all", "MoRS (kNN + 16 docs)")):
        row = {}
        for ev, sk in (("wikipedia_val", "wikipedia_val__wikipedia"),
                       ("fineweb_val", "fineweb_val__wikipedia")):
            if sk in sl and ref_key in sl[sk]["minus_none"]:
                row[ev] = sl[sk]["minus_none"][ref_key]
        out["references"][label] = row

    json.dump(out, open(os.path.join(ROOT, "analysis", "grad_memory_summary_r300M.json"), "w"), indent=1)
    print("=== r300M (24-layer GPT, Wikipedia 20M) ===")
    print("plain:", {k: round(v, 4) for k, v in out["plain"].items()})
    for k, r in list(out["layers"].items()) + list(out["references"].items()):
        w = r.get("wikipedia_val", {})
        f = r.get("fineweb_val", {})
        c = r.get("code_val", {})
        ws = f"{w['diff']:+.4f}" if w else "  --   "
        fs = f"{f['diff']:+.4f}" if f else "  --   "
        cs = f"{c['diff']:+.4f}" if c else "  --   "
        print(f"  {k:28s}  wiki={ws}  fw={fs}  code={cs}")


def summarize_tasks():
    facts = json.load(open(run_path("qwen3_1.7B_base", "facts.json")))
    tasks = json.load(open(run_path("qwen3_1.7B_base", "tasks.json")))
    know = ("arc_easy", "openbookqa", "sciq")
    cs = ("hellaswag", "piqa", "winogrande")
    out = {}
    for st, tag in (("wikipedia", "wiki"), ("fineweb", "fw")):
        gm = json.load(open(run_path("qwen3_1.7B_base", f"grad_memory_tasks_{tag}.json")))
        sa = f"soft_c{gm['val']['best_soft_c']}"
        da = f"dense_c{gm['val']['best_dense_c']}"
        f_base = facts["stores"][st]
        rows = {}

        def pack_base(arm):
            k_avg = float(np.mean([tasks["tasks"][t][st]["score"][arm] for t in know]))
            c_avg = float(np.mean([tasks["tasks"][t][st]["score"][arm] for t in cs]))
            return {
                "popqa": f_base["acc"][arm],
                "popqa_ci": f_base["acc_minus_none"].get(arm),
                "knowledge_avg": k_avg,
                "commonsense_avg": c_avg,
                "lambada": tasks["tasks"]["lambada"][st]["score"][arm],
                "per_task": {t: tasks["tasks"][t][st]["score"][arm] for t in know + cs + ("lambada",)},
                "per_task_ci": {t: tasks["tasks"][t][st]["minus_none"].get(arm) for t in know + cs + ("lambada",)},
            }

        def pack_gm(arm):
            k_avg = float(np.mean([gm["tasks"][t]["score"][arm] for t in know]))
            c_avg = float(np.mean([gm["tasks"][t]["score"][arm] for t in cs]))
            return {
                "setting": arm,
                "popqa": gm["facts"]["acc"][arm],
                "popqa_ci": gm["facts"]["acc_minus_none"].get(arm),
                "knowledge_avg": k_avg,
                "commonsense_avg": c_avg,
                "lambada": gm["tasks"]["lambada"]["score"][arm],
                "per_task": {t: gm["tasks"][t]["score"][arm] for t in know + cs + ("lambada",)},
                "per_task_ci": {t: gm["tasks"][t]["minus_none"].get(arm) for t in know + cs + ("lambada",)},
            }

        for arm in ("none", "knn_fixed", "knn_adaptive", "ralm_top1", "bma_all"):
            rows[arm] = pack_base(arm)
        rows["gm_plain"] = pack_gm("none")
        rows["gm_soft"] = pack_gm(sa)
        rows["gm_soft_c0.02"] = pack_gm("soft_c0.02")
        rows["gm_soft_c0.1"] = pack_gm("soft_c0.1")
        rows["gm_dense"] = pack_gm(da)
        out[st] = {"best_soft": sa, "best_dense": da, "val": gm["val"], "rows": rows}

    json.dump(out, open(os.path.join(ROOT, "analysis", "grad_memory_summary_tasks.json"), "w"), indent=1)
    print("\n=== Qwen3-1.7B Downstream Tasks ===")
    for st in ("wikipedia", "fineweb"):
        print(f"--- store={st} (best_soft={out[st]['best_soft']}, best_dense={out[st]['best_dense']}) ---")
        for k in ("none", "knn_fixed", "ralm_top1", "bma_all", "gm_soft", "gm_soft_c0.02", "gm_dense"):
            r = out[st]["rows"][k]
            print(f"  {k:14s}  PopQA={r['popqa']*100:5.2f}  Know={r['knowledge_avg']*100:5.2f}  CS={r['commonsense_avg']*100:5.2f}  LAMBADA={r['lambada']:.2f}")


if __name__ == "__main__":
    summarize_r300m()
    summarize_tasks()
