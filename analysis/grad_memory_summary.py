"""Gradient memory (npscale.grad_memory) against kNN-LM, documents in context and continual pretraining on
the same 20M Wikipedia tokens, for Qwen3-1.7B-Base: test-half NLL change from the plain model, with each
variant's strength (and temperature) chosen on the tuning half of wikipedia_val (window split as in
rt_baselines) and carried unchanged to fineweb_val and code_val, where the store is the wrong domain.

    python analysis/grad_memory_summary.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npscale.rt_evidence import paired_ci  # noqa: E402

BASE = "qwen3_1.7B_base"
EVALS = ("wikipedia_val", "fineweb_val", "code_val")
STORE = os.environ.get("GM_STORE", "wiki20M")
TUNE_EVAL = {"wiki20M": "wikipedia_val", "code20M": "code_val"}[STORE]
WIKI = STORE == "wiki20M"
FAMILIES = ("dense", "bias", "lin", "soft")
# later files override earlier ones (the dense step was re-run alone after an fp16 overflow)
MEMORIES = {"L9o": ["grad_memory_L9o.npz", "grad_memory_L9o_dense.npz", "grad_memory_L9o_dense2.npz"],
            "L2down": ["grad_memory_L2down.npz"]}
MEMORIES = {k: v for k, v in MEMORIES.items() if WIKI and os.environ.get("GM_ONLY", k) == k}
# grad_memory_multi: int8 values; settings named "<target>:<variant>_c<c>", target "all" = every target at once
MULTI = {"o3": "grad_memory_multi_o3.npz", "cos": "grad_memory_multi_cos.npz", "cos2": "grad_memory_multi_cos2.npz",
         "o2327": "grad_memory_multi_o2327.npz", "2down_d512": "grad_memory_multi_2down_d512.npz",
         "9o_rank": "grad_memory_multi_9o_rank.npz"} if WIKI else \
    {"o3": "grad_memory_multi_code_o3.npz", "9o_cos": "grad_memory_multi_code_9o_cos.npz"}
MODELS = {"single-layer CPT (L9 o_proj, lr 3e-4)": "lcpt_wiki20M_L9_o_lr3e-4_saved/plain_lps.npz"} if WIKI else {}


def window_nll(lp, rows):
    lp = lp[rows].astype(np.float64)
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0).sum(1) / m.sum(1)


def split(n=512):
    perm = np.random.default_rng(0).permutation(n)
    return np.sort(perm[:n // 2]), np.sort(perm[n // 2:])


def memory_rows(z, tune, test):
    plain = {e: z[f"{e}__plain"] for e in EVALS}
    out = {}
    pre = f"{TUNE_EVAL}__{STORE}__"
    settings = [k[len(pre):] for k in z if k.startswith(pre)]
    fams = sorted({s.rsplit("_c", 1)[0] for s in settings if ":" in s}) or FAMILIES
    for fam in fams:
        names = [s for s in settings if (s.rsplit("_c", 1)[0] == fam if ":" in s else s.startswith(fam))]
        if not names:
            continue
        score = {s: window_nll(z[f"{TUNE_EVAL}__{STORE}__{s}"], tune).mean() for s in names}
        best = min(score, key=score.get)
        row = {"setting": best}
        for e in EVALS:
            row[e] = paired_ci(window_nll(z[f"{e}__{STORE}__{best}"], test), window_nll(plain[e], test))
        out[fam] = row
    return out


def mixtures(z, rows, plain, test):
    """MoRS (fixed share 0.01) over the plain model and the best memory variant, with and without the
    16 dense-retrieved documents of the same store (prior: equal mass per group, split inside a group)."""
    from npscale.clusterbma import fixed_share_logprobs
    from npscale.mixvariants import group_prior
    best = min((r for r in rows.values() if np.isfinite(r[TUNE_EVAL]["diff"])), key=lambda r: r[TUNE_EVAL]["diff"])["setting"]
    p = os.path.join(ROOT, "runs", BASE, "domain_s20M_lps.npz")
    docs = np.load(p) if os.path.exists(p) else None
    out = {}
    for e in EVALS:
        mem = z[f"{e}__{STORE}__{best}"]
        mix = {"MoRS(plain, memory)": fixed_share_logprobs([plain[e], mem], 0.01, group_prior(0, 1, 0.5, 0, 0.5))}
        if docs is not None:
            d = list(docs[f"{e}__{STORE}__docs"])
            mix["MoRS(plain, docs)"] = fixed_share_logprobs([plain[e]] + d, 0.01, group_prior(len(d), 0, 0.5, 0.5, 0))
            mix["MoRS(plain, docs, memory)"] = fixed_share_logprobs([plain[e]] + d + [mem], 0.01, group_prior(len(d), 1))
        for k, lp in mix.items():
            out.setdefault(k, {"setting": best})[e] = paired_ci(window_nll(lp, test), window_nll(plain[e], test))
    return out


def reference_rows(plain, tune, test):
    out = {}
    for name, f in MODELS.items():
        p = os.path.join(ROOT, "runs", f)
        if os.path.exists(p):
            z = np.load(p)
            out[name] = {e: paired_ci(window_nll(z[f"{e}__plain"], test), window_nll(plain[e], test)) for e in EVALS}
    p = os.path.join(ROOT, "runs", f"qwen3_1.7B_cpt_{STORE}", "domain_s20M_lps.npz")
    if os.path.exists(p):
        z = np.load(p)
        out["full CPT (all weights)"] = {e: paired_ci(window_nll(z[f"{e}__{STORE}__base"], test),
                                                      window_nll(plain[e], test)) for e in EVALS}
    p = os.path.join(ROOT, "analysis", "residual_knn_summary.json")
    if os.path.exists(p):
        rk = json.load(open(p))[BASE]
        for fam in ("knn", "onehot", "residual", "resspread", "docs_ctx"):
            row = {}
            for e in EVALS:
                r = rk.get(f"{e}/{STORE}", {})
                v = r.get(fam) if e == TUNE_EVAL or fam == "docs_ctx" else r.get("carried", {}).get(fam)
                if v:
                    row[e] = {"diff": v["diff"], "ci95": v["ci95"]}
            out[{"knn": "kNN-LM (final layer)", "onehot": "one-hot kNN (logits)", "residual": "residual kNN (logits)",
                 "resspread": "residual + spread kNN", "docs_ctx": "16 documents in context (MoRS)"}[fam]] = row
    return out


def main():
    tune, test = split()
    res = {}
    plain = None
    for name, f in MEMORIES.items():
        paths = [os.path.join(ROOT, "runs", BASE, x) for x in f if os.path.exists(os.path.join(ROOT, "runs", BASE, x))]
        if not paths:
            continue
        z = {}
        for p in paths:
            f_ = np.load(p)
            z.update({k: f_[k] for k in f_.files})
        if plain is None:
            plain = {e: z[f"{e}__plain"] for e in EVALS}
            res["plain"] = {e: float(window_nll(plain[e], test).mean()) for e in EVALS}
        res[f"memory {name}"] = memory_rows(z, tune, test)
        res[f"memory {name}"].update(mixtures(z, res[f"memory {name}"], plain, test))
    for name, f in MULTI.items():
        p = os.path.join(ROOT, "runs", BASE, f)
        if os.path.exists(p):
            f_ = np.load(p)
            z = {k: f_[k] for k in f_.files}
            if all(f"{e}__plain" in z for e in EVALS):
                if plain is None:
                    plain = {e: z[f"{e}__plain"] for e in EVALS}
                    res["plain"] = {e: float(window_nll(plain[e], test).mean()) for e in EVALS}
                res[f"multi {name}"] = memory_rows(z, tune, test)
                res[f"multi {name}"].update(mixtures(z, res[f"multi {name}"], plain, test))
                jp = p.replace(".npz", ".json")
                if os.path.exists(jp):
                    ve = json.load(open(jp)).get("val_energy")
                    if ve:
                        res.setdefault("val_energy", {})[name] = ve
    res["references"] = reference_rows(plain, tune, test)
    print("plain " + "  ".join(f"{e} {v:.4f}" for e, v in res["plain"].items()))

    def line(label, row):
        cells = []
        for e in EVALS:
            v = row.get(e)
            cells.append(f"{v['diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]" if v else " " * 26)
        print(f"{label:42} " + " ".join(cells))

    print(f"{'':42} " + " ".join(f"{e:26}" for e in EVALS))
    for k, rows in res.items():
        if k.startswith(("memory", "multi")):
            for fam, row in rows.items():
                line(f"{k} {fam} ({row['setting']})", row)
    for k, row in res["references"].items():
        line(k, row)
    json.dump(res, open(os.path.join(ROOT, "analysis", "grad_memory_summary.json" if WIKI else f"grad_memory_summary_{STORE}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
