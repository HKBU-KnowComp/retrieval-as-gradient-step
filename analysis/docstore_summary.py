"""Retrieval gain against store size, documents and kNN-LM side by side: does the document strategy
saturate as the store grows (as prepended passages do in Singh et al., 2026) while the token-level kNN-LM
keeps improving? Documents come from the first S tokens of the 2B training corpus (docstore runs), or
from the disjoint 2B-token shard; kNN-LM gains are the rt_baselines bma_knn arm at the same S. Test-half
NLL change from no retrieval (window split as in rt_baselines), mean over models with every setting;
knowledge-task accuracy and gold-answer NLL from rt_tasks with the same document stores.

    python analysis/docstore_summary.py
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npscale.clusterbma import fixed_share_logprobs  # noqa: E402
from npscale.mixvariants import group_prior  # noqa: E402

NLL_SIZES = ("r20M", "r40M", "r85M", "r150M", "r300M")
TASK_SIZES = ("r20M", "r85M", "r300M")
# (docstore tag, label, store tokens, kNN baselines tag and method, kNN sweep slice)
SETTINGS = (("t20M", "20M", 2e7, "s20M", "exact", "fineweb_val__fineweb"),
            ("t100M", "100M", 1e8, "s100M", "exact", "fineweb_val__fineweb"),
            ("t400M", "400M", 4e8, "s400M", "ivfpq256", "fineweb_val__fineweb"),
            ("t2B", "2B", 2e9, "s2B", "ivfpq256", "fineweb_val__fineweb2B"),
            ("x2B", "2B held out", 2e9, "sx2B", "ivfpq256", "fineweb_val__fineweb_extra2B"))
KNOWLEDGE = ("arc_easy", "sciq", "openbookqa")
K = 16


def window_nll(lp, rows):
    m = ~np.isnan(lp[rows])
    return np.where(m, -lp[rows], 0).sum(1) / m.sum(1)


def doc_gains(path):
    if not os.path.exists(path):
        return None
    z = np.load(path)
    out = {}
    for ev in ("fineweb_val", "wikipedia_val"):
        base, docs = z[f"{ev}__fineweb__base"], list(z[f"{ev}__fineweb__docs"][:K])
        n = len(base)
        test = np.sort(np.random.default_rng(0).permutation(n)[n // 2:])
        none = window_nll(base, test)
        avg = fixed_share_logprobs([base] + docs, 0.01, group_prior(len(docs), 0, w_none=0.5, w_docs=0.5))
        for arm, lp in (("docs", avg), ("ralm", docs[0])):
            d = window_nll(lp, test) - none
            out[f"{ev}/{arm}"] = float(d.mean())
    return out


def knn_gain(run, tag, method, sl):
    p = os.path.join(ROOT, "runs", run, f"baselines_{tag}.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))["methods"]
    if method not in m:
        method = max(m, key=lambda k: int("".join(c for c in k if c.isdigit()) or 0))
    s = m[method]["slices"].get(sl)
    return None if s is None else float(s["minus_none"]["bma_knn"]["diff"])


def task_gains(path):
    if not os.path.exists(path):
        return None
    t = json.load(open(path))["tasks"]
    if not all("fineweb" in t.get(k, {}) for k in KNOWLEDGE):
        return None
    out = {}
    for arm in ("ralm_top1", "bma_docs"):
        out[f"acc/{arm}"] = 100 * float(np.mean([t[k]["fineweb"]["score"][arm] - t[k]["fineweb"]["score"]["none"]
                                                 for k in KNOWLEDGE]))
        out[f"ans_nll/{arm}"] = float(np.mean([t[k]["fineweb"]["answer_nll"][arm] - t[k]["fineweb"]["answer_nll"]["none"]
                                               for k in KNOWLEDGE]))
    return out


def mean_over(res, sizes, key):
    v = [res[s][key] for s in sizes if s in res and res[s].get(key) is not None]
    return float(np.mean(v)) if len(v) == len(sizes) else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "docstore_summary.json"))
    p.add_argument("--tex", default=os.path.join(ROOT, "paper", "docstore_tables.tex"))
    a = p.parse_args(argv)
    res = {}
    for tag, label, _, ktag, method, sl in SETTINGS:
        per = {}
        for size in NLL_SIZES:
            run = f"rt2B_{size}_s0"
            d = os.path.join(ROOT, "runs", run)
            row = {}
            g = doc_gains(os.path.join(d, f"docstore_{tag}_lps.npz"))
            if g:
                row.update(g)
            row["knn"] = knn_gain(run, ktag, method, sl)
            tg = task_gains(os.path.join(d, f"tasks_docstore_{tag}.json")) if size in TASK_SIZES else None
            if tg:
                row.update(tg)
            per[size] = row
        res[label] = per
        print(label, {s: {k: round(v, 4) for k, v in r.items() if v is not None} for s, r in per.items()}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)

    def cell(label, key, sizes, fmt):
        v = mean_over(res[label], sizes, key)
        return "--" if v is None else fmt.format(v)

    lines = ["\\newcommand{\\TabDocStoreBody}{%"]
    for _, label, *_ in SETTINGS:
        cells = [cell(label, "fineweb_val/docs", NLL_SIZES, "${:+.3f}$"),
                 cell(label, "fineweb_val/ralm", NLL_SIZES, "${:+.3f}$"),
                 cell(label, "knn", NLL_SIZES, "${:+.3f}$"),
                 cell(label, "wikipedia_val/docs", NLL_SIZES, "${:+.3f}$"),
                 cell(label, "acc/ralm_top1", TASK_SIZES, "${:+.1f}$"),
                 cell(label, "acc/bma_docs", TASK_SIZES, "${:+.1f}$"),
                 cell(label, "ans_nll/bma_docs", TASK_SIZES, "${:+.2f}$")]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("}")
    open(a.tex, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
