"""Document strategies with more and with shorter documents: test-half NLL change from no retrieval
for RALM (one document in context) and for the averaging over no retrieval and the top-K documents,
on the 20M-token stores. The reference setting is the paper's: K = 16 documents of 256 tokens
(knn_bma_dense_lps); docs_K64 adds documents 17-64, docs_L128 / docs_L64 keep the first 128 / 64
tokens of each retrieved window. Window split and seed as in rt_baselines.

    python analysis/docscale_summary.py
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

SIZES = ("r20M", "r85M", "r300M")
SLICES = (("fineweb_val__fineweb", "FineWeb", "FineWeb"), ("wikipedia_val__wikipedia", "Wikipedia", "Wikipedia"),
          ("wikipedia_val__fineweb", "Wikipedia", "FineWeb"), ("fineweb_val__wikipedia", "FineWeb", "Wikipedia"))
# (run suffix, lps file, documents used, document length); "_ctx2k" runs are the models continued on
# 2048-token sequences, each compared with its own no-retrieval NLL
SETTINGS = [("", "knn_bma_dense_lps", k, 256) for k in (1, 2, 4, 8, 16)] + \
           [("", "docs_K64_lps", k, 256) for k in (32, 64)] + \
           [("", "docs_L128_lps", 16, 128), ("", "docs_L64_lps", 16, 64)] + \
           [("_ctx2k", f"docs_L{L}_lps", 16, L) for L in (256, 512, 1024, 1536)]
REFS = {"": ("knn_bma_dense_lps", 16), "_ctx2k": ("docs_L256_lps", 16)}
# mean document tokens in context (the window start to the end of its source document, capped at L)
DOC_TOKENS = {"FineWeb": {256: 246, 512: 439, 1024: 699, 1536: 868},
              "Wikipedia": {256: 247, 512: 462, 1024: 818, 1536: 1109}}


def window_nll(lp, rows):
    m = ~np.isnan(lp[rows])
    return np.where(m, -lp[rows], 0).sum(1) / m.sum(1)


def arms(z, sl, K):
    base = z[sl + "__base"].astype(np.float64)
    docs = z[sl + "__docs"][:K].astype(np.float64)
    avg = fixed_share_logprobs([base] + list(docs), 0.01, group_prior(K, 0, w_none=0.5, w_docs=0.5))
    return base, docs[0], avg


def boot(d, n_boot, seed=0):
    """Mean over models of per-window differences, resampling windows jointly across models."""
    d = np.asarray(d)
    idx = np.random.default_rng(seed).integers(0, d.shape[1], (n_boot, d.shape[1]))
    bs = d[:, idx].mean(2).mean(0)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarize(n_boot):
    test = None
    out = {"sizes": list(SIZES), "settings": []}
    cache = {}
    for size in SIZES:
        for suf, f, _, _ in SETTINGS:
            p = os.path.join(ROOT, "runs", f"rt2B_{size}_s0{suf}", f + ".npz")
            if os.path.exists(p) and (size, suf, f) not in cache:
                cache[size, suf, f] = np.load(p)
    for suf, f, K, L in SETTINGS:
        ref_f, ref_k = REFS[suf]
        sizes = [s for s in SIZES if (s, suf, f) in cache and (s, suf, ref_f) in cache]
        if not sizes:
            continue
        row = {"run": suf, "file": f, "K": K, "L": L, "sizes": sizes, "slices": {}}
        for sl, _, _ in SLICES:
            per = {"ralm": [], "avg": [], "ralm_vs_ref": [], "avg_vs_ref": []}
            for s in sizes:
                z = cache[s, suf, f]
                if test is None:
                    n = z[sl + "__base"].shape[0]
                    perm = np.random.default_rng(0).permutation(n)
                    test = np.sort(perm[n // 2:])
                base, ralm, avg = (window_nll(x, test) for x in arms(z, sl, K))
                rb, rr, ra = (window_nll(x, test) for x in arms(cache[s, suf, ref_f], sl, ref_k))
                per["ralm"].append(ralm - base)
                per["avg"].append(avg - base)
                per["ralm_vs_ref"].append(ralm - rr)
                per["avg_vs_ref"].append(avg - ra)
            row["slices"][sl] = {k: boot(v, n_boot) for k, v in per.items()}
        out["settings"].append(row)
    return out


def fmt(v):
    return f"{v[0]:+.3f}".replace("-", "$-$")


def star(v):
    return "$^*$" if v[1] * v[2] > 0 else ""


def tex(res):
    lines = []
    full = [r for r in res["settings"] if len(r["sizes"]) == len(SIZES)]
    short, long_ = [r for r in full if not r["run"]], [r for r in full if r["run"]]
    parts = [("\\method{}, $K$ documents of 256 tokens", "avg", [r for r in short if r["L"] == 256], "K"),
             ("\\method{}, 16 documents of $L$ tokens", "avg", [r for r in short if r["K"] == 16], "L"),
             ("RALM, top-1 document of $L$ tokens", "ralm", [r for r in short if r["K"] == 16], "L"),
             ("2048-token models: \\method{}, 16 documents", "avg", long_, "L"),
             ("2048-token models: RALM, top-1 document", "ralm", long_, "L")]
    for i, (title, key, rows, by) in enumerate(p for p in parts if p[2]):
        if i:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for r in sorted(rows, key=lambda r: r[by]):
            name = f"$K={r['K']}$" if by == "K" else f"$L={r['L']}$"
            ref = (r["K"], r["L"]) == (16, 256)
            cells = [fmt(r["slices"][sl][key]) + ("" if ref else star(r["slices"][sl][key + "_vs_ref"]))
                     for sl, _, _ in SLICES]
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    return "\\newcommand{\\TabDocScaleBody}{%\n" + "\n".join(lines) + "\n}\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "docscale_summary.json"))
    p.add_argument("--tex", default=os.path.join(ROOT, "paper", "docscale_tables.tex"))
    a = p.parse_args()
    res = summarize(a.n_boot)
    json.dump(res, open(a.out, "w"), indent=1)
    open(a.tex, "w").write(tex(res))
    for r in res["settings"]:
        print(f"{r['run'] or 'base':6} {','.join(r['sizes']):15} K={r['K']:2d} L={r['L']:4d}  " + "  ".join(
            f"{sl.split('__')[0][:4]}/{sl.split('__')[1][:4]} avg {r['slices'][sl]['avg'][0]:+.3f} "
            f"ralm {r['slices'][sl]['ralm'][0]:+.3f}" for sl, _, _ in SLICES))


if __name__ == "__main__":
    main()
