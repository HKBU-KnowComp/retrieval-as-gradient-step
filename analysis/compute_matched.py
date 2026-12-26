"""Compute equal-FLOP and equal-latency equivalent-parameter multipliers from cost_frontier_2B.json
and fit_scaling_2B.json, writing analysis/compute_matched_summary.json and
paper/compute_matched_tables.tex.

    python analysis/compute_matched.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    cf = json.load(open(os.path.join(ROOT, "analysis", "cost_frontier_2B.json")))
    fs = json.load(open(os.path.join(ROOT, "analysis", "fit_scaling_2B.json")))
    E = fs["parametric"]["E"]
    A = fs["parametric"]["A"]
    alpha = fs["parametric"]["alpha"]

    def N_eq(nll):
        if nll <= E:
            return float("inf")
        return float(((nll - E) / A) ** (-1.0 / alpha))

    plain_by_sz = {}
    for r in cf["rows"]:
        if r["arm"] == "none":
            sz = r["run"].split("_")[1]
            plain_by_sz.setdefault(sz, []).append(r)

    plain_pts = []
    for sz, rs in sorted(plain_by_sz.items(), key=lambda kv: kv[1][0]["non_embedding_params"]):
        plain_pts.append({
            "size": sz,
            "N": rs[0]["non_embedding_params"],
            "gflops": rs[0]["gflops"],
            "ms": rs[0]["ms"],
            "ms_source": rs[0]["ms_source"],
            "nll": float(np.mean([x["nll"] for x in rs])),
        })
    Ns = np.array([p["N"] for p in plain_pts], dtype=np.float64)
    GFs = np.array([p["gflops"] for p in plain_pts], dtype=np.float64)

    def gflops_of_N(N_val):
        if N_val <= Ns[-1]:
            return float(np.exp(np.interp(np.log(N_val), np.log(Ns), np.log(GFs))))
        return float(GFs[-1] * (N_val / Ns[-1]))

    # Dedicated-latency plain points (r20M..r300M)
    ded_pts = [p for p in plain_pts if p["ms_source"] == "dedicated"]
    ded_Ns = np.array([p["N"] for p in ded_pts], dtype=np.float64)
    ded_ms = np.array([p["ms"] for p in ded_pts], dtype=np.float64)

    def ms_of_N(N_val):
        if N_val <= ded_Ns[-1]:
            return float(np.exp(np.interp(np.log(N_val), np.log(ded_Ns), np.log(ded_ms))))
        return None

    rows_out = []
    for store in ("s400M", "s2B", "s4B"):
        for arm in ("knn_adaptive", "bma_all"):
            cands = [r for r in cf["rows"] if r["store"] == store and r["arm"] == arm
                     and r["run"].endswith("_s0") and r["method"] == "ivfpq16"]
            for r in sorted(cands, key=lambda x: x["non_embedding_params"]):
                sz = r["run"].split("_")[1]
                N = r["non_embedding_params"]
                base_p = [p for p in plain_pts if p["size"] == sz][0]
                Np = N_eq(r["nll"])
                mult_N = Np / N
                gf_eq = gflops_of_N(Np)
                flop_savings = gf_eq / r["gflops"]
                flop_overhead = r["gflops"] / base_p["gflops"]
                ms_eq = ms_of_N(Np)
                lat_savings = (ms_eq / r["ms"]) if (ms_eq and r["ms_source"] == "dedicated") else None
                rows_out.append({
                    "store": store,
                    "size": sz,
                    "N": N,
                    "arm": arm,
                    "method": r["method"],
                    "nll": r["nll"],
                    "N_eq": Np,
                    "param_mult": mult_N,
                    "gflops": r["gflops"],
                    "flop_overhead": flop_overhead,
                    "flop_savings": flop_savings,
                    "ms": r["ms"],
                    "ms_source": r["ms_source"],
                    "lat_savings": lat_savings,
                })

    summary = {"plain": plain_pts, "rows": rows_out}
    json.dump(summary, open(os.path.join(ROOT, "analysis", "compute_matched_summary.json"), "w"), indent=1)

    # Emit compact LaTeX table for S=2B (r20M..r300M) comparing adaptive kNN-LM vs MoRS
    lines = []
    for sz in ("r20M", "r40M", "r85M", "r150M", "r300M"):
        for arm, lab in (("knn_adaptive", "Adaptive kNN-LM (16p)"), ("bma_all", r"\method{} (16p)")):
            r = next(x for x in rows_out if x["store"] == "s2B" and x["size"] == sz and x["arm"] == arm)
            lat_s = f"{r['ms']:.1f}" if r["ms_source"] == "dedicated" else "--"
            lines.append(
                f"{sz} & {lab} & {r['nll']:.3f} & {r['param_mult']:.1f}$\\times$ & "
                f"{r['flop_overhead']:.1f}$\\times$ & {r['flop_savings']:.2f}$\\times$ & {lat_s} \\\\"
            )
        if sz != "r300M":
            lines.append(r"\midrule")
    tex = "\\newcommand{\\TabComputeMatchedBody}{\n" + "\n".join(lines) + "\n}\n"
    open(os.path.join(ROOT, "paper", "compute_matched_tables.tex"), "w").write(tex)
    print(tex)


if __name__ == "__main__":
    main()
