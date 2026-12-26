"""Neighbor-set reader against the baselines and its ablations, from ``rt_baselines --save_windows``
files: paired test-half differences with 95% bootstrap intervals (negative = the first arm is better).

    python analysis/nsr_compare.py --out runs/nsr_compare.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npscale.rt_evidence import paired_ci  # noqa: E402

AGAINST = [("nsr", "knn_fixed"), ("nsr", "knn_adaptive"), ("nsr", "knn_fixed_in_domain"), ("nsr", "ralm_top1"),
           ("bma_all+nsr", "bma_all"), ("bma_all+nsr", "knn_adaptive"), ("bma_docs+nsr", "bma_docs+knn")]
ABLATIONS = ("nomatch", "nogen", "knnweights", "fixedgate", "noprior", "subsampleonly", "corruptonly", "topic", "redund",
             "topicredund", "shift", "noretrieval",
             "seed1", "seed2", "seed3", "hist", "histnoprior", "histshift", "histtopic",
             "noinstore", "noinstore1", "noprior1")


def load(run, tag):
    f = f"runs/{run}/windows_{tag}.npz"
    return np.load(f) if os.path.exists(f) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="nsr_r20M")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", default="runs/nsr_compare.json")
    a = p.parse_args()
    res = {}
    tags = sorted({os.path.basename(f)[8:-4] for f in glob.glob(f"runs/{a.base}/windows_*.npz")})
    for tag in tags:
        full = load(a.base, tag)
        keys = sorted({k.rsplit("__", 1)[0] for k in full.files})
        for ms in keys:
            row = {"vs_baselines": {}, "ablations": {}}
            for x, y in AGAINST:
                if f"{ms}__{x}" in full.files and f"{ms}__{y}" in full.files:
                    row["vs_baselines"][f"{x} - {y}"] = paired_ci(full[f"{ms}__{x}"], full[f"{ms}__{y}"], a.n_boot)
            for ab in ABLATIONS:
                z = load(f"{a.base}_{ab}", tag)
                if z is None:
                    continue
                for arm in ("nsr", "bma_all+nsr"):
                    if f"{ms}__{arm}" in z.files:
                        row["ablations"][f"{ab}: {arm}"] = paired_ci(z[f"{ms}__{arm}"], full[f"{ms}__{arm}"], a.n_boot)
            for multi in ("priors", "cal", "priorsclean", "priorscal", "seeds"):
                z = load(f"{a.base}_multi{multi}", tag)
                if z is not None and f"{ms}__bma_all+nsrs" in z.files:
                    row["ablations"][f"multi{multi}: bma_all+nsrs - bma_all+nsr"] = paired_ci(
                        z[f"{ms}__bma_all+nsrs"], z[f"{ms}__bma_all+nsr"], a.n_boot)
                    row["ablations"][f"multi{multi}: bma_all+nsrs - bma_all"] = paired_ci(
                        z[f"{ms}__bma_all+nsrs"], z[f"{ms}__bma_all"], a.n_boot)
            zc, zp = load(f"{a.base}_multical", tag), load(f"{a.base}_multipriorscal", tag)
            if zc is not None and zp is not None and f"{ms}__bma_all+nsrs" in zp.files:
                row["ablations"]["priors beyond calibration: priorscal - cal"] = paired_ci(
                    zp[f"{ms}__bma_all+nsrs"], zc[f"{ms}__bma_all+nsrs"], a.n_boot)
            zs_, zq = load(f"{a.base}_multiseeds", tag), load(f"{a.base}_multipriorsclean", tag)
            if zs_ is not None and zq is not None and f"{ms}__bma_all+nsrs" in zs_.files:
                row["ablations"]["priors vs seeds: priorsclean - seeds"] = paired_ci(
                    zq[f"{ms}__bma_all+nsrs"], zs_[f"{ms}__bma_all+nsrs"], a.n_boot)
            for x, y in (("noinstore", "noprior"), ("noinstore1", "noprior1")):
                zx, zy = load(f"{a.base}_{x}", tag), load(f"{a.base}_{y}", tag)
                if zx is not None and zy is not None:
                    for arm in ("nsr", "bma_all+nsr"):
                        row["ablations"][f"memorized prior {x} - {y}: {arm}"] = paired_ci(
                            zx[f"{ms}__{arm}"], zy[f"{ms}__{arm}"], a.n_boot)
            res[f"{tag}/{ms}"] = row
            print(tag, ms)
            for k, v in {**row["vs_baselines"], **row["ablations"]}.items():
                lo, hi = v["ci95"]
                flag = "*" if hi < 0 or lo > 0 else " "
                print(f"   {k:34s} {v['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] {flag}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
