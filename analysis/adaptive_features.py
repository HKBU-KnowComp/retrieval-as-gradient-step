"""Feature ablation of the adaptive kNN-LM: lambda fit on the FineWeb tuning half from the model's own
features only, the neighbour features only, or all five, then test-half NLL on FineWeb, Wikipedia
(20M-token stores) and code (code store), exact search, every seed-0 model of the 2B ladder.

    python analysis/adaptive_features.py --out analysis/adaptive_features.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from npscale.rt_baselines import apply_adaptive, fit_adaptive, window_nll  # noqa: E402

SIZES = ("r20M", "r40M", "r85M", "r150M", "r300M")
SUBSETS = {"lm": [0, 1], "neighbours": [2, 3, 4], "all": [0, 1, 2, 3, 4]}
SWEEPS = {"s20M": ("fineweb_val__fineweb", "wikipedia_val__wikipedia"), "code": ("fineweb_val__fineweb", "code_val__code")}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="exact")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = {"subsets": SUBSETS, "runs": {}}
    for size in SIZES:
        run = f"rt2B_{size}_s0"
        out = {}
        for tag, slices in SWEEPS.items():
            d = os.path.join(ROOT, "runs", run)
            if not os.path.exists(os.path.join(d, f"sweep_{tag}.npz")):
                continue
            sw = np.load(os.path.join(d, f"sweep_{tag}.npz"))
            bl = json.load(open(os.path.join(d, f"baselines_{tag}.json")))
            cfg, tuned = bl["config"], bl["methods"][a.method]["tuned"]
            ti = cfg["temps"].index(tuned["knn_fixed"]["temp"])
            n = sw[slices[0] + "__lm"].shape[0]
            perm = np.random.default_rng(cfg["seed"]).permutation(n)
            tune, test = np.sort(perm[:n // 2]), np.sort(perm[n // 2:])
            ts = cfg["tune_slice"]
            lm_t, pk_t, f_t = sw[ts + "__lm"], sw[f"{ts}__{a.method}__pk"][ti], sw[f"{ts}__{a.method}__feat"]
            fits = {k: fit_adaptive(lm_t, pk_t, f_t[..., c], tune) for k, c in SUBSETS.items()}
            for sl in slices:
                lm, pk, feat = sw[sl + "__lm"], sw[f"{sl}__{a.method}__pk"][ti], sw[f"{sl}__{a.method}__feat"]
                row = {"none": float(window_nll(lm, test).mean()),
                       "knn_fixed": bl["methods"][a.method]["slices"][sl]["nll"]["knn_fixed"],
                       "bma_all": bl["methods"][a.method]["slices"][sl]["nll"]["bma_all"]}
                for k, c in SUBSETS.items():
                    row[k] = float(window_nll(apply_adaptive(lm, pk, feat[..., c], fits[k]), test).mean())
                out[sl] = row
            out.setdefault("weights", {})[tag] = {k: {"w": f[0].tolist(), "mu": f[1].tolist(), "sd": f[2].tolist()}
                                                  for k, f in fits.items()}
        res["runs"][run] = out
        print(run, {sl: {k: round(v, 3) for k, v in r.items()} for sl, r in out.items() if sl != "weights"}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
