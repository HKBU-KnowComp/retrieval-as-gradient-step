"""Collect runs/*/results.json (+ diagnose.json) into analysis/results.csv and print summary tables."""
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + k + "."))
        elif isinstance(v, list):
            for i, x in enumerate(v):
                if not isinstance(x, (dict, list)):
                    out[f"{prefix}{k}.{i}"] = x
        else:
            out[prefix + k] = v
    return out


def collect():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "results.json"))):
        d = os.path.dirname(f)
        cfg = json.load(open(os.path.join(d, "config.json")))
        if "spec" not in cfg:  # oracle-evidence runs (npscale/evidence.py) have their own results format
            continue
        r = {"name": os.path.basename(d), "spec": cfg["spec"], "arm": cfg["arm"], "size": cfg["size"],
             "pos": cfg["pos"], "leak": cfg["leak"], "set_mode": cfg["set_mode"], "mode": cfg["mode"],
             "n_docs": cfg["n_docs"], "index_bytes": cfg.get("index_bytes", 0)}
        r.update(flat(json.load(open(f))))
        dg = os.path.join(d, "diagnose.json")
        if os.path.exists(dg):
            r.update(flat(json.load(open(dg)), "diag."))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "analysis", "results.csv"), index=False)
    return df


if __name__ == "__main__":
    df = collect()
    cols = [c for c in ["name", "n_params", "gen_acc", "gen_kl", "gen_nll", "gen_kl_noretr", "mem_kl_L0", "mem_kl_L2",
                        "unseen_acc", "unseen_kl", "unseen_nll_noretr", "unseen_nll"] if c in df]
    pat = sys.argv[1] if len(sys.argv) > 1 else ""
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(df[df.name.str.contains(pat)][cols].sort_values("name").to_string(index=False, float_format=lambda x: f"{x:.4g}"))
