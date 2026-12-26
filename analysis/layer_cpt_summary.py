"""Layer-restricted continual pretraining (scripts/layer_cpt_jobs.sh): validation NLL change after one pass
over the 20M-token Wikipedia text when only one weight matrix (or one matrix type in every layer) is
trained, against full continual pretraining on the same text (qwen3_1.7B_cpt_wiki20M), on the 256
validation windows per set that npscale.qwen_pilot cpt logs before and after training.

    python analysis/layer_cpt_summary.py
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALS = ("wikipedia_val", "fineweb_val", "code_val")


def deltas(run):
    p = os.path.join(ROOT, "runs", run, "metrics.jsonl")
    if not os.path.exists(p):
        return None
    vals = [r for r in map(json.loads, open(p)) if "val" in r]
    if len(vals) < 2 or vals[-1]["step"] != json.load(open(os.path.join(ROOT, "runs", run, "train_config.json")))["steps"]:
        return None
    return {e: vals[-1]["val"][e] - vals[0]["val"][e] for e in EVALS}


def main():
    full = deltas("qwen3_1.7B_cpt_wiki20M")
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "lcpt_wiki20M_*"))):
        run = os.path.basename(d)
        m = re.fullmatch(r"lcpt_wiki20M_(L(\d+)_(o|down)|all(o|down))_lr([0-9e.-]+)", run)
        dl = deltas(run)
        if not m or dl is None:
            continue
        cfg = json.load(open(os.path.join(d, "train_config.json")))
        rows.append({"run": run, "layer": int(m[2]) if m[2] else "all", "matrix": m[3] or m[4], "lr": float(m[5]),
                     "n_train": cfg["n_train"], **{f"d_{e}": v for e, v in dl.items()},
                     "frac_of_cpt": dl["wikipedia_val"] / full["wikipedia_val"]})
    key = lambda r: (r["matrix"], r["lr"], 99 if r["layer"] == "all" else r["layer"])
    rows.sort(key=key)
    print(f"full CPT: " + "  ".join(f"{e} {full[e]:+.4f}" for e in EVALS))
    print(f"{'matrix':6} {'layer':>5} {'lr':>7} {'params':>8} " + " ".join(f"{e:>14}" for e in EVALS) + "  frac")
    for r in rows:
        print(f"{r['matrix']:6} {str(r['layer']):>5} {r['lr']:7.0e} {r['n_train'] / 1e6:7.1f}M "
              + " ".join(f"{r['d_' + e]:+14.4f}" for e in EVALS) + f"  {r['frac_of_cpt']:.2f}")
    json.dump({"full_cpt": full, "rows": rows}, open(os.path.join(ROOT, "analysis", "layer_cpt_summary.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
