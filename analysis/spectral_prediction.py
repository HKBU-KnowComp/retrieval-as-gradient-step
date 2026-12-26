"""Join gradient effective-rank measurements with datastore-size scaling.

Reads runs/qwen3_1.7B_base/spectral_*.json (from npscale.spectral_rank) and the
existing per-size gradient-memory summaries. Fits gain ~ S^beta on the news
sweep and writes runs/qwen3_1.7B_base/spectral_effective_rank.json.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "runs", "qwen3_1.7B_base")


def best_soft(path, group="9o"):
    d = json.load(open(path))
    best = d["news2026_val"]["best"] if "news2026_val" in d else None
    if best is None:
        return None
    soft = {k: v for k, v in best.items() if k.startswith(group + ":soft")}
    if not soft:
        return None
    k = min(soft, key=soft.get)
    return {"key": k, "diff": soft[k]}


def main():
    specs = {}
    for name in ("news2026", "wiki20M", "code20M", "fineweb"):
        p = os.path.join(RUN, f"spectral_{name}.json")
        if os.path.exists(p):
            specs[name] = json.load(open(p))
    sizes = [(0.5e6, "grad_memory_news2026_0.5M_9o.json"),
             (1e6, "grad_memory_news2026_1M_9o.json"),
             (5e6, "grad_memory_news2026_5M_9o.json"),
             (20e6, "grad_memory_news2026_depth.json")]
    pts = []
    for s, fn in sizes:
        rec = best_soft(os.path.join(RUN, fn))
        if rec:
            pts.append((s, -rec["diff"], rec["key"]))
    out = {"spectra": specs, "news_scaling": [{"tokens": s, "gain": g, "key": k} for s, g, k in pts]}
    if len(pts) >= 2:
        x = np.log(np.array([p[0] for p in pts]))
        y = np.log(np.array([p[1] for p in pts]))
        beta, intercept = np.polyfit(x, y, 1)
        out["news_beta"] = float(beta)
        out["news_log_intercept"] = float(intercept)
    # multi-layer headroom at 20M: all-layer soft versus the best single layer
    depth = json.load(open(os.path.join(RUN, "grad_memory_news2026_depth.json")))
    best = depth["news2026_val"]["best"]
    single = {k: v for k, v in best.items() if ":soft" in k and not k.startswith("all")}
    joint = {k: v for k, v in best.items() if k.startswith("all:soft")}
    if single and joint:
        out["news_single_best"] = min(single.values())
        out["news_five_layer"] = min(joint.values())
        out["news_multilayer_extra"] = float(min(joint.values()) - min(single.values()))
    json.dump(out, open(os.path.join(RUN, "spectral_effective_rank.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in out if k != "spectra"}, indent=1))
    for name, rec in specs.items():
        print(f"{name}: r_eff {rec['effective_rank']:.1f} top32 {rec['top32_share']:.3f}")


if __name__ == "__main__":
    main()
