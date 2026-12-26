"""Domain adaptation, store vs continual pretraining (scripts/domain_jobs.sh): Qwen3-1.7B-Base given S
tokens of new Wikipedia or code text, either up-trained on it (CPT) or with it as the MoRS store
(fixed share over the model, 16 documents and kNN-LM at four weights), or both. Test-half NLL
(window split as in rt_baselines) on the domain's own validation text and on the other two domains
(forgetting), with paired bootstrap CIs over windows; adaptation cost in V100 GPU-hours.

    python analysis/domain_summary.py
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
from npscale.rt_evidence import paired_ci  # noqa: E402

BASE = "qwen3_1.7B_base"
GENERAL = "qwen3_1.7B_cpt1B"  # up-trained on 1B FineWeb tokens (qwen_pilot), not on the domain
EVALS = ("wikipedia_val", "code_val", "fineweb_val")
DOMAINS = {"wiki": "wikipedia_val", "code": "code_val"}
SIZES = ("20M", "100M")


def window_nll(lp, rows):
    m = ~np.isnan(lp[rows])
    return np.where(m, -lp[rows], 0).sum(1) / m.sum(1)


def load(run, size):
    """{(eval, store): {"none": per-window NLL, "mors": ...}} on the test half, or None."""
    p = os.path.join(ROOT, "runs", run, f"domain_s{size}_lps.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    out = {}
    for k in z.files:
        ev, store, kind = k.split("__")
        if kind != "base":
            continue
        base, docs, knn = z[k], list(z[f"{ev}__{store}__docs"]), list(z[f"{ev}__{store}__knn"])
        n = len(base)
        test = np.sort(np.random.default_rng(0).permutation(n)[n // 2:])
        mors = fixed_share_logprobs([base] + docs + knn, 0.01, group_prior(len(docs), len(knn)))
        out[(ev, store)] = {"none": window_nll(base, test), "mors": window_nll(mors, test)}
    return out


def cpt_cost(run):
    """Continual-pretraining GPU-hours at the logged training throughput (evaluation excluded)."""
    d = os.path.join(ROOT, "runs", run)
    try:
        cfg = json.load(open(os.path.join(d, "train_config.json")))
        rows = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"))]
    except FileNotFoundError:
        return None
    tps = [r["tok_per_s"] for r in rows if "tok_per_s" in r]
    if not tps or not os.path.exists(os.path.join(d, "hf", "config.json")):
        return None
    return cfg["tokens"] / tps[-1] / 3600 * cfg["world"]


def store_cost(size):
    """Store build GPU-hours from the base model's run: MiniLM document keys plus kNN keys."""
    p = os.path.join(ROOT, "runs", BASE, f"domain_s{size}.json")
    if not os.path.exists(p):
        return {}
    t = json.load(open(p)).get("timing", {})
    return {dom: (t.get(f"doc_index/{dom}{size}", 0) + t.get(f"knn_store/{dom}{size}", 0)) / 3600
            for dom in DOMAINS}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "domain_summary.json"))
    p.add_argument("--tex", default=os.path.join(ROOT, "paper", "domain_tables.tex"))
    a = p.parse_args(argv)
    res = {}
    for dom, own in DOMAINS.items():
        for size in SIZES:
            store = f"{dom}{size}"
            b = load(BASE, size)
            c_run = f"qwen3_1.7B_cpt_{dom}{size}"
            c = load(c_run, size)
            if b is None:
                continue
            ref = {ev: b[(ev, store)]["none"] for ev in EVALS if (ev, store) in b}
            arms = {"base": (b, "none"), "base+store": (b, "mors")}
            if c is not None:
                arms.update({"cpt": (c, "none"), "cpt+store": (c, "mors")})
            g = load(GENERAL, size)
            if g is not None:
                arms.update({"general": (g, "none"), "general+store": (g, "mors")})
            row = {"cost_gpu_h": {"store": store_cost(size).get(dom), "cpt": cpt_cost(c_run),
                                  "general": cpt_cost(GENERAL)}}
            for arm, (src, kind) in arms.items():
                row[arm] = {}
                for ev in EVALS:
                    if (ev, store) not in src or ev not in ref:
                        continue
                    v = src[(ev, store)][kind]
                    row[arm][ev] = {"nll": float(v.mean()), "minus_base": paired_ci(v, ref[ev])}
            res[f"{dom}/{size}"] = row
            print(dom, size, json.dumps({k: {e: round(x["minus_base"]["diff"], 4) for e, x in v.items()}
                                         for k, v in row.items() if k != "cost_gpu_h"}), row["cost_gpu_h"],
                  flush=True)
    json.dump(res, open(a.out, "w"), indent=1)

    def cell(key, arm, ev):
        r = res.get(key, {}).get(arm, {}).get(ev)
        if r is None:
            return "--"
        return f"{r['nll']:.3f}"

    def cost(key, parts):
        v = [res.get(key, {}).get("cost_gpu_h", {}).get(w) for w in parts]
        return "--" if None in v else f"{sum(v):.1f}"

    lines = ["\\newcommand{\\TabDomainBody}{%"]
    names = {"wiki": "Wikipedia", "code": "Code"}
    macros = {}
    for dom, own in DOMAINS.items():
        others = [e for e in EVALS if e != own]
        first_key = f"{dom}/{SIZES[0]}"
        if first_key in res:
            base_cells = [cell(first_key, "base", own)] + [cell(first_key, "base", e) for e in others]
            lines.append(f"{names[dom]} & -- & Base model & " + " & ".join(base_cells) + " & 0.0 \\\\")
            lines.append("\\cmidrule(lr){2-7}")
        for i, size in enumerate(SIZES):
            key = f"{dom}/{size}"
            if key not in res:
                continue
            base_nll = res[key]["base"][own]["nll"]
            for arm, label, parts in (("base+store", "Datastore", ("store",)), ("cpt", "CPT", ("cpt",)),
                                      ("cpt+store", "CPT + store", ("cpt", "store")),
                                      ("general", "FineWeb CPT", ("general",)),
                                      ("general+store", "FineWeb CPT + store", ("general", "store"))):
                if arm not in res[key]:
                    continue
                cells = [cell(key, arm, own)] + [cell(key, arm, e) for e in others]
                c = cost(key, parts)
                lines.append(f" & {size} & {label} & " + " & ".join(cells) + f" & {c} \\\\")
            if i == 0:
                lines.append("\\cmidrule(lr){2-7}")
        macros[f"DomainBase{names[dom]}"] = f"{base_nll:.3f}"
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines.append("}")
    for size, tag in zip(SIZES, ("Small", "Large")):
        r = res.get(f"code/{size}", {}).get("cpt", {}).get("code_val")
        macros[f"DomainCodeCpt{tag}"] = "--" if r is None else f"{-r['minus_base']['diff']:.3f}"
    forget = [res[k]["cpt"][e]["minus_base"]["diff"] for k in res if "cpt" in res[k]
              for e in EVALS if e != DOMAINS[k.split("/")[0]] and e in res[k]["cpt"]]
    if forget:
        macros["DomainForgetMin"], macros["DomainForgetMax"] = f"{min(forget):.2f}", f"{max(forget):.2f}"
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    open(a.tex, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
