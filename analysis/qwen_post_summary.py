"""Post-training pilot (npscale.qwen_post): Qwen3-1.7B (frozen base or continually pretrained)
fine-tuned on MetaMathQA + Tulu-3 without or with retrieved documents; GSM8K accuracy, IFEval
prompt-level strict accuracy and held-out response NLL, alone, with the top document and with MoRS.
Accuracy changes are paired against the same model without retrieval, with item-bootstrap 95%
intervals (``npscale.qwen_post score``).

    python -m npscale.qwen_post score --runs qwen3_1.7B_{base,cpt1B}_{it,itdoc}
    python analysis/qwen_post_summary.py
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = (("base", "it", "Base", "no"), ("base", "itdoc", "Base", "yes"),
        ("cpt1B", "it", "CPT", "no"), ("cpt1B", "itdoc", "CPT", "yes"))
GSM = (("top1_math", "math"), ("mors_math", "math"), ("top1_fineweb", "fineweb"), ("mors_fineweb", "fineweb"))
IFE = ("top1_fineweb", "mors_fineweb")


def load():
    res = {}
    for arm, v, _, _ in RUNS:
        p = os.path.join(ROOT, "runs", f"qwen3_1.7B_{arm}_{v}", "post", "scores.json")
        if os.path.exists(p):
            res[f"{arm}_{v}"] = json.load(open(p))
    return res


def neg(s):
    return s.replace("-", "$-$")


def cell(o, m):
    if o is None:
        return "--"
    s = f"{100 * o[m]:.1f}"
    return s + ("" if o["complete"] else "$^\\dagger$")


def tex(res):
    rows, nll = [], []
    for arm, v, name, docs in RUNS:
        s = res.get(f"{arm}_{v}")
        if s is None:
            continue
        g, f = s["gsm8k"], s["ifeval"]
        cells = [f"{100 * g['none']['acc']:.1f}"] + [cell(g.get(t), "acc") for t, _ in GSM]
        cells += [f"{100 * f['none']['strict']:.1f}"] + [cell(f.get(t), "strict") for t in IFE]
        rows.append(f"{name} & {docs} & " + " & ".join(cells) + r" \\")
        h = s.get("heldout_nll", {})
        nc = [f"{h[src][k]:.3f}" for src in ("math", "tulu") for k in ("none", "top1", "mors")] if h else ["--"] * 6
        nll.append(f"{name} & {docs} & " + " & ".join(nc) + r" \\")
    return ("\\newcommand{\\TabPostBody}{%\n" + "\n".join(rows) + "\n}\n"
            "\\newcommand{\\TabPostNllBody}{%\n" + "\n".join(nll) + "\n}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "qwen_post_summary.json"))
    p.add_argument("--tex", default=os.path.join(ROOT, "paper", "post_tables.tex"))
    a = p.parse_args()
    res = load()
    summary = {}
    for k, s in res.items():
        summary[k] = {
            "gsm8k": {t: {m: s["gsm8k"][t][m] for m in ("acc", "acc_vs_none", "acc_vs_none_ci95", "truncated",
                                                         "w_plain_prompt", "w_plain_mean_gen", "complete")
                          if m in s["gsm8k"][t]} for t in s["gsm8k"]},
            "ifeval": {t: {m: s["ifeval"][t][m] for m in ("strict", "loose", "strict_vs_none", "strict_vs_none_ci95",
                                                           "w_plain_prompt", "complete") if m in s["ifeval"][t]}
                       for t in s["ifeval"]},
            "heldout_nll": s.get("heldout_nll")}
    json.dump(summary, open(a.out, "w"), indent=1)
    open(a.tex, "w").write(tex(res))
    print(open(a.tex).read())


if __name__ == "__main__":
    main()
