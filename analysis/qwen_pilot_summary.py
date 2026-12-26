"""Continual-pretraining pilot (npscale.qwen_pilot): Qwen3-1.7B-Base as released (arm C) against the same
model up-trained on 1B FineWeb-Edu tokens that contain the FineWeb store (arm A, qwen3_1.7B_cpt1B).

Plain validation NLL (256 windows per set, logged by qwen_pilot cpt before and after training), MoRS
(bma_all) test-half NLL change with the 20M- and 100M-token FineWeb stores (baselines_s*.json), PopQA
accuracy (facts.json), zero-shot tasks (tasks.json) and tasks after fine-tuning with documents
(tasks_sftdoc.json), each with the 20M FineWeb and Wikipedia stores. Group changes average the tasks'
changes; their interval combines the per-task bootstrap intervals as independent.

    python analysis/qwen_pilot_summary.py
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = (("base", "qwen3_1.7B_base"), ("cpt", "qwen3_1.7B_cpt1B"))
GROUPS = {"knowledge": ("arc_easy", "sciq", "openbookqa"), "commonsense": ("hellaswag", "piqa", "winogrande")}
STORES = ("fineweb", "wikipedia")
M = "bma_all"


def load(run, f):
    return json.load(open(os.path.join(ROOT, "runs", run, f)))


def plain_nll():
    vals = [r["val"] for r in map(json.loads, open(os.path.join(ROOT, "runs", "qwen3_1.7B_cpt1B", "metrics.jsonl")))
            if "val" in r]
    return {"base": vals[0], "cpt": vals[-1]}


def ci_item(d):
    return {"diff": d["diff"], "ci95": d["ci95"], "sig": d["ci95"][0] > 0 or d["ci95"][1] < 0}


def group(items):
    diff = sum(d["diff"] for d in items) / len(items)
    se = math.sqrt(sum(((d["ci95"][1] - d["ci95"][0]) / 3.92 / len(items)) ** 2 for d in items))
    return {"diff": diff, "ci95": [diff - 1.96 * se, diff + 1.96 * se], "sig": abs(diff) > 1.96 * se}


def arm(run):
    out = {"mors": {}, "facts": {}, "tasks": {}, "tasks_sft": {}}
    for s in ("20M", "100M"):
        sl = load(run, f"baselines_s{s}.json")["methods"]["exact"]["slices"]
        for ev in ("fineweb_val", "wikipedia_val"):
            out["mors"][f"{ev}/fineweb{s}"] = {"none": sl[f"{ev}__fineweb"]["nll"]["none"],
                                               **ci_item(sl[f"{ev}__fineweb"]["minus_none"][M])}
    f = load(run, "facts.json")["stores"]
    out["facts"] = {"none": f["fineweb"]["acc"]["none"],
                    **{st: ci_item(f[st]["acc_minus_none"][M]) for st in STORES}}
    for key, fn in (("tasks", "tasks.json"), ("tasks_sft", "tasks_sftdoc.json")):
        t = load(run, fn)["tasks"]
        for g, names in GROUPS.items():
            out[key][g] = {"none": sum(t[n]["fineweb"]["score"]["none"] for n in names) / len(names),
                           **{st: group([t[n][st]["minus_none"][M] for n in names]) for st in STORES}}
        out[key]["per_task"] = {n: {"none": v["fineweb"]["score"]["none"],
                                    **{st: v[st]["minus_none"][M]["diff"] for st in STORES}} for n, v in t.items()}
    return out


def fmt(d, scale=1.0, nd=3):
    s = f"{d['diff'] * scale:+.{nd}f}"
    return f"${s}^*$" if d["sig"] else f"${s}$"


def main():
    res = {"plain_nll": plain_nll(), **{a: arm(r) for a, r in ARMS}}
    b, c = res["base"], res["cpt"]
    p = res["plain_nll"]
    rows = []
    for ev, name in (("fineweb_val", "FineWeb"), ("wikipedia_val", "Wikipedia"), ("code_val", "Code")):
        rows.append(f"Val NLL ($\\downarrow$) & {name} & {p['base'][ev]:.3f} & {p['cpt'][ev]:.3f} \\\\")
    for ev, name in (("fineweb_val", "FineWeb"), ("wikipedia_val", "Wikipedia")):
        rows.append("\\midrule")
        k20, k100 = f"{ev}/fineweb20M", f"{ev}/fineweb100M"
        rows.append(f"{name} NLL ($\\downarrow$) & alone & {b['mors'][k20]['none']:.3f} & {c['mors'][k20]['none']:.3f} \\\\")
        rows.append(f" & + FW 20M & {b['mors'][k20]['none'] + b['mors'][k20]['diff']:.3f} & {c['mors'][k20]['none'] + c['mors'][k20]['diff']:.3f} \\\\")
        rows.append(f" & + FW 100M & {b['mors'][k100]['none'] + b['mors'][k100]['diff']:.3f} & {c['mors'][k100]['none'] + c['mors'][k100]['diff']:.3f} \\\\")
    rows.append("\\midrule")
    rows.append(f"PopQA (\\%, $\\uparrow$) & alone & {100 * b['facts']['none']:.1f} & {100 * c['facts']['none']:.1f} \\\\")
    for st, name in (("fineweb", "FineWeb"), ("wikipedia", "Wikipedia")):
        vb = 100 * (b["facts"]["none"] + b["facts"][st]["diff"])
        vc = 100 * (c["facts"]["none"] + c["facts"][st]["diff"])
        rows.append(f" & + {name} & {vb:.1f} & {vc:.1f} \\\\")
    for key, label in (("tasks", "Zero-shot"), ("tasks_sft", "Fine-tuned")):
        for g in GROUPS:
            rows.append("\\midrule")
            rows.append(f"{label}, {g} (\\%, $\\uparrow$) & alone & {100 * b[key][g]['none']:.1f} & {100 * c[key][g]['none']:.1f} \\\\")
            for st, name in (("fineweb", "FineWeb"), ("wikipedia", "Wikipedia")):
                vb = 100 * (b[key][g]["none"] + b[key][g][st]["diff"])
                vc = 100 * (c[key][g]["none"] + c[key][g][st]["diff"])
                rows.append(f" & + {name} & {vb:.1f} & {vc:.1f} \\\\")
    tex = ["\\newcommand{\\TabCptBody}{%", *rows, "}"]
    macros = {
        "CptFwGainBase": f"{-b['mors']['fineweb_val/fineweb20M']['diff']:.3f}",
        "CptFwGainCpt": f"{-c['mors']['fineweb_val/fineweb20M']['diff']:.3f}",
        "CptKnowBase": f"{100 * b['tasks']['knowledge']['fineweb']['diff']:.1f}",
        "CptKnowCpt": f"{100 * c['tasks']['knowledge']['fineweb']['diff']:.1f}",
    }
    tex += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    open(os.path.join(ROOT, "paper", "qwen_cpt_tables.tex"), "w").write("\n".join(tex) + "\n")
    json.dump(res, open(os.path.join(ROOT, "analysis", "qwen_pilot_summary.json"), "w"), indent=1)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
