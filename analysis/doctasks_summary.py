"""Knowledge and commonsense tasks with more and with longer documents: accuracy change (points)
against each model's own no-retrieval accuracy, averaged over r20M, r85M and r300M, with the item
bootstrap of tasks_summary. Settings: the 512-token models with 16 documents (tasks_nsr) or 64
(tasks_K64), and the models continued on 2048-token sequences (rt2B_*_s0_ctx2k) with 256- or
1024-token documents (tasks_L256, tasks_L1024).

    python analysis/doctasks_summary.py
"""
import argparse
import json
import os

import numpy as np

from tasks_summary import GROUPS, ROOT, boot_mean

SIZES = ("r20M", "r85M", "r300M")
COLS = [(g, st) for g in ("knowledge", "commonsense") for st in ("fineweb", "wikipedia")]
# key: (run suffix, results tag, label, reference key for the starred comparison)
SETTINGS = {"K16": ("", "tasks_nsr", "16 documents of 256 tokens", None),
            "K64": ("", "tasks_K64", "64 documents of 256 tokens", "K16"),
            "L256": ("_ctx2k", "tasks_L256", "16 documents of 256 tokens", None),
            "L1024": ("_ctx2k", "tasks_L1024", "16 documents of 1024 tokens", "L256")}
ARMS = (("ralm_top1", "RALM"), ("bma_all", "\\method{}"))


def items(key):
    suf, tag, _, _ = SETTINGS[key]
    out = []
    for s in SIZES:
        p = os.path.join(ROOT, "runs", f"rt2B_{s}_s0{suf}", f"{tag}_items.npz")
        if not os.path.exists(p):
            return None
        out.append(np.load(p))
    return out


def summarize(n_boot):
    res = {}
    z = {k: items(k) for k in SETTINGS}
    for key, (_, _, label, ref) in SETTINGS.items():
        if z[key] is None:
            continue
        row = {"label": label, "cells": {}}
        for g, st in COLS:
            tasks = GROUPS[g]
            cell = {"none": float(100 * np.mean([zz[f"{t}__{st}__none"].mean() for zz in z[key] for t in tasks]))}
            for arm, _ in ARMS:
                gain = lambda zs: [100 * np.mean([zz[f"{t}__{st}__{arm}"] - zz[f"{t}__{st}__none"] for zz in zs], 0)
                                   for t in tasks]
                cell[arm] = boot_mean(gain(z[key]), n_boot)
                if ref and z[ref] is not None:
                    cell[arm + "_vs_ref"] = boot_mean([a - b for a, b in zip(gain(z[key]), gain(z[ref]))], n_boot)
            row["cells"][f"{g}__{st}"] = cell
        res[key] = row
    return res


def fmt(v):
    s = f"{v['diff']:+.1f}".replace("-", "$-$")
    return s


def star(v):
    return "$^*$" if v and v["ci95"][0] * v["ci95"][1] > 0 else ""


def tex(res):
    lines = []
    for block, keys in (("512-token models", ("K16", "K64")), ("2048-token models", ("L256", "L1024"))):
        keys = [k for k in keys if k in res]
        if not keys:
            continue
        if lines:
            lines.append(r"\midrule")
        none = [f"{res[keys[0]]['cells'][f'{g}__{st}']['none']:.1f}" for g, st in COLS]
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{block}}}}} \\\\")
        lines.append("No retrieval (accuracy) & " + " & ".join(none) + r" \\")
        for arm, name in ARMS:
            for k in keys:
                if arm == "ralm_top1" and k == "K64":
                    continue
                label = res[k]["label"]
                if arm == "ralm_top1":
                    label = label.replace("16 documents", "top-1 document").replace("documents", "document")
                cells = [fmt(res[k]["cells"][f"{g}__{st}"][arm]) + star(res[k]["cells"][f"{g}__{st}"].get(arm + "_vs_ref"))
                         for g, st in COLS]
                lines.append(f"{name}, {label} & " + " & ".join(cells) + r" \\")
    return "\\newcommand{\\TabDocTasksBody}{%\n" + "\n".join(lines) + "\n}\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "doctasks_summary.json"))
    p.add_argument("--tex", default=os.path.join(ROOT, "paper", "doctasks_tables.tex"))
    a = p.parse_args()
    res = summarize(a.n_boot)
    json.dump(res, open(a.out, "w"), indent=1)
    open(a.tex, "w").write(tex(res))
    for k, r in res.items():
        print(k, json.dumps({c: {kk: (round(v, 1) if isinstance(v, float) else round(v["diff"], 2))
                                 for kk, v in cell.items()} for c, cell in r["cells"].items()}))


if __name__ == "__main__":
    main()
