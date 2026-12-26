"""LaTeX macros and table bodies of the paper, from the result files (missing ones become "--").

Writes paper/numbers.tex, which paper/main.tex inputs. Run after analysis/fit_scaling.py and
analysis/cost_frontier.py:

    python analysis/paper_tables.py --out paper/numbers.tex
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.fit_scaling import best_method  # noqa: E402

SIZES = ("r20M", "r40M", "r85M", "r150M", "r300M", "r1B")
STORE = {"s20M": 2e7, "s100M": 1e8, "s400M": 4e8, "s2B": 2e9, "s4B": 4e9}
TUNED = ("knn_fixed_in_domain", "knn_adaptive", "ralm_top1+knn_fixed")
ARM_TEX = {"none": "No retrieval", "knn_fixed": "kNN-LM, fixed $\\lambda$", "knn_fixed_in_domain":
           "kNN-LM, $\\lambda$ tuned on test text (oracle)", "knn_adaptive": "kNN-LM, adaptive $\\lambda$",
           "ralm_top1": "RALM, top-1 document", "ralm_top1+knn_fixed": "RALM + kNN-LM",
           "bma_knn": "\\method{}, kNN-LMs only", "bma_docs+knn": "\\method{}, documents + kNN-LMs",
           "bma_all": "\\textbf{\\method{} (ours)}"}
# (test text, datastore) of each evaluation; tables show them as two header rows or two columns
SLICE_TEX = {"fineweb_val__fineweb": ("FineWeb", "FineWeb"), "wikipedia_val__wikipedia": ("Wikipedia", "Wikipedia"),
             "wikipedia_val__fineweb": ("Wikipedia", "FineWeb"), "fineweb_val__wikipedia": ("FineWeb", "Wikipedia"),
             "fineweb_in_store__fineweb": ("Store's own text", "FineWeb")}
SHORT = {"FineWeb": "FW", "Wikipedia": "Wiki", "Code": "Code"}


def two_row_head(pairs, lead=""):
    """Header rows "Test text" and "Datastore" over evaluation columns, given (text, store) pairs."""
    return (f"{lead}Test text & " + " & ".join(t for t, _ in pairs) + " \\\\\n"
            f"{lead}Datastore & " + " & ".join(st for _, st in pairs))


def load(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p)) if os.path.exists(p) else None


def probes(m):
    return re.search(r"\d+", m).group()


def plain_label(arm):
    return ARM_TEX[arm].replace("\\textbf{", "").rstrip("}")


def tok(S):
    return f"{S / 1e9:g}B" if S >= 1e9 else f"{S / 1e6:g}M"


def ci(x, d=3):
    return f"${x['diff']:+.{d}f}$ {{\\scriptsize [{x['ci95'][0]:+.{d}f}, {x['ci95'][1]:+.{d}f}]}}"


def cells():
    """(run, size, seed, tag, method, slices) for every baselines file of the 2B-trained ladder."""
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs/rt2B_*_s*/baselines_s*.json"))):
        m = re.fullmatch(r"rt2B_(r\d+M)_s(\d)", os.path.basename(os.path.dirname(p)))
        tag = re.fullmatch(r"baselines_(s\w+?)\.json", os.path.basename(p)).group(1)
        if not m or not (tag in STORE or tag == "sx2B"):
            continue
        res = json.load(open(p))["methods"]
        meth = best_method(res)
        out.append((f"rt2B_{m.group(1)}_s{m.group(2)}", m.group(1), int(m.group(2)), tag, meth,
                    res[meth]["slices"]))
    return out


def gate(all_cells):
    """Per held-out slice: bma_all minus its closest tuned baseline (largest difference)."""
    rows, mem = [], []
    for run, size, seed, tag, meth, sl in all_cells:
        for name, v in sl.items():
            b = v["bma_minus_tuned"]["bma_all"]
            if "in_store" in name:
                mem.append(b["knn_adaptive"]["diff"])
                continue
            k, x = max(((t, b[t]) for t in TUNED if t in b), key=lambda t: t[1]["diff"])
            rows.append({"run": run, "size": size, "seed": seed, "tag": tag, "method": meth, "slice": name,
                         "closest": k, "diff": x["diff"], "hi": x["ci95"][1]})
    return rows, mem


def plain_fit():
    pts = {}
    for p in glob.glob(os.path.join(ROOT, "runs/rt2B_r*_s*/results.json")):
        if not re.fullmatch(r"rt2B_r\d+[MB]_s\d", os.path.basename(os.path.dirname(p))):
            continue
        r = json.load(open(p))
        pts.setdefault(r["n_nonemb"], []).append(r["fw_all"])
    N = np.array(sorted(pts))
    L = np.array([np.mean(pts[n]) for n in N])
    f = lambda n, E, A, a: E + A * (n / 1e7) ** -a  # noqa: E731
    p, c = curve_fit(f, N, L, p0=[2.5, 1, 0.3], maxfev=20000)
    return {"E": p[0], "A": p[1], "alpha": p[2], "alpha_sd": float(np.sqrt(c[2, 2])),
            "max_resid": float(np.abs(L - f(N, *p)).max()), "n_sizes": len(N),
            "n_models": sum(len(v) for v in pts.values())}


def main_table(lines):
    r = load("runs/rt2B_r85M_s0/baselines_s20M.json")
    if not r:
        return
    sl = r["methods"]["exact"]["slices"]
    names = [s for s in SLICE_TEX if s in sl]
    arms = ("none", "knn_fixed", "knn_fixed_in_domain", "knn_adaptive", "ralm_top1", "ralm_top1+knn_fixed",
            "bma_docs+knn", "bma_all")
    best = {s: min(sl[s]["nll"][a] for a in arms if a != "none") for s in names}
    body = []
    for a in arms:
        vals = [f"\\textbf{{{sl[s]['nll'][a]:.3f}}}" if abs(sl[s]["nll"][a] - best[s]) < 5e-4 else
                f"{sl[s]['nll'][a]:.3f}" for s in names]
        body.append(f"{ARM_TEX[a]} & " + " & ".join(vals) + " \\\\")
    body.append("\\midrule")
    for t in TUNED:
        body.append(f"\\method{{}} $-$ {plain_label(t)} & " + " & ".join(
            ci(sl[s]["bma_minus_tuned"]["bma_all"][t]) for s in names) + " \\\\")
    lines.append("\\newcommand{\\TabMainHead}{" + two_row_head([SLICE_TEX[s] for s in names]) + "}")
    lines.append("\\newcommand{\\TabMainCols}{" + "c" * len(names) + "}")
    lines.append("\\newcommand{\\TabMainBody}{\n" + "\n".join(body) + "\n}")


def gate_tables(lines, rows, mem):
    n_pass = sum(r["hi"] < 0 for r in rows)
    lines += [f"\\newcommand{{\\GateCells}}{{{len({(r['run'], r['tag']) for r in rows})}}}",
              f"\\newcommand{{\\GateSlices}}{{{len(rows)}}}", f"\\newcommand{{\\GatePass}}{{{n_pass}}}",
              f"\\newcommand{{\\GateMinMargin}}{{{-max(r['diff'] for r in rows):.4f}}}",
              f"\\newcommand{{\\GateMaxMargin}}{{{-min(r['diff'] for r in rows):.3f}}}",
              f"\\newcommand{{\\MemCostMin}}{{{min(mem):.3f}}}", f"\\newcommand{{\\MemCostMax}}{{{max(mem):.3f}}}"]
    body = []
    for key in sorted({(r["size"], r["seed"], r["tag"]) for r in rows},
                      key=lambda k: (SIZES.index(k[0]), k[1], STORE.get(k[2], 2.5e9))):
        rs = [r for r in rows if (r["size"], r["seed"], r["tag"]) == key]
        store = "2B unseen" if key[2] == "sx2B" else tok(STORE[key[2]])
        m = rs[0]["method"]
        search = "Exact" if m == "exact" else f"IVF-PQ, {probes(m)} probes" + (", re-scored" if "_r" in m else "")
        body.append(f"{key[0]} & {key[1]} & {store} & {search} & {len(rs)} & "
                    f"${-max(r['diff'] for r in rs):.4f}$ & ${-min(r['diff'] for r in rs):.4f}$ & "
                    f"${max(r['hi'] for r in rs):+.4f}$ \\\\")
    lines.append("\\newcommand{\\TabGateBody}{\n" + "\n".join(body) + "\n}")


def grid_table(lines, fit):
    if not fit:
        return
    par, g = fit["parametric"], fit["gain"]
    lines += [f"\\newcommand{{\\FitBeta}}{{{g['beta']:.2f}}}", f"\\newcommand{{\\FitGamma}}{{{g['gamma']:.2f}}}",
              f"\\newcommand{{\\FitRMSE}}{{{g['rmse_log']:.3f}}}", f"\\newcommand{{\\FitCells}}{{{g['n_cells']}}}",
              f"\\newcommand{{\\FitAlphaCells}}{{{par['alpha']:.2f}}}", f"\\newcommand{{\\FitE}}{{{par['E']:.2f}}}"]
    cols = [S for S in STORE.values()]
    lines.append("\\newcommand{\\TabGridHead}{" + " & ".join(f"{tok(S)}" for S in cols) + "}")
    # equivalent sizes above the largest plain model extrapolate its law (dagger); beyond 10x it
    # the law is too close to its fitted floor E to give a usable N' (omitted, double dagger)
    n_max = max(b["N"] for b in fit["baseline"].values())
    body = []
    for size in SIZES:
        row = []
        for S in cols:
            c = next((x for x in fit["cells"] if x["size"] == size and x["S"] == S), None)
            if c is None:
                row.append("--")
                continue
            if c["equivalent_params"] > 10 * n_max:
                row.append(f"{c['gain']:.3f} (--)$^{{\\ddagger}}$")
            else:
                sup = "$^{\\dagger}$" if c["equivalent_params"] > n_max else ""
                row.append(f"{c['gain']:.3f} ({c['param_multiplier']:.1f}$\\times$){sup}")
        b = fit["baseline"].get(size)
        body.append(f"{size} & {b['N'] / 1e6:.0f}M & {b['nll']:.3f} & " + " & ".join(row) + " \\\\")
    lines.append("\\newcommand{\\TabGridBody}{\n" + "\n".join(body) + "\n}")
    head = {c["size"]: c for c in fit["cells"] if c["S"] == 2e9}
    if "r85M" in head and "r300M" in fit["baseline"]:
        lines += [f"\\newcommand{{\\HeadSmallNLL}}{{{head['r85M']['nll']:.3f}}}",
                  f"\\newcommand{{\\HeadLargeNLL}}{{{fit['baseline']['r300M']['nll']:.3f}}}",
                  f"\\newcommand{{\\HeadMult}}{{{head['r85M']['param_multiplier']:.1f}}}"]


def heldout_table(lines):
    body = []
    for size in SIZES:
        a, b = (load(f"runs/rt2B_{size}_s0/baselines_{t}.json") for t in ("s2B", "sx2B"))
        if not (a and b):
            continue
        sa, sb = a["methods"][best_method(a["methods"])]["slices"], b["methods"][best_method(b["methods"])]["slices"]
        for ev, lab in (("fineweb_val", "FineWeb"), ("wikipedia_val", "Wikipedia")):
            x, y = sa[f"{ev}__fineweb2B"]["nll"], sb[f"{ev}__fineweb_extra2B"]["nll"]
            body.append(f"{size} & {lab} & {x['none']:.3f} & {x['knn_adaptive']:.3f} & {y['knn_adaptive']:.3f} & "
                        f"{x['bma_all']:.3f} & \\textbf{{{y['bma_all']:.3f}}} \\\\")
    lines.append("\\newcommand{\\TabHeldoutBody}{\n" + "\n".join(body) + "\n}")


def facts_table(lines):
    body, src = [], "2B"
    runs = [f"rt2B_{s}_s0" for s in SIZES if load(f"runs/rt2B_{s}_s0/facts.json")]
    if not runs:
        runs, src = [f"rt_param_{s}" for s in ("r20M", "r40M", "r85M") if load(f"runs/rt_param_{s}/facts.json")], "400M"
    for run in runs:
        r = load(f"runs/{run}/facts.json")
        for s, v in r["stores"].items():
            d = v["acc_minus_none"]
            store = {"fineweb": "FineWeb", "wikipedia": "Wikipedia"}.get(s, s)
            body.append(f"{re.search(r'r[0-9]+[MB]', run).group()} & {store} & {100 * v['acc']['none']:.1f} & "
                        f"${100 * d['ralm_top1']['diff']:+.1f}$ & ${100 * d['knn_adaptive']['diff']:+.1f}$ & "
                        f"${100 * d['bma_docs+knn']['diff']:+.1f}$ & "
                        f"$\\mathbf{{{100 * d['bma_all']['diff']:+.1f}}}$ {{\\scriptsize [{100 * d['bma_all']['ci95'][0]:+.1f}, "
                        f"{100 * d['bma_all']['ci95'][1]:+.1f}]}} \\\\")
    lines.append(f"\\newcommand{{\\FactsTrainTokens}}{{{src}}}")
    lines.append("\\newcommand{\\TabFactsBody}{\n" + "\n".join(body) + "\n}")


def code_table(lines):
    """Per model of the 2B ladder (once any has finished): code text with the code store, and the
    mismatched swaps; otherwise the single rt_param_r20M table by method."""
    ladder = [(s, r) for s in SIZES if (r := load(f"runs/rt2B_{s}_s0/baselines_code.json"))]
    if ladder:
        arms = ("none", "knn_fixed", "knn_adaptive", "ralm_top1", "bma_all")
        body = []
        for size, r in ladder:
            sl = r["methods"][best_method(r["methods"])]["slices"]
            cc, fc, cf = (sl[k]["nll"] for k in ("code_val__code", "fineweb_val__code", "code_val__fineweb"))
            best = min(cc[a] for a in arms[1:])
            cells = [f"\\textbf{{{cc[a]:.3f}}}" if cc[a] == best else f"{cc[a]:.3f}" for a in arms]
            body.append(f"{size} & " + " & ".join(cells) + f" & {cf['none']:.3f} & {cf['bma_all']:.3f}"
                        f" & {fc['none']:.3f} & {fc['bma_all']:.3f} \\\\")
        lines.append("\\def\\CodeTrainTokens{2B}")
        lines.append("\\newcommand{\\TabCodeBody}{\n" + "\n".join(body) + "\n}")
        return
    r = load("runs/rt_param_r20M/baselines_code.json")
    if not r:
        return
    sl = r["methods"]["exact"]["slices"]
    names = {"code_val__code": "Code / Code", "code_val__fineweb": "Code / FW", "fineweb_val__code": "FW / Code"}
    arms = ("none", "knn_fixed", "knn_adaptive", "ralm_top1", "bma_docs+knn", "bma_all")
    body = [f"{ARM_TEX[a]} & " + " & ".join(f"{sl[s]['nll'][a]:.3f}" for s in names) + " \\\\" for a in arms]
    lines.append("\\def\\CodeTrainTokens{400M}")
    lines.append("\\newcommand{\\TabCodeBody}{\n" + "\n".join(body) + "\n}")


def ann_table(lines):
    sw, bl = load("runs/rt2B_r40M_s0/sweep_s400M.json"), load("runs/rt2B_r40M_s0/baselines_s400M.json")
    if not (sw and bl):
        return
    order = sorted(bl["methods"], key=lambda m: (m != "exact", int(re.search(r"\d+", m).group()) if m != "exact" else 0,
                                                "_r" in m))
    body = []
    for m in order:
        n = bl["methods"][m]["slices"]["fineweb_val__fineweb"]["nll"]
        lab = "Exact" if m == "exact" else f"IVF-PQ, {probes(m)} probes" + (", re-scored" if "_r" in m else "")
        body.append(f"{lab} & {sw['methods'][m]['search_flops_per_query'] / 1e6:,.0f} & {n['knn_adaptive']:.4f} & "
                    f"{n['bma_all']:.4f} \\\\")
    lines.append("\\newcommand{\\TabAnnBody}{\n" + "\n".join(body) + "\n}")


def cost_table(lines):
    r = load("analysis/cost_frontier_2B.json")
    if not r:
        return
    pick = []
    for size in SIZES:
        pick += [x for x in r["rows"] if x["run"] == f"rt2B_{size}_s0" and x["arm"] == "none"][:1]
    for size in ("r20M", "r40M", "r85M"):
        for m, arm in (("ivfpq16", "knn_adaptive"), ("ivfpq256", "knn_adaptive"), ("ivfpq256", "bma_all")):
            pick += [x for x in r["rows"] if x["run"] == f"rt2B_{size}_s0" and x["store"] == "s2B"
                     and x["method"] == m and x["arm"] == arm][:1]
    body = []
    for i, x in enumerate(pick):
        size = x["run"].split("_")[1]
        if x["arm"] == "none":
            lab = f"{size} & No retrieval & --"
        else:
            if pick[i - 1]["arm"] == "none" or pick[i - 1]["run"] != x["run"]:
                body.append("\\midrule")
            meth = {"knn_adaptive": "kNN-LM, adaptive $\\lambda$", "bma_all": "\\method{} (ours)"}[x["arm"]]
            lab = f"{size} & {meth} & {probes(x['method'])}"
        body.append(f"{lab} & {x['gflops']:,.0f} & {x['ms']:,.0f} & {x['bytes'] / 1e9:,.1f} & {x['nll']:.3f} \\\\")
    lines.append("\\newcommand{\\TabCostBody}{\n" + "\n".join(body) + "\n}")


SKIP_COLS = (0, 1, 3, 5, 6)


def skip_table(lines, method="ivfpq16"):
    """Adaptive kNN-LM on FineWeb test text when the search is skipped at the most confident tokens
    (entropy gate; thresholds set on the FineWeb tuning half), per model and streamed store."""
    body, cost10 = [], []
    for tag in ("s2B", "s4B"):
        if body:
            body.append("\\midrule")
        for size in SIZES:
            r = load(f"runs/rt2B_{size}_s0/skip_{tag}.json")
            if not r or method not in r["methods"]:
                continue
            sl = next(k for k in r["methods"][method]["slices"] if k.startswith("fineweb_val__"))
            rows = r["methods"][method]["slices"][sl]
            c = rows["entropy"]
            cost10.append(c[1]["nll"]["knn_adaptive"] - c[0]["nll"]["knn_adaptive"])
            cells = " & ".join(f"{c[i]['nll']['knn_adaptive']:.3f}" for i in SKIP_COLS)
            body.append(f"{size} & {tok(STORE[tag])} & {rows['none']:.3f} & {cells} \\\\")
    if not body:
        return
    lines.append("\\newcommand{\\TabSkipBody}{\n" + "\n".join(body) + "\n}")
    lines.append(f"\\newcommand{{\\SkipTenMax}}{{{max(cost10):.3f}}}")
    lines.append("\\newcommand{\\TabSkipHead}{" + " & ".join(f"{int(100 * x)}\\%" for x in
                 (0.0, 0.1, 0.3, 0.5, 0.6)) + "}")


ABLATION = (("knn_adaptive", "kNN-LM, adaptive $\\lambda$, alone"),
            ("bma_knn", "No retrieval + fixed-$\\lambda$ kNN-LMs"),
            ("bma_docs+knn", "No retrieval + documents + fixed-$\\lambda$ kNN-LMs"),
            ("bma_docs+adaptive", "Documents + adaptive-$\\lambda$ kNN-LM"),
            ("bma_all", "\\textbf{All strategies (ours)}"))
ABLATION_GROUPS = (("FW", lambda sl: sl.startswith("fineweb_val__fineweb")),
                   ("Wiki", lambda sl: sl == "wikipedia_val__wikipedia"),
                   ("Code", lambda sl: sl == "code_val__code"))
SINGLES = ("none", "knn_fixed", "knn_fixed_in_domain", "knn_adaptive", "ralm_top1", "ralm_top1+knn_fixed")


def method_evidence(lines, alpha=0.01, T=193):
    """Every held-out slice of every 2B-ladder baselines file (each model, store and search setting):
    the averaging against the plain model and the best single strategy, the hypothesis-set ablation,
    and the fixed-share bound against the plain model."""
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "rt2B_*", "baselines_*.json"))):
        r = json.load(open(f))
        for m in r["methods"].values():
            rows += [(sl, v["nll"]) for sl, v in m["slices"].items() if "in_store" not in sl]
    if not rows:
        return
    vs_plain = lambda arm: np.array([n[arm] - n["none"] for _, n in rows])
    best = np.array([n["bma_all"] - min(n[s] for s in SINGLES if s in n) for _, n in rows])
    lines += [f"\\newcommand{{\\SafeSlices}}{{{len(rows)}}}",
              f"\\newcommand{{\\SafeMax}}{{{vs_plain('bma_all').max():.3f}}}",
              f"\\newcommand{{\\BestSingleMax}}{{{best.max():.3f}}}",
              f"\\newcommand{{\\BestSingleMean}}{{{-best.mean():.3f}}}"]
    for arm, name in (("knn_fixed", "Knn"), ("ralm_top1", "Ralm"), ("knn_adaptive", "Adapt")):
        x = vs_plain(arm)
        lines += [f"\\newcommand{{\\{name}WorstPlain}}{{{x.max():.3f}}}",
                  f"\\newcommand{{\\{name}WorseN}}{{{int((x > 0.001).sum())}}}"]
    # prior weight of the plain model: (1 - w_adaptive) / 4, smallest at w_adaptive = 0.5
    bound = (np.log(8) + (T - 1) * -np.log1p(-alpha)) / T
    lines.append(f"\\newcommand{{\\BoundPlain}}{{{bound:.3f}}}")
    body = []
    for arm, label in ABLATION:
        cells = []
        for _, sel in ABLATION_GROUPS:
            d = [n[arm] - n["bma_all"] for sl, n in rows if sel(sl) and arm in n]
            cells.append(f"{np.mean(d):+.3f}" if d else "--")
        body.append(f"{label} & " + " & ".join(cells) + f" & {vs_plain(arm).max():+.3f} \\\\")
    lines.append("\\newcommand{\\TabAblationBody}{\n" + "\n".join(body) + "\n}")
    for name, sel in ABLATION_GROUPS:
        lines.append(f"\\newcommand{{\\Ablation{name}N}}{{{sum(1 for sl, _ in rows if sel(sl))}}}")


FEATURE_TEX = ("$H_t$", "$\\log p^{\\max}_t$", "$\\log(d^{(1)}_t/m)$", "$\\log(\\bar d_t/m)$", "$u_t$")


def adaptive_tables(lines):
    """Adaptive kNN-LM: mean test NLL over the 2B ladder by feature subset, and r85M's learned weights."""
    r = load("analysis/adaptive_features.json")
    if not r:
        return
    cols = (("fineweb_val__fineweb", "FW / FW"), ("wikipedia_val__wikipedia", "Wiki / Wiki"),
            ("code_val__code", "Code / Code"))
    arms = (("none", "No retrieval"), ("knn_fixed", "kNN-LM, fixed $\\lambda$"),
            ("lm", "Adaptive $\\lambda$, model features"), ("neighbours", "Adaptive $\\lambda$, neighbour features"),
            ("all", "Adaptive $\\lambda$, all five features"), ("bma_all", "\\method{} (ours)"))
    body = []
    for arm, label in arms:
        cells = [np.mean([v[sl][arm] for v in r["runs"].values() if sl in v]) for sl, _ in cols]
        body.append(f"{label} & " + " & ".join(f"{c:.3f}" for c in cells) + " \\\\")
    lines.append("\\newcommand{\\TabAdaptiveBody}{\n" + "\n".join(body) + "\n}")
    w = r["runs"]["rt2B_r85M_s0"]["weights"]["s20M"]["all"]["w"]
    lines.append("\\newcommand{\\AdaptiveWeights}{$w_0=" + f"{w[0]:.2f}$, " +
                 ", \\allowbreak ".join(f"{t}~${x:+.2f}$" for t, x in zip(FEATURE_TEX, w[1:])) + "}")


NSR_SLICES = (("s20M", "fineweb_val__fineweb", ("FineWeb", "FineWeb")),
              ("s20M", "fineweb_val__wikipedia", ("FineWeb", "Wikipedia")),
              ("s20M", "wikipedia_val__fineweb", ("Wikipedia", "FineWeb")),
              ("s20M", "wikipedia_val__wikipedia", ("Wikipedia", "Wikipedia")),
              ("code", "code_val__code", ("Code", "Code")), ("code", "code_val__fineweb", ("Code", "FineWeb")),
              ("code", "fineweb_val__code", ("FineWeb", "Code")),
              ("s100M", "fineweb_val__fineweb", ("FineWeb", "FineWeb 100M")),
              ("s100M", "wikipedia_val__fineweb", ("Wikipedia", "FineWeb 100M")))
NSR_ARMS = ("none", "knn_fixed", "knn_adaptive", "ralm_top1", "nsr", "bma_all", "bma_all+nsr")
NSR_ABL = (("nomatch: nsr", "match"), ("knnweights: nsr", "weights"), ("nogen: nsr", "gen"),
           ("fixedgate: nsr", "gate"), ("noretrieval: nsr", "retrieval"),
           ("memorized prior noinstore - noprior: nsr", "in-store queries"))
NSR_PRIORS = (("seed1", "Seed 1"), ("seed2", "Seed 2"), ("seed3", "Seed 3"),
              ("noprior", "No augmentation"), ("noprior1", "No augmentation, seed 1"),
              ("subsampleonly", "Subsampling only"), ("corruptonly", "Corruption only"),
              ("topic", "+ single-topic stores"), ("shift", "+ shifted in-store queries"),
              ("hist", "+ hit history"), ("histnoprior", "+ hit history, no augm."),
              ("noinstore", "No in-store queries"), ("noinstore1", "No in-store queries, seed 1"))


def nsr_tables(lines, base="nsr_r20M"):
    """Neighbor-set reader: test-half NLL of every arm per slice (text / store) and paired
    differences of its ablations (positive: the component helps; * 95% interval excludes zero)."""
    cmp_ = load("runs/nsr_compare.json")
    if not cmp_:
        return
    body, abl, wins = [], [], 0
    for tag, sl, lab in NSR_SLICES:
        f = os.path.join(ROOT, f"runs/{base}/windows_{tag}.npz")
        fam = os.path.join(ROOT, f"runs/{base}_multipriorsclean/windows_{tag}.npz")
        if not os.path.exists(f):
            continue
        z, ms = np.load(f), f"exact__{sl}"
        vals = [float(z[f"{ms}__{arm}"].mean()) for arm in NSR_ARMS]
        vals.append(float(np.load(fam)[f"{ms}__bma_all+nsrs"].mean()) if os.path.exists(fam) else float("nan"))
        best = int(np.nanargmin(vals))
        body.append(f"{lab[0]} & {lab[1]} & " + " & ".join((f"\\textbf{{{v:.3f}}}" if i == best else f"{v:.3f}")
                                             for i, v in enumerate(vals)) + " \\\\")
        row = cmp_.get(f"{tag}/{ms}", {}).get("ablations", {})
        cells = []
        for key, _ in NSR_ABL:
            x = row.get(key)
            if not x:
                cells.append("--")
                continue
            d, (lo, hi) = x["diff"], x["ci95"]
            sig = lo > 0 or hi < 0
            wins += sig and d > 0
            cells.append(f"{d:+.3f}" + ("$^*$" if sig else ""))
        abl.append(f"{lab[0]} & {lab[1]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\TabNsrBody}{\n" + "\n".join(body) + "\n}")
    lines.append("\\newcommand{\\TabNsrAblBody}{\n" + "\n".join(abl) + "\n}")
    lines.append(f"\\newcommand{{\\NsrAblWins}}{{{wins}}}")
    prior = []
    for v, lab in NSR_PRIORS:
        cells = []
        for tag, sl, _ in NSR_SLICES:
            x = cmp_.get(f"{tag}/exact__{sl}", {}).get("ablations", {}).get(f"{v}: nsr")
            sig = x and (x["ci95"][0] > 0 or x["ci95"][1] < 0)
            cells.append(f"{x['diff']:+.3f}" + ("$^*$" if sig else "") if x else "--")
        prior.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    multi = []
    for key, lab in (("multiseeds: bma_all+nsrs - bma_all+nsr", "4 seeds"),
                     ("multipriorsclean: bma_all+nsrs - bma_all+nsr", "4 priors"),
                     ("priors vs seeds: priorsclean - seeds", "4 priors $-$ 4 seeds")):
        cells = []
        for tag, sl, _ in NSR_SLICES:
            x = cmp_.get(f"{tag}/exact__{sl}", {}).get("ablations", {}).get(key)
            sig = x and (x["ci95"][0] > 0 or x["ci95"][1] < 0)
            cells.append(f"{x['diff']:+.4f}" + ("$^*$" if sig else "") if x else "--")
        multi.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\TabNsrPriorBody}{\n" + "\n".join(prior) + "\n}")
    lines.append("\\newcommand{\\TabNsrMultiBody}{\n" + "\n".join(multi) + "\n}")
    short = [(SHORT[t], " ".join(SHORT.get(w, w) for w in st.split())) for _, _, (t, st) in NSR_SLICES]
    lines.append("\\newcommand{\\TabNsrSliceHead}{" + two_row_head(short) + "}")
    lines.append(f"\\newcommand{{\\NsrAblCells}}{{{len(abl) * len(NSR_ABL)}}}")


def dedup_macros(lines):
    d, c = load("runs/dedup.json"), load("runs/dedup_code.json")
    if d:
        v = max(x["share_jaccard_ge_0.5"] for x in d["results"].values())
        lines.append(f"\\newcommand{{\\DedupMax}}{{{100 * v:.1f}}}")
    if c:
        lines.append(f"\\newcommand{{\\DedupCode}}{{{100 * c['results']['code_val/code_store']['share_jaccard_ge_0.5']:.1f}}}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--fit", default="analysis/fit_scaling_2B.json")
    p.add_argument("--out", default="paper/numbers.tex")
    a = p.parse_args(argv)
    lines = ["% generated by analysis/paper_tables.py; do not edit"]
    pf = plain_fit()
    lines += [f"\\newcommand{{\\PlainE}}{{{pf['E']:.2f}}}", f"\\newcommand{{\\PlainA}}{{{pf['A']:.2f}}}",
              f"\\newcommand{{\\PlainAlpha}}{{{pf['alpha']:.2f}}}", f"\\newcommand{{\\PlainAlphaSD}}{{{pf['alpha_sd']:.2f}}}",
              f"\\newcommand{{\\PlainResid}}{{{pf['max_resid']:.3f}}}", f"\\newcommand{{\\PlainModels}}{{{pf['n_models']}}}"]
    all_cells = cells()
    rows, mem = gate(all_cells)
    main_table(lines)
    gate_tables(lines, rows, mem)
    grid_table(lines, load(a.fit))
    heldout_table(lines)
    facts_table(lines)
    code_table(lines)
    ann_table(lines)
    cost_table(lines)
    skip_table(lines)
    method_evidence(lines)
    adaptive_tables(lines)
    nsr_tables(lines)
    dedup_macros(lines)
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    open(os.path.join(ROOT, a.out), "w").write("\n".join(lines) + "\n")
    print(f"wrote {a.out}: {len(rows)} held-out slices over {len({(r['run'], r['tag']) for r in rows})} cells, "
          f"{sum(r['hi'] < 0 for r in rows)} significant wins")


if __name__ == "__main__":
    main()
