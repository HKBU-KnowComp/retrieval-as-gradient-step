"""Score the GPT-2 Large News-2026 replication on the held-out half.

Tune and test are the seed-0 halves of 512 windows, the same split as the Qwen tables.
The zero-overlap slice is recomputed with the GPT-2 tokenizer; the Qwen cache is not reused.

    NPSCALE_TOKENIZER=gpt2 python analysis/gpt2_replication.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RUN = os.path.join(ROOT, "runs", "gpt2_large")

from npscale.gpt2_cpt import gpt2_overlap, window_nll  # noqa: E402
from npscale.mixvariants import group_prior  # noqa: E402
from npscale.mors_equal_flop import mix_logprobs  # noqa: E402
from npscale.rt_evidence import paired_ci  # noqa: E402

LAYERS = ("4o", "12o", "20o", "28o", "35o", "all")
CS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
PERM = np.random.default_rng(0).permutation(512)
TUNE = np.sort(PERM[:256])
TEST = np.sort(PERM[256:])


def ci(lp, base, rows):
    return paired_ci(window_nll(lp, rows), window_nll(base, rows))


def tune_nll(lp):
    return float(window_nll(lp, TUNE).mean())


def pack(lp, base, clean):
    row = {"all": ci(lp, base, TEST), "fineweb": None, "code": None}
    if clean is not None:
        row["clean"] = ci(lp, base, clean)
    return row


def best_variant(z, eval_name, label, kind, base_key):
    base = z[f"{eval_name}__plain"] if base_key is None else z[base_key]
    best_key, best_nll = None, np.inf
    prefix = f"{eval_name}__news2026_20M__{label}:{kind}_c"
    for c in CS:
        key = f"{prefix}{c}"
        if key not in z.files:
            continue
        nll = tune_nll(z[key])
        if nll < best_nll:
            best_key, best_nll = key, nll
    return best_key


def main():
    clean = TEST[gpt2_overlap()[TEST] == 0.0]
    out = {"n_test": int(len(TEST)), "n_clean": int(len(clean)), "layers": {}, "knn": {}, "cpt": {}}

    gm_path = os.path.join(RUN, "gm_depth.npz")
    if os.path.exists(gm_path):
        z = np.load(gm_path)
        for label in LAYERS:
            rec = {}
            for kind in ("soft0.3", "dense"):
                key = best_variant(z, "news2026_val", label, kind, None)
                if key is None:
                    continue
                base_n = z["news2026_val__plain"]
                row = pack(z[key], base_n, clean)
                fw_key = key.replace("news2026_val", "fineweb_val")
                cd_key = key.replace("news2026_val", "code_val")
                if fw_key in z.files:
                    row["fineweb"] = ci(z[fw_key], z["fineweb_val__plain"], TEST)
                if cd_key in z.files:
                    row["code"] = ci(z[cd_key], z["code_val__plain"], TEST)
                row["key"] = key
                rec[kind] = row
            if rec:
                out["layers"][label] = rec
        del z

    lps_path = os.path.join(RUN, "news_lps.npz")
    if os.path.exists(lps_path):
        z = np.load(lps_path)
        sl = "news2026_val__news2026_20M"
        if sl + "__base" in z.files:
            base = z[sl + "__base"]
            docs = list(z[sl + "__docs"])
            knn = list(z[sl + "__knn"]) if sl + "__knn" in z.files else []
            lams = [0.1, 0.25, 0.5, 0.9]
            best_i, best_nll = 0, np.inf
            for i, lp in enumerate(knn):
                nll = tune_nll(lp)
                if nll < best_nll:
                    best_i, best_nll = i, nll
            if knn:
                out["knn"]["tuned"] = pack(knn[best_i], base, clean)
                out["knn"]["tuned_lambda"] = lams[best_i] if best_i < len(lams) else best_i
                for e, tag in (("fineweb_val", "fineweb"), ("code_val", "code")):
                    bkey = f"{e}__news2026_20M__base"
                    kkey = f"{e}__news2026_20M__knn"
                    if bkey not in z.files or kkey not in z.files:
                        continue
                    out["knn"]["tuned"][tag] = ci(z[kkey][best_i], z[bkey], TEST)
            doc_prior = group_prior(len(docs), 0, 0.5, 0.5, 0.0)
            mix = mix_logprobs([base] + docs, 0.01, doc_prior)
            out["knn"]["docs_share"] = pack(mix, base, clean)
            for e, tag in (("fineweb_val", "fineweb"), ("code_val", "code")):
                bkey = f"{e}__news2026_20M__base"
                dkey = f"{e}__news2026_20M__docs"
                if bkey not in z.files or dkey not in z.files:
                    continue
                b = z[bkey]
                d = list(z[dkey])
                out["knn"]["docs_share"][tag] = ci(
                    mix_logprobs([b] + d, 0.01, doc_prior), b, TEST)
            gm = out["layers"].get("all", {}).get("soft0.3")
            if gm and os.path.exists(gm_path):
                gz = np.load(gm_path)
                if gm["key"] in gz.files:
                    gm_lp = gz[gm["key"]]
                    pr = group_prior(len(docs), 1, 1 / 3, 1 / 3, 1 / 3)
                    mix = mix_logprobs([base] + docs + [gm_lp], 0.01, pr)
                    out["knn"]["docs_gm_share"] = pack(mix, base, clean)
                    for e, tag in (("fineweb_val", "fineweb"), ("code_val", "code")):
                        bkey = f"{e}__news2026_20M__base"
                        gkey = gm["key"].replace("news2026_val", e)
                        if bkey not in z.files or gkey not in gz.files:
                            continue
                        b = z[bkey]
                        d = list(z[f"{e}__news2026_20M__docs"])
                        out["knn"]["docs_gm_share"][tag] = ci(
                            mix_logprobs([b] + d + [gz[gkey]], 0.01, pr), b, TEST)
                del gz

    for name, path in (("lora", "cpt_lora_news.json"), ("full", "cpt_full_news.json")):
        p = os.path.join(RUN, path)
        if os.path.exists(p):
            out["cpt"][name] = json.load(open(p))["final"]

    dest = os.path.join(RUN, "news2026_replication.json")
    json.dump(out, open(dest, "w"), indent=1)
    print("wrote", dest)
    for name, row in out["knn"].items():
        if not isinstance(row, dict) or "all" not in row:
            continue
        print("knn", name,
              "all", round(row["all"]["diff"], 4),
              "clean", None if "clean" not in row else round(row["clean"]["diff"], 4),
              "fw", None if row.get("fineweb") is None else round(row["fineweb"]["diff"], 4),
              "code", None if row.get("code") is None else round(row["code"]["diff"], 4))
    for label, rec in out["layers"].items():
        for kind, row in rec.items():
            print(label, kind, row["key"],
                  "all", round(row["all"]["diff"], 4),
                  "clean", None if "clean" not in row else round(row["clean"]["diff"], 4),
                  "fw", None if row["fineweb"] is None else round(row["fineweb"]["diff"], 4),
                  "code", None if row["code"] is None else round(row["code"]["diff"], 4))


if __name__ == "__main__":
    main()
