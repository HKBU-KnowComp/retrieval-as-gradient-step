"""Generate LaTeX table and macros for the ReGrad-style document gradient-bank baseline.

Reads:
  - runs/qwen3_1.7B_base/gradbank/report.json
  - runs/qwen3_1.7B_base/cheap_pilot/surprise.json
  - runs/qwen3_1.7B_base/cheap_pilot/shared.json

Writes paper/gradbank_tables.tex.

    python analysis/gradbank_tables.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.efficiency_tables import DOC_GB, gm_storage_gb  # noqa: E402

GB_PATH = os.path.join(ROOT, "runs", "qwen3_1.7B_base", "gradbank", "report.json")
SURP_PATH = os.path.join(ROOT, "runs", "qwen3_1.7B_base", "cheap_pilot", "surprise.json")
SH1_PATH = os.path.join(ROOT, "runs", "qwen3_1.7B_base", "cheap_pilot", "shared_sign1.json")
OUT_TEX = os.path.join(ROOT, "paper", "gradbank_tables.tex")


def fmt_storage(gb):
    if gb >= 1000:
        return f"{gb / 1000:.2f}\\,TB"
    if gb >= 100:
        return f"{gb:.0f}\\,GB"
    if gb >= 10:
        return f"{gb:.1f}\\,GB"
    if gb >= 1:
        return f"{gb:.1f}\\,GB"
    return f"{gb:.2f}\\,GB"


def main():
    gb = json.load(open(GB_PATH))
    surp = json.load(open(SURP_PATH))
    sh = json.load(open(SH1_PATH))

    n_docs = int(gb["n_docs"])
    n_tok = int(surp["store_tokens"])
    d = 2048
    # Storage (fp16) including the 117 MB MiniLM index for document retrieval
    st_lora_fixedA = n_docs * d * 16 * 2 / 1e9 + DOC_GB  # B only (3.25 GB)
    st_lora_ab = n_docs * 2 * d * 16 * 2 / 1e9 + DOC_GB  # both A and B (6.38 GB)
    st_l9_full = n_docs * d * d * 2 / 1e9 + DOC_GB       # 400.8 GB
    st_5l_full = n_docs * 5 * d * d * 2 / 1e9 + DOC_GB   # 2003 GB

    b = gb["base"]
    R = gb["rows"]

    def row(label, st_full, st_compact, all_v, cl_v, fw_v, cd_v, bold=False):
        a = f"\\textbf{{{all_v:.3f}}}" if bold else f"{all_v:.3f}"
        c = f"\\textbf{{{cl_v:.3f}}}" if bold else f"{cl_v:.3f}"
        return f"{label} & {st_full} & {st_compact} & {a} & {c} & {fw_v:.3f} & {cd_v:.3f}\\\\"

    def gb_row(label, st_full, st_compact, key):
        r = R[key]
        return row(label, st_full, st_compact, r["news2026_val"], r["clean"], r["fineweb_val"], r["code_val"])

    def surp_row(label, exp_key, vbits, n_t, bold=False):
        r = surp["experiments"][exp_key]["by_tau"]["0.7"]
        ex = gm_storage_gb(n_t, vbits, 1, 1, False)
        pq = gm_storage_gb(n_t, vbits, 1, 1, True)
        return row(label, fmt_storage(ex), fmt_storage(pq), r["news2026_val"]["nll"], r["news2026_val"]["clean_nll"],
                   r["fineweb_val"]["nll"], r["code_val"]["nll"], bold=bold)

    sh5 = sh["shared"]["all5"]["0.7"]
    st_sh5_ex = gm_storage_gb(n_tok, 1, 5, 1, False)
    st_sh5_pq = gm_storage_gb(n_tok, 1, 5, 1, True)

    trows = [
        row("Base Qwen3-1.7B", "--", "--", b["news2026_val"], b["clean"], b["fineweb_val"], b["code_val"]),
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Document-level gradient bank (ReGrad-style, no meta-learning; 47{,}761 chunks)}}\\",
        gb_row(r"\quad L9 LoRA-16 ($K{=}1$)", fmt_storage(st_lora_ab), fmt_storage(st_lora_fixedA), "l9_lora16__K1__alone"),
        gb_row(r"\quad L9 LoRA-16 ($K{=}4$)", fmt_storage(st_lora_ab), fmt_storage(st_lora_fixedA), "l9_lora16__K4__alone"),
        gb_row(r"\quad L9 LoRA-16 ($K{=}16$)", fmt_storage(st_lora_ab), fmt_storage(st_lora_fixedA), "l9_lora16__K16__alone"),
        gb_row(r"\quad L9 LoRA-16 ($K{=}16$) + \method{} (base)", fmt_storage(st_lora_ab), fmt_storage(st_lora_fixedA), "l9_lora16__K16__mors"),
        gb_row(r"\quad L9 full-rank ($K{=}1$)", fmt_storage(st_l9_full), "--", "l9_full__K1__alone"),
        gb_row(r"\quad L9 full-rank ($K{=}4$)", fmt_storage(st_l9_full), "--", "l9_full__K4__alone"),
        gb_row(r"\quad L9 full-rank ($K{=}16$)", fmt_storage(st_l9_full), "--", "l9_full__K16__alone"),
        gb_row(r"\quad L9 full-rank ($K{=}16$, per-window norm)", fmt_storage(st_l9_full), "--", "l9_full_pw__K16__alone"),
        gb_row(r"\quad L9 full-rank ($K{=}16$) + \method{} (base)", fmt_storage(st_l9_full), "--", "l9_full__K16__mors"),
        gb_row(r"\quad 5-layer full-rank ($K{=}4$)", fmt_storage(st_5l_full), "--", "5l_full__K4__alone"),
        gb_row(r"\quad 5-layer full-rank ($K{=}16$)", fmt_storage(st_5l_full), "--", "5l_full__K16__alone"),
        gb_row(r"\quad 5-layer full-rank ($K{=}16$) + \method{} (base)", fmt_storage(st_5l_full), "--", "5l_full__K16__mors"),
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Token-level Gradient Memory ($\tau{=}0.7$; exact-key NLL)}}\\",
        surp_row(r"\quad L9 GM (10\% top-$\|b\|$, 1-bit)", "gnorm_10_sign1_k64", 1, surp["experiments"]["gnorm_10_sign1_k64"]["n_kept"]),
        surp_row(r"\quad L9 GM (10\% uniform, int8)", "rand_10", 8, surp["experiments"]["rand_10"]["n_kept"]),
        surp_row(r"\quad L9 GM (100\% tokens, 1-bit)", "full_100_sign1_k64", 1, n_tok),
        surp_row(r"\quad L9 GM (100\% tokens, int8)", "full_100", 8, n_tok),
        row(r"\quad 5-layer GM (shared L9, 1-bit)", fmt_storage(st_sh5_ex), fmt_storage(st_sh5_pq),
            sh5["news2026_val"]["nll"], sh5["news2026_val"]["clean_nll"],
            sh5["fineweb_val"]["nll"], sh5["code_val"]["nll"], bold=True),
    ]

    macros = {
        "GradBankNDocs": f"{n_docs:,}",
        "GradBankLoraAll": f"{R['l9_lora16__K16__alone']['news2026_val']:.3f}",
        "GradBankLoraClean": f"{R['l9_lora16__K16__alone']['clean']:.3f}",
        "GradBankLoraFw": f"{R['l9_lora16__K16__alone']['fineweb_val']:.3f}",
        "GradBankFullAll": f"{R['l9_full__K16__alone']['news2026_val']:.3f}",
        "GradBankFullClean": f"{R['l9_full__K16__alone']['clean']:.3f}",
        "GradBankFiveAll": f"{R['5l_full__K16__alone']['news2026_val']:.3f}",
        "GradBankFiveClean": f"{R['5l_full__K16__alone']['clean']:.3f}",
        "GradBankFiveMorsClean": f"{R['5l_full__K16__mors']['clean']:.3f}",
    }

    lines = [
        "% generated by analysis/gradbank_tables.py",
        r"\def\TabGradBankBody{%",
        *trows,
        "}",
    ]
    for k, v in macros.items():
        lines.append(f"\\def\\{k}{{{v}}}")

    with open(OUT_TEX, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {OUT_TEX} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
