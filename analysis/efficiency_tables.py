"""Generate LaTeX tables and macros for the serving/storage efficiency study (Appendix F).

Reads the Qwen3-1.7B News-2026 pilot outputs under runs/qwen3_1.7B_base/cheap_pilot/:
  - concat.json / concat_lps.npz     (Direction A: 2-branch Concat-MoRS + MiniLM gate)
  - surprise.json / surprise_lps.npz (Direction B: value quantization, surprise filtering, V100 timing)
  - shared.json / shared_lps.npz     (Direction D: shared layer-9 multi-layer GM + entropy skipping)

Writes paper/efficiency_tables.tex.

    python analysis/efficiency_tables.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from npscale.cheap_pilot import get_splits  # noqa: E402
from npscale.clusterbma import fixed_share_logprobs  # noqa: E402

PILOT_DIR = os.path.join(ROOT, "runs", "qwen3_1.7B_base", "cheap_pilot")
OUT_TEX = os.path.join(ROOT, "paper", "efficiency_tables.tex")
DOC_GB = 0.117  # 117 MB MiniLM doc store


def gm_storage_gb(n_tok, vbits, n_val_layers=1, n_key_layers=1, pq_keys=False):
    key_b = 64 if pq_keys else 256 * 2  # IVF-PQ64 (64B) vs exact fp16 d=256 (512B)
    val_b = 2048 * vbits / 8.0 + 2.0  # quantized values + fp16 per-token scale
    return (n_tok * (n_key_layers * key_b + n_val_layers * val_b)) / 1e9


def fmt_gb(gb):
    if gb < 1.0:
        return f"{gb * 1000:.0f}\\,MB"
    if gb < 10.0:
        return f"{gb:.1f}\\,GB"
    return f"{gb:.1f}\\,GB" if gb < 100 else f"{gb:.0f}\\,GB"


def eval_mix(lps_dicts, prior, test_idx, clean_idx, m_col):
    out = {}
    for ev in ("news2026_val", "fineweb_val", "code_val"):
        arrs = [d[ev][:, m_col] for d in lps_dicts]
        m = fixed_share_logprobs(arrs, 0.01, prior)
        out[ev] = float(-m[test_idx].mean())
        if ev == "news2026_val":
            out["clean"] = float(-m[clean_idx].mean())
    return out


def main():
    concat = json.load(open(os.path.join(PILOT_DIR, "concat.json")))
    surp = json.load(open(os.path.join(PILOT_DIR, "surprise.json")))
    shared = json.load(open(os.path.join(PILOT_DIR, "shared.json")))

    cz = np.load(os.path.join(PILOT_DIR, "concat_lps.npz"))
    sz = np.load(os.path.join(PILOT_DIR, "surprise_lps.npz"))
    dz = np.load(os.path.join(PILOT_DIR, "shared_lps.npz"))
    shared1 = json.load(open(os.path.join(PILOT_DIR, "shared_sign1.json")))
    dz1 = np.load(os.path.join(PILOT_DIR, "shared_sign1_lps.npz"))
    p1 = json.load(open(os.path.join(os.path.dirname(PILOT_DIR), "gm_l9_news_pass1only.json")))
    gpuh_sh5 = (p1["pass1_s"] + shared1["pass2_s"]) / 3600

    _, test_idx, clean_idx = get_splits()
    m_col = np.isfinite(cz["news2026_val__base"][0])
    evs = ("news2026_val", "fineweb_val", "code_val")
    base_d = {e: cz[f"{e}__base"] for e in evs}
    n_full = int(surp["store_tokens"])

    # Verify exact test-split base matches Table 1
    b_chk = eval_mix([base_d], np.array([1.0]), test_idx, clean_idx, m_col)
    assert abs(b_chk["news2026_val"] - concat["base"]["news2026_val"]["nll"]) < 1e-6

    # Evaluate 3-branch cheap MoRS recipes on exact test split
    pr3 = np.array([0.5, 0.25, 0.25])
    combos = {}
    for ck in (4, 8, 16):
        cd = {e: cz[f"{e}__concat{ck}"] for e in evs}
        for gname, zf, gkey in (
            ("1L_sign1", sz, "full_100_sign1_k64_tau0.7"),
            ("sh2L", dz, "9o_16o_tau0.7"),
            ("sh5L_int8", dz, "all5_tau0.7"),
            ("sh5L", dz1, "all5_tau0.7"),
        ):
            gd = {e: zf[f"{e}__{gkey}"] for e in evs}
            combos[f"c{ck}_{gname}"] = eval_mix([base_d, cd, gd], pr3, test_idx, clean_idx, m_col)

    pf = surp["timing"]["prefill"]
    dc = surp["timing"]["decode"]

    # Convenience lookups
    m2_4 = concat["mors2"]["4"]
    m2_8 = concat["mors2"]["8"]
    m2_16 = concat["mors2"]["16"]
    g_4_10 = concat["gated_mors2"]["4"]["0.1"]
    g_8_05 = concat["gated_mors2"]["8"]["0.05"]
    g_16_05 = concat["gated_mors2"]["16"]["0.05"]

    sh_9 = shared["shared"]["9o"]["0.7"]
    sh_2 = shared["shared"]["9o_16o"]["0.7"]
    sh_3 = shared["shared"]["9o_16o_23o"]["0.7"]
    sh_5 = shared["shared"]["all5"]["0.7"]
    es_5_50 = shared["entropy_skip"]["all5"]["0.5"]
    sh1_9 = shared1["shared"]["9o"]["0.7"]
    sh1_5 = shared1["shared"]["all5"]["0.7"]
    es_5_70 = shared["entropy_skip"]["all5"]["0.7"]
    es_9_50 = shared["entropy_skip"]["9o"]["0.5"]

    # Storage numbers (exact fp16 keys vs PQ64 keys)
    st_1L_int8_fp16 = gm_storage_gb(n_full, 8, 1, 1, pq_keys=False)
    st_1L_int4_fp16 = gm_storage_gb(n_full, 4, 1, 1, pq_keys=False)
    st_1L_int2_fp16 = gm_storage_gb(n_full, 2, 1, 1, pq_keys=False)
    st_1L_sign1_fp16 = gm_storage_gb(n_full, 1, 1, 1, pq_keys=False)
    st_1L_sign1_pq = gm_storage_gb(n_full, 1, 1, 1, pq_keys=True)
    st_5L_sh_sign1_fp16 = gm_storage_gb(n_full, 1, 5, 1, pq_keys=False)
    st_5L_sh_sign1_pq = gm_storage_gb(n_full, 1, 5, 1, pq_keys=True)
    st_2L_sh_sign1_fp16 = gm_storage_gb(n_full, 1, 2, 1, pq_keys=False)
    st_2L_sh_sign1_pq = gm_storage_gb(n_full, 1, 2, 1, pq_keys=True)

    # 3-branch prefill sums (base is already in mors2; GM hook adds one forward + search/gather)
    x_c4_1L = m2_4["news2026_val"]["x_base"] + pf["gm1_100pct_k64_host"]["x_base"]
    x_c4_1L_fw = m2_4["fineweb_val"]["x_base"] + pf["gm1_100pct_k64_host"]["x_base"]
    x_c8_1L = m2_8["news2026_val"]["x_base"] + pf["gm1_100pct_k64_host"]["x_base"]
    x_c8_1L_fw = m2_8["fineweb_val"]["x_base"] + pf["gm1_100pct_k64_host"]["x_base"]
    x_c8_sh5 = m2_8["news2026_val"]["x_base"] + pf["shared5L_100pct_k64_host"]["x_base"]
    x_c8_sh5_fw = m2_8["fineweb_val"]["x_base"] + pf["shared5L_100pct_k64_host"]["x_base"]
    cost_dir = os.path.join(os.path.dirname(PILOT_DIR), "cost")
    full_h = json.load(open(os.path.join(cost_dir, "cpt_full_lr3e-5_news2026.json")))["config"]["gpu_hours"]
    base_ms = json.load(open(os.path.join(cost_dir, "gm_9o.json")))["inference"]["base"]["ms_per_token"]
    docs_h = json.load(open(os.path.join(cost_dir, "retrieval.json")))["doc_index"]["build_s"] / 3600
    be_compact = (full_h - docs_h - gpuh_sh5) * 3.6e6 / ((x_c8_sh5 - 1.0) * base_ms) / 1e6
    x_c16_sh5 = m2_16["news2026_val"]["x_base"] + pf["shared5L_100pct_k64_host"]["x_base"]
    x_c16_sh5_fw = m2_16["fineweb_val"]["x_base"] + pf["shared5L_100pct_k64_host"]["x_base"]

    # Table 1 (Appendix F): Serving & storage Pareto frontier
    pareto_rows = [
        r"\multicolumn{9}{@{}l}{\emph{Reference baselines (Qwen3-1.7B, 20M News-2026; \cref{tab:news2026} and \cref{tab:cost})}}\\",
        r"Base Qwen3-1.7B & 2.382 & 2.402 & 2.383 & 1.158 & 1.0$\times$ & 1.0$\times$ & -- & --\\",
        r"LoRA CPT ($r{=}16$) & 2.293 & 2.327 & 2.419 & 1.169 & 1.0$\times$ & 1.0$\times$ & 35\,MB & --\\",
        r"Full CPT (1 epoch) & 2.162 & 2.256 & 2.475 & 1.209 & 1.0$\times$ & 1.0$\times$ & 3.4\,GB & --\\",
        r"\method{} (16 separate passages) & 2.126 & 2.302 & \textbf{2.381} & \textbf{1.153} & 25.7$\times$ & 25.7$\times$ & 117\,MB & --\\",
        r"\method{} (16 passages + 5L GM, uncompressed) & 2.075 & 2.264 & \textbf{2.381} & 1.155 & 57.8$\times$ & 57.8$\times$ & 257\,GB & --\\",
        r"\midrule\multicolumn{9}{@{}l}{\emph{Compact \method{} pools (base + concatenated top-$k$; no gradient memory)}}\\",
        (
            f"\\method{{}} (concat-4) & {m2_4['news2026_val']['nll']:.3f} & "
            f"{m2_4['news2026_val']['clean_nll']:.3f} & {m2_4['fineweb_val']['nll']:.3f} & "
            f"{m2_4['code_val']['nll']:.3f} & {m2_4['news2026_val']['x_base']:.2f}$\\times$ & "
            f"{m2_4['fineweb_val']['x_base']:.2f}$\\times$ & 117\\,MB & --\\\\"
        ),
        (
            f"\\quad + MiniLM gate ($q{{=}}0.10$) & {g_4_10['news2026_val']['nll']:.3f} & "
            f"{g_4_10['news2026_val']['clean_nll']:.3f} & {g_4_10['fineweb_val']['nll']:.3f} & "
            f"{g_4_10['code_val']['nll']:.3f} & {g_4_10['news2026_val']['eff_x_base']:.2f}$\\times$ & "
            f"{g_4_10['fineweb_val']['eff_x_base']:.2f}$\\times$ & 117\\,MB & --\\\\"
        ),
        (
            f"\\method{{}} (concat-8) & {m2_8['news2026_val']['nll']:.3f} & "
            f"{m2_8['news2026_val']['clean_nll']:.3f} & {m2_8['fineweb_val']['nll']:.3f} & "
            f"{m2_8['code_val']['nll']:.3f} & {m2_8['news2026_val']['x_base']:.2f}$\\times$ & "
            f"{m2_8['fineweb_val']['x_base']:.2f}$\\times$ & 117\\,MB & --\\\\"
        ),
        (
            f"\\quad + MiniLM gate ($q{{=}}0.05$) & {g_8_05['news2026_val']['nll']:.3f} & "
            f"{g_8_05['news2026_val']['clean_nll']:.3f} & {g_8_05['fineweb_val']['nll']:.3f} & "
            f"{g_8_05['code_val']['nll']:.3f} & {g_8_05['news2026_val']['eff_x_base']:.2f}$\\times$ & "
            f"{g_8_05['fineweb_val']['eff_x_base']:.2f}$\\times$ & 117\\,MB & --\\\\"
        ),
        (
            f"\\method{{}} (concat-16) & {m2_16['news2026_val']['nll']:.3f} & "
            f"{m2_16['news2026_val']['clean_nll']:.3f} & {m2_16['fineweb_val']['nll']:.3f} & "
            f"{m2_16['code_val']['nll']:.3f} & {m2_16['news2026_val']['x_base']:.2f}$\\times$ & "
            f"{m2_16['fineweb_val']['x_base']:.2f}$\\times$ & 117\\,MB & --\\\\"
        ),
        r"\midrule\multicolumn{9}{@{}l}{\emph{Compact \method{} + compressed GM (base + concat-$k$ + GM, $\tau{=}0.7$; exact-key NLL, fp16 and analytical PQ64 storage)}}\\",
        (
            f"Concat-4 + 1L 1-bit GM & {combos['c4_1L_sign1']['news2026_val']:.3f} & "
            f"{combos['c4_1L_sign1']['clean']:.3f} & {combos['c4_1L_sign1']['fineweb_val']:.3f} & "
            f"{combos['c4_1L_sign1']['code_val']:.3f} & {x_c4_1L:.1f}$\\times$ & {x_c4_1L_fw:.1f}$\\times$ & "
            f"{st_1L_sign1_fp16 + DOC_GB:.1f}\\,GB & {st_1L_sign1_pq + DOC_GB:.1f}\\,GB\\\\"
        ),
        (
            f"Concat-8 + 1L 1-bit GM & {combos['c8_1L_sign1']['news2026_val']:.3f} & "
            f"{combos['c8_1L_sign1']['clean']:.3f} & {combos['c8_1L_sign1']['fineweb_val']:.3f} & "
            f"{combos['c8_1L_sign1']['code_val']:.3f} & {x_c8_1L:.1f}$\\times$ & {x_c8_1L_fw:.1f}$\\times$ & "
            f"{st_1L_sign1_fp16 + DOC_GB:.1f}\\,GB & {st_1L_sign1_pq + DOC_GB:.1f}\\,GB\\\\"
        ),
        (
            f"Concat-8 + Shared-L9 5L GM & {combos['c8_sh5L']['news2026_val']:.3f} & "
            f"{combos['c8_sh5L']['clean']:.3f} & {combos['c8_sh5L']['fineweb_val']:.3f} & "
            f"{combos['c8_sh5L']['code_val']:.3f} & {x_c8_sh5:.1f}$\\times$ & {x_c8_sh5_fw:.1f}$\\times$ & "
            f"{st_5L_sh_sign1_fp16 + DOC_GB:.1f}\\,GB$^\\dagger$ & {st_5L_sh_sign1_pq + DOC_GB:.1f}\\,GB$^\\dagger$\\\\"
        ),
        (
            f"Concat-16 + Shared-L9 5L GM & \\textbf{{{combos['c16_sh5L']['news2026_val']:.3f}}} & "
            f"\\textbf{{{combos['c16_sh5L']['clean']:.3f}}} & {combos['c16_sh5L']['fineweb_val']:.3f} & "
            f"{combos['c16_sh5L']['code_val']:.3f} & {x_c16_sh5:.1f}$\\times$ & {x_c16_sh5_fw:.1f}$\\times$ & "
            f"{st_5L_sh_sign1_fp16 + DOC_GB:.1f}\\,GB$^\\dagger$ & {st_5L_sh_sign1_pq + DOC_GB:.1f}\\,GB$^\\dagger$\\\\"
        ),
    ]

    # Table 2 (Appendix F): GM value quantization, surprise filtering vs random, and shared-L9 multi-layer / entropy skip
    ex = surp["experiments"]

    def erow(label, key, vbits):
        e = ex[key]
        r = e["by_tau"]["0.7"]
        st_fp = gm_storage_gb(e["n_kept"], vbits, 1, 1, pq_keys=False)
        st_pq = gm_storage_gb(e["n_kept"], vbits, 1, 1, pq_keys=True)
        return (
            f"{label} & {r['news2026_val']['nll']:.3f} & {r['news2026_val']['clean_nll']:.3f} & "
            f"{r['fineweb_val']['nll']:.3f} & {r['code_val']['nll']:.3f} & "
            f"{st_fp:.1f}\\,GB & {st_pq:.1f}\\,GB\\\\"
        )

    gm_rows = [
        r"\multicolumn{7}{@{}l}{\emph{Layer-9 value quantization (100\% tokens, $k{=}64$, $\tau{=}0.7$; exact-key NLL, fp16 and analytical PQ64 storage)}}\\",
        erow(r"\quad int8 (baseline)", "full_100", 8),
        erow(r"\quad int4 (2$\times$ smaller values)", "full_100_int4_k64", 4),
        erow(r"\quad int2 (4$\times$ smaller values)", "full_100_int2_k64", 2),
        erow(r"\quad 1-bit sign + fp16 scale (8$\times$)", "full_100_sign1_k64", 1),
        erow(r"\quad int8, $k{=}16$", "full_100_int8_k16", 8),
        r"\midrule\multicolumn{7}{@{}l}{\emph{Token subsampling at layer 9 (int8 values, $k{=}64$, $\tau{=}0.7$)}}\\",
        erow(r"\quad Top-25\% $\|\,b_i\,\|$ (5M tokens)", "gnorm_25", 8),
        erow(r"\quad Top-25\% CE loss (5M tokens)", "loss_25", 8),
        erow(r"\quad Uniform random 10\% (2M tokens)", "rand_10", 8),
        erow(r"\quad Top-10\% $\|\,b_i\,\|$ (2M tokens)", "gnorm_10", 8),
        erow(r"\quad Top-10\% CE loss (2M tokens)", "loss_10", 8),
        r"\midrule\multicolumn{7}{@{}l}{\emph{Shared layer-9 search \& $\tau{=}0.7$ gate across layers (1-bit value storage$^\dagger$)}}\\",
        (
            f"\\quad Layer 9 alone & {sh_9['news2026_val']['nll']:.3f} & "
            f"{sh_9['news2026_val']['clean_nll']:.3f} & {sh_9['fineweb_val']['nll']:.3f} & "
            f"{sh_9['code_val']['nll']:.3f} & {st_1L_sign1_fp16:.1f}\\,GB & {st_1L_sign1_pq:.1f}\\,GB\\\\"
        ),
        (
            f"\\quad Layers 9 and 16 & {sh_2['news2026_val']['nll']:.3f} & "
            f"{sh_2['news2026_val']['clean_nll']:.3f} & {sh_2['fineweb_val']['nll']:.3f} & "
            f"{sh_2['code_val']['nll']:.3f} & {st_2L_sh_sign1_fp16:.1f}\\,GB & {st_2L_sh_sign1_pq:.1f}\\,GB\\\\"
        ),
        (
            f"\\quad Layers 9, 16, and 23 & {sh_3['news2026_val']['nll']:.3f} & "
            f"{sh_3['news2026_val']['clean_nll']:.3f} & {sh_3['fineweb_val']['nll']:.3f} & "
            f"{sh_3['code_val']['nll']:.3f} & "
            f"{gm_storage_gb(n_full, 1, 3, 1, False):.1f}\\,GB & {gm_storage_gb(n_full, 1, 3, 1, True):.1f}\\,GB\\\\"
        ),
        (
            f"\\quad All 5 layers (8.81$\\times$ vs.\\ 33.0$\\times$) & \\textbf{{{sh_5['news2026_val']['nll']:.3f}}} & "
            f"{sh_5['news2026_val']['clean_nll']:.3f} & {sh_5['fineweb_val']['nll']:.3f} & "
            f"{sh_5['code_val']['nll']:.3f} & {st_5L_sh_sign1_fp16:.1f}\\,GB & {st_5L_sh_sign1_pq:.1f}\\,GB\\\\"
        ),
        (
            f"\\quad All 5, 1-bit values (measured) & {sh1_5['news2026_val']['nll']:.3f} & "
            f"\\textbf{{{sh1_5['news2026_val']['clean_nll']:.3f}}} & {sh1_5['fineweb_val']['nll']:.3f} & "
            f"{sh1_5['code_val']['nll']:.3f} & {st_5L_sh_sign1_fp16:.1f}\\,GB & {st_5L_sh_sign1_pq:.1f}\\,GB\\\\"
        ),
        (
            f"\\quad All 5 + 50\\% entropy skip & {es_5_50['news2026_val']['nll']:.3f} & "
            f"{es_5_50['news2026_val']['clean_nll']:.3f} & {es_5_50['fineweb_val']['nll']:.3f} & "
            f"{es_5_50['code_val']['nll']:.3f} & {st_5L_sh_sign1_fp16:.1f}\\,GB & {st_5L_sh_sign1_pq:.1f}\\,GB\\\\"
        ),
        (
            f"\\quad All 5 + 70\\% entropy skip (31\\% searched) & {es_5_70['news2026_val']['nll']:.3f} & "
            f"{es_5_70['news2026_val']['clean_nll']:.3f} & {es_5_70['fineweb_val']['nll']:.3f} & "
            f"{es_5_70['code_val']['nll']:.3f} & {st_5L_sh_sign1_fp16:.1f}\\,GB & {st_5L_sh_sign1_pq:.1f}\\,GB\\\\"
        ),
    ]

    # Table 3 (Appendix F): Real V100 Prefill & single-stream KV-cached Decode latency
    lat_rows = [
        r"\multicolumn{4}{@{}l}{\emph{Prefill (512$\times$257 tok, batch 8; base "
        + f"{surp['timing']['prefill_base_s']:.2f}" + r"\,s)}}\\",
        f"GM 1L, 100\\%, $k{{=}}64$ (host) & {pf['gm1_100pct_k64_host']['s']:.1f}\\,s & "
        f"{pf['gm1_100pct_k64_host']['x_base']:.2f}$\\times$ & baseline\\\\",
        f"GM 1L, 25\\%, $k{{=}}64$ (host) & {pf['gm1_25pct_k64_host']['s']:.1f}\\,s & "
        f"{pf['gm1_25pct_k64_host']['x_base']:.2f}$\\times$ & 2.5$\\times$ faster\\\\",
        f"GM 1L, 10\\%, $k{{=}}64$ (host) & {pf['gm1_10pct_k64_host']['s']:.1f}\\,s & "
        f"{pf['gm1_10pct_k64_host']['x_base']:.2f}$\\times$ & 3.6$\\times$ faster\\\\",
        f"GM 1L, 10\\%, $k{{=}}16$ (GPU) & {pf['gm1_10pct_k16_gpu']['s']:.1f}\\,s & "
        f"{pf['gm1_10pct_k16_gpu']['x_base']:.2f}$\\times$ & 4.5$\\times$ faster\\\\",
        f"GM 1L, 5\\%, $k{{=}}16$ (GPU) & {pf['gm1_5pct_k16_gpu']['s']:.1f}\\,s & "
        f"{pf['gm1_5pct_k16_gpu']['x_base']:.2f}$\\times$ & 5.5$\\times$ faster\\\\",
        f"Shared 5L, 100\\%, $k{{=}}64$ & {pf['shared5L_100pct_k64_host']['s']:.1f}\\,s & "
        f"{pf['shared5L_100pct_k64_host']['x_base']:.2f}$\\times$ & 3.7$\\times$ vs.\\ 33$\\times$\\\\",
        f"Shared 5L, 10\\%, $k{{=}}16$ (GPU) & {pf['shared5L_10pct_k16_gpu']['s']:.1f}\\,s & "
        f"{pf['shared5L_10pct_k16_gpu']['x_base']:.2f}$\\times$ & 20$\\times$ vs.\\ 33$\\times$\\\\",
        r"\midrule\multicolumn{4}{@{}l}{\emph{KV-cached decode (single-stream, 256 prompt, 128 gen)}}\\",
        f"1.7B plain, batch 1 & {dc['1.7B_plain_bs1']['decode_ms_per_tok']:.1f}\\,ms/t & "
        f"{dc['1.7B_plain_bs1']['x_1.7B']:.2f}$\\times$ & prefill {dc['1.7B_plain_bs1']['prefill_ms']:.0f}\\,ms\\\\",
        f"1.7B + \\method{{}} concat-4, batch 2 & {dc['1.7B_2branch_concat4_bs2']['decode_ms_per_tok']:.1f}\\,ms/t & "
        f"{dc['1.7B_2branch_concat4_bs2']['x_1.7B']:.2f}$\\times$ & prefill {dc['1.7B_2branch_concat4_bs2']['prefill_ms']:.0f}\\,ms\\\\",
        f"1.7B + \\method{{}} concat-8, batch 2 & {dc['1.7B_2branch_concat8_bs2']['decode_ms_per_tok']:.1f}\\,ms/t & "
        f"{dc['1.7B_2branch_concat8_bs2']['x_1.7B']:.2f}$\\times$ & prefill {dc['1.7B_2branch_concat8_bs2']['prefill_ms']:.0f}\\,ms\\\\",
        f"1.7B + GM 1L 100\\% host & {dc['1.7B_gm1_100pct_k64_host']['decode_ms_per_tok']:.1f}\\,ms/t & "
        f"{dc['1.7B_gm1_100pct_k64_host']['x_1.7B']:.2f}$\\times$ & PCIe-bound\\\\",
        f"1.7B + GM 1L 10\\% GPU & {dc['1.7B_gm1_10pct_k16_gpu']['decode_ms_per_tok']:.1f}\\,ms/t & "
        f"{dc['1.7B_gm1_10pct_k16_gpu']['x_1.7B']:.2f}$\\times$ & beats 4B\\\\",
        f"4B plain, batch 1 & {dc['4B_plain_bs1']['decode_ms_per_tok']:.1f}\\,ms/t & "
        f"{dc['4B_plain_bs1']['x_1.7B']:.2f}$\\times$ & prefill {dc['4B_plain_bs1']['prefill_ms']:.0f}\\,ms\\\\",
    ]

    cost_rows = [
        r"\midrule",
        (
            f"\\method{{}} (concat-8) & 0.01 & {m2_8['news2026_val']['x_base']:.1f}$\\times$ & 117\\,MB & "
            f"{m2_8['news2026_val']['clean_nll']:.3f} & {m2_8['fineweb_val']['nll']:.3f}\\\\"
        ),
        (
            f"\\quad + GM L9, 1-bit & 1.3 & {x_c8_1L:.1f}$\\times$ & {st_1L_sign1_fp16 + DOC_GB:.1f}\\,GB & "
            f"{combos['c8_1L_sign1']['clean']:.3f} & {combos['c8_1L_sign1']['fineweb_val']:.3f}\\\\"
        ),
        (
            f"\\quad + GM 5L, 1-bit, shared search & {gpuh_sh5:.1f}$^*$ & {x_c8_sh5:.1f}$\\times$ & "
            f"{st_5L_sh_sign1_fp16 + DOC_GB:.1f}\\,GB & "
            f"{combos['c8_sh5L']['clean']:.3f} & {combos['c8_sh5L']['fineweb_val']:.3f}\\\\"
        ),
    ]

    macros = {
        "EffConcatFourX": f"{m2_4['news2026_val']['x_base']:.2f}",
        "EffConcatFourGateX": f"{g_4_10['news2026_val']['eff_x_base']:.2f}",
        "EffConcatFourGateFwX": f"{g_4_10['fineweb_val']['eff_x_base']:.2f}",
        "EffConcatFourGateCodeX": f"{g_4_10['code_val']['eff_x_base']:.2f}",
        "EffConcatEightClean": f"{m2_8['news2026_val']['clean_nll']:.3f}",
        "EffConcatEightX": f"{m2_8['news2026_val']['x_base']:.2f}",
        "EffConcatEightGateClean": f"{g_8_05['news2026_val']['clean_nll']:.3f}",
        "EffConcatEightGateX": f"{g_8_05['news2026_val']['eff_x_base']:.2f}",
        "EffSharedFiveX": f"{pf['shared5L_100pct_k64_host']['x_base']:.2f}",
        "EffSharedFiveClean": f"{sh_5['news2026_val']['clean_nll']:.3f}",
        "EffSharedFiveFwDiff": f"+{sh_5['fineweb_val']['nll'] - shared['base']['fineweb_val']['nll']:.3f}",
        "EffSignOneClean": f"{ex['full_100_sign1_k64']['by_tau']['0.7']['news2026_val']['clean_nll']:.3f}",
        "EffIntTwoClean": f"{ex['full_100_int2_k64']['by_tau']['0.7']['news2026_val']['clean_nll']:.3f}",
        "EffIntEightClean": f"{ex['full_100']['by_tau']['0.7']['news2026_val']['clean_nll']:.3f}",
        "EffSignOneFpGB": f"{st_1L_sign1_fp16:.1f}",
        "EffSignOnePqGB": f"{st_1L_sign1_pq:.1f}",
        "EffSharedFiveFpGB": f"{st_5L_sh_sign1_fp16 + DOC_GB:.1f}",
        "EffSharedFivePqGB": f"{st_5L_sh_sign1_pq + DOC_GB:.1f}",
        "EffRandTenClean": f"{ex['rand_10']['by_tau']['0.7']['news2026_val']['clean_nll']:.3f}",
        "EffGnormTenClean": f"{ex['gnorm_10']['by_tau']['0.7']['news2026_val']['clean_nll']:.3f}",
        "EffLossTenClean": f"{ex['loss_10']['by_tau']['0.7']['news2026_val']['clean_nll']:.3f}",
        "EffThreeClean": f"{combos['c8_sh5L']['clean']:.3f}",
        "EffThreeAll": f"{combos['c8_sh5L']['news2026_val']:.3f}",
        "EffThreeX": f"{x_c8_sh5:.1f}",
        "EffThreeSixteenClean": f"{combos['c16_sh5L']['clean']:.3f}",
        "EffBreakevenCompact": f"{be_compact:.1f}",
        "EffThreeIntEightClean": f"{combos['c8_sh5L_int8']['clean']:.3f}",
        "EffSharedFiveSignClean": f"{sh1_5['news2026_val']['clean_nll']:.3f}",
        "EffSharedNineSignClean": f"{sh1_9['news2026_val']['clean_nll']:.3f}",
        "EffDecodePlainMs": f"{dc['1.7B_plain_bs1']['decode_ms_per_tok']:.1f}",
        "EffDecodeConcatFourMs": f"{dc['1.7B_2branch_concat4_bs2']['decode_ms_per_tok']:.1f}",
        "EffDecodeConcatEightMs": f"{dc['1.7B_2branch_concat8_bs2']['decode_ms_per_tok']:.1f}",
        "EffDecodeGpuGmMs": f"{dc['1.7B_gm1_10pct_k16_gpu']['decode_ms_per_tok']:.1f}",
        "EffDecodeHostGmMs": f"{dc['1.7B_gm1_100pct_k64_host']['decode_ms_per_tok']:.1f}",
        "EffDecodeFourBMs": f"{dc['4B_plain_bs1']['decode_ms_per_tok']:.1f}",
        "EffEntSkipFiveClean": f"{es_5_50['news2026_val']['clean_nll']:.3f}",
    }

    lines = [
        "% generated by analysis/efficiency_tables.py",
        r"\def\TabEffParetoBody{%",
        *pareto_rows,
        "}",
        r"\def\TabEffGmBody{%",
        *gm_rows,
        "}",
        r"\def\TabEffLatBody{%",
        *lat_rows,
        "}",
        r"\def\TabComputeCostCompactBody{%",
        *cost_rows,
        "}",
    ]
    for k, v in macros.items():
        lines.append(f"\\def\\{k}{{{v}}}")

    with open(OUT_TEX, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {OUT_TEX} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
