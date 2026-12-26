"""Exact fp32 Qwen3-8B-Base anchor (LM evals + PopQA) without spurious leading <|endoftext|>.

Qwen3-*-Base tokenizers set bos_token_id=None (151643 is <|endoftext|>). While 0.6B/1.7B/4B are
insensitive to a leading 151643 (<0.006 nats), Qwen3-8B-Base suffers a +0.38 nat attention-sink
artifact when 151643 sits at position 0 (plus fp16 overflow on code). Evaluating Qwen3-8B-Base in
exact fp32 across 2 GPUs with column 0 stripped scores the exact same 193 target tokens per window
(positions 64..256) and the exact same 4,000 PopQA items as 0.6B/1.7B/4B.

    NPSCALE_TOKENIZER=qwen3 NPSCALE_NO_AMP=1 python -u -m npscale.qwen8b_anchor
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, eval_windows_q
from .rt_facts import answer_scores, build_items, sequences, shared_prefix_lp
from .tok import SP

OUT_DIR = os.path.join("runs", "qwen3_8B_fp32")
EVALS = ("news2026_val", "wikipedia_val", "fineweb_val", "code_val")


@torch.no_grad()
def score_lm_no_bos(model, x, score_from=64, bs=8, dev="cuda"):
    """Score x[:, 2:] conditioned on x[:, 1:-1] (dropping leading 151643), aligned to (N, Q-1)."""
    out = []
    for s in range(0, len(x), bs):
        t = torch.as_tensor(x[s:s + bs, 1:], device=dev)
        lg = model(t[:, :-1])
        lp = -F.cross_entropy(lg.float().transpose(1, 2), t[:, 1:], reduction="none")
        out.append(lp.cpu().numpy())
    lp_no_bos = np.concatenate(out, axis=0)  # (N, Q-2), targets are x[:, 2:]
    full = np.full((len(x), x.shape[1] - 1), np.nan, dtype=np.float32)
    full[:, 1:] = lp_no_bos
    full[:, :score_from - 1] = np.nan
    return full


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = "cuda"
    model = load_rt_model("qwen3_8B_fp32", dev).eval()

    saved = {}
    summary = {"run": "qwen3_8B_fp32", "lm": {}}
    for e in EVALS:
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), 512, 257)[0]
        lp = score_lm_no_bos(model, x, score_from=64, bs=8, dev=dev)
        saved[f"{e}__base"] = lp
        nll = float(-np.nanmean(lp[:, 63:]))
        summary["lm"][e] = nll
        print(f"8B fp32 no-BOS {e:15s}: {nll:.4f} ({time.time() - t0:.0f}s)", flush=True)

    np.savez_compressed(os.path.join(OUT_DIR, "base_anchor_lps.npz"), **saved)

    # PopQA (N=4000, C=10, seed=0 — identical to 0.6B/1.7B/4B facts_docs.json, with leading 151643 stripped)
    items = build_items(4000, 10, seed=0)
    for it in items:
        if it["prompt_ids"] and it["prompt_ids"][0] == SP["bos"]:
            it["prompt_ids"] = it["prompt_ids"][1:]
    x, _, ans = sequences(items)
    empty = np.full((len(items), 0), SP["pad"], np.int64)
    lp_p = shared_prefix_lp(model, items, empty, x.shape[1] - 1, bs=16, device=dev)
    s_sum, s_mean = answer_scores(lp_p, ans, 10)
    acc = float((s_sum.argmax(1) == 0).mean())
    acc_m = float((s_mean.argmax(1) == 0).mean())
    ans_nll = float(-s_sum[:, 0].mean())
    summary["popqa"] = {"n": len(items), "acc": acc, "acc_mean": acc_m, "answer_nll": ans_nll}
    print(f"8B fp32 no-BOS PopQA (N={len(items)}): acc={acc*100:.2f}% acc_mean={acc_m*100:.2f}% nll={ans_nll:.3f} ({time.time() - t0:.0f}s)", flush=True)

    json.dump(summary, open(os.path.join(OUT_DIR, "base_anchor.json"), "w"), indent=1)
    # Also write facts_docs.json in the standard schema for analysis/size_scaling.py
    facts_out = {
        "run": "qwen3_8B_fp32",
        "n_items": len(items),
        "chance": 0.1,
        "stores": {
            "wikipedia": {
                "n": len(items),
                "acc": {"none": acc},
                "acc_mean": {"none": acc_m},
                "answer_nll": {"none": ans_nll},
            }
        },
    }
    json.dump(facts_out, open(os.path.join(OUT_DIR, "facts_docs.json"), "w"), indent=1)
    print(f"wrote {OUT_DIR}/base_anchor.json and facts_docs.json in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
