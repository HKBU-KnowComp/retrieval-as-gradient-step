"""Post-cutoff 2026 News Event QA (ContinuousBench/News-2026-09 official `qa` split).

Evaluates all adaptation and retrieval methods on the exact same N=1000 short-answer test questions
(seed 0) from ContinuousBench/News-2026-09 under two complementary protocols:
  1. 10-way forced-choice log-prob scoring (same protocol as PopQA in rt_facts.py, enabling exact
     evaluation of MoRS alongside Base, CPT, LoRA, kNN-LM, Concat-RAG, REPLUG, and GM).
  2. 3-shot open-ended greedy generation (SQuAD normalized EM and token F1, max 16 new tokens).

Subcommands:
  python -m npscale.news_qa docs          # prep items + retrieve top-16 + score base/docs/MoRS + gen
  python -m npscale.news_qa gm            # score L9/5L GM + full MoRS (zero QA tuning) + GM gen
  python -m npscale.news_qa ckpt --name NAME (--hf_dir DIR | --lora_pt PATH)
  python -m npscale.news_qa report
"""
import argparse
import json
import os
import re
import string
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from .clusterbma import fixed_share_logprobs
from .cpt_baselines import inject_lora
from .mixvariants import group_prior
from .realtext import RT, SP, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows
from .rt_facts import answer_scores, sequences, shared_prefix_lp
from .rt_retrieval import DenseEncoder, DocRetriever, decode
from .tok import BACKEND, QWEN_BASE, encode as enc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT, "runs", "qwen3_1.7B_base", "news_qa")
# NEWS_QA_VARIANT=hard rescores the same questions and passages against type-matched, MiniLM-nearest
# distractors; generation does not depend on the candidates, so it is skipped there.
VARIANT = os.environ.get("NEWS_QA_VARIANT", "")
OUT_DIR = BASE_DIR + (f"_{VARIANT}" if VARIANT else "")
GEN = VARIANT == ""
N_ITEMS, C_WAY, K_DOCS, DOC_LEN = 1000, 10, 16, 256
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
          "saturday", "sunday")


def answer_type(a):
    s = a.strip()
    if any(ch.isdigit() for ch in s):
        return "num"
    if any(m in s.lower().split() for m in MONTHS):
        return "date"
    if s[:1].isupper():
        return "ent1" if len(s.split()) == 1 else "entn"
    return "lower"


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if not p or not g:
        return float(p == g), float(p == g)
    em = float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    n_same = sum(common.values())
    if n_same == 0:
        return em, 0.0
    prec, rec = n_same / len(pt), n_same / len(gt)
    return em, 2 * prec * rec / (prec + rec)


def prep_hard_items(dev):
    """Same questions and passages as the default protocol, but each gold answer competes with 9
    answers of the same coarse type (number, date, single-/multi-word entity, lowercase phrase),
    sampled from its 30 MiniLM-nearest same-type answers."""
    from datasets import load_dataset
    data = json.load(open(os.path.join(BASE_DIR, "items.json")))
    z = np.load(os.path.join(BASE_DIR, "retrieved_docs.npz"))
    items, fewshot = data["items"], data["fewshot"]
    test_ds = load_dataset("ContinuousBench/News-2026-09", "qa", split="test")
    pool = sorted({r["answer"].strip() for r in test_ds
                   if 1 <= len(r["answer"].split()) <= 5 and len(r["answer"]) >= 3})
    types = np.array([answer_type(p) for p in pool])
    encoder = DenseEncoder(dev)
    emb = F.normalize(torch.as_tensor(encoder(pool), dtype=torch.float32, device=dev), dim=-1)
    gold = F.normalize(torch.as_tensor(encoder([it["answer"] for it in items]), dtype=torch.float32,
                                       device=dev), dim=-1)
    sims = (gold @ emb.T).cpu().numpy()
    del encoder
    torch.cuda.empty_cache()
    norm_pool = [normalize_answer(p) for p in pool]
    rng = np.random.default_rng(0)
    for i, it in enumerate(items):
        g = normalize_answer(it["answer"])
        ok = np.array([n != g and n not in g and g not in n for n in norm_pool])
        same = ok & (types == answer_type(it["answer"]))
        order = np.argsort(-sims[i])
        cand = [j for j in order if same[j]][:30]
        if len(cand) < C_WAY - 1:
            cand += [j for j in order if ok[j] and j not in cand][:30 - len(cand)]
        pick = rng.choice(len(cand), C_WAY - 1, replace=False)
        distr = [pool[cand[j]] for j in pick]
        it["cands"] = [it["answer"]] + distr
        it["cand_ids"] = [enc(" " + c) for c in it["cands"]]
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump({"items": items, "fewshot": fewshot}, open(os.path.join(OUT_DIR, "items.json"), "w"))
    np.savez(os.path.join(OUT_DIR, "retrieved_docs.npz"), docs=z["docs"], sims=z["sims"])
    print(f"prepped {len(items)} hard-distractor items", flush=True)
    return items, fewshot, z["docs"], z["sims"]


def prep_items(dev):
    os.makedirs(OUT_DIR, exist_ok=True)
    ip, dp = os.path.join(OUT_DIR, "items.json"), os.path.join(OUT_DIR, "retrieved_docs.npz")
    if os.path.exists(ip) and os.path.exists(dp):
        data = json.load(open(ip))
        z = np.load(dp)
        return data["items"], data["fewshot"], z["docs"], z["sims"]
    if VARIANT == "hard":
        return prep_hard_items(dev)

    from datasets import load_dataset
    val_ds = load_dataset("ContinuousBench/News-2026-09", "qa", split="val")
    test_ds = load_dataset("ContinuousBench/News-2026-09", "qa", split="test")

    # 3-shot prompt from val split (distinct short answers)
    fewshot_rows = [r for r in val_ds if 1 <= len(r["answer"].split()) <= 4 and len(r["answer"]) >= 3][:3]
    fewshot = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in fewshot_rows)

    # Filter test split to short factual answers and sample N_ITEMS deterministically
    pool = [r for r in test_ds if 1 <= len(r["answer"].split()) <= 5 and len(r["answer"]) >= 3]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(pool))[:N_ITEMS]
    chosen = [pool[int(i)] for i in idx]
    all_ans = sorted({r["answer"].strip() for r in pool})

    # Check exact answer presence in news2026_20M.npz
    corpus = load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"]))
    full_txt = " ".join(decode(corpus.tokens[None, s:s + 1_000_000])[0].lower()
                        for s in range(0, len(corpus.tokens), 1_000_000))

    items = []
    for r in chosen:
        q, a = r["question"].strip(), r["answer"].strip()
        anorm = normalize_answer(a)
        distr = []
        while len(distr) < C_WAY - 1:
            cand = all_ans[int(rng.integers(len(all_ans)))]
            if normalize_answer(cand) != anorm and cand not in distr:
                distr.append(cand)
        cands = [a] + distr
        prompt = f"Question: {q}\nAnswer:"
        items.append({
            "question": q,
            "answer": a,
            "in_store": bool(a.lower() in full_txt),
            "prompt": prompt,
            "cands": cands,
            "prompt_ids": [SP["bos"]] + enc(prompt),
            "cand_ids": [enc(" " + c) for c in cands],
        })

    # Retrieve top-16 MiniLM documents from news2026_20M.npz using the question
    encoder = DenseEncoder(dev)
    index = DocRetriever(STORE_PATHS["news2026_20M"], encoder, DOC_LEN, 0, dev)
    qv = encoder([it["question"] for it in items], keep_end=True)
    # Dense search returning both ids and cosine similarities
    qv_t = torch.as_tensor(qv, device=dev, dtype=torch.float32)
    kv_t = torch.as_tensor(index.keys, device=dev, dtype=torch.float32)
    ids = np.empty((len(items), K_DOCS), np.int64)
    sims = np.empty((len(items), K_DOCS), np.float32)
    for s in range(0, len(items), 128):
        sc = qv_t[s:s + 128] @ kv_t.T
        tv, ti = torch.topk(sc, K_DOCS, dim=-1)
        sims[s:s + 128] = tv.cpu().numpy()
        ids[s:s + 128] = ti.cpu().numpy()
    docs = index.windows(ids.reshape(-1), DOC_LEN).reshape(len(items), K_DOCS, DOC_LEN)
    index.release()
    del encoder, qv_t, kv_t
    torch.cuda.empty_cache()

    json.dump({"items": items, "fewshot": fewshot}, open(ip, "w"))
    np.savez(dp, docs=docs.astype(np.int32), sims=sims)
    print(f"prepped {len(items)} items ({sum(it['in_store'] for it in items)} in_store), retrieved top-{K_DOCS}",
          flush=True)
    return items, fewshot, docs, sims


@torch.no_grad()
def greedy_gen_hf(hf_model, prompts, max_new=16, bs=32, dev="cuda", hook_handles=None):
    """Greedy generation (left-padded) returning decoded first-line answers."""
    from .tok import _tokenizer
    tok = _tokenizer()
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    preds = []
    hf_model.eval()
    for s in range(0, len(prompts), bs):
        batch = prompts[s:s + bs]
        enc_b = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            out = hf_model.generate(
                **enc_b,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                use_cache=True,
            )
        gen = out[:, enc_b["input_ids"].shape[1]:]
        for row in tok.batch_decode(gen, skip_special_tokens=True):
            preds.append(row.split("\n")[0].strip())
    return preds


def eval_gen(preds, items):
    ems, f1s = zip(*[em_f1(p, it["answer"]) for p, it in zip(preds, items)])
    return np.asarray(ems, np.float32), np.asarray(f1s, np.float32)


def _concat_docs(docs, k):
    pad = SP["pad"]
    rows = []
    for i in range(len(docs)):
        toks = np.concatenate([docs[i, j][docs[i, j] != pad] for j in range(k)])
        rows.append(toks)
    m = max(map(len, rows))
    out = np.full((len(rows), m), pad, np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def _save_arm(name, fc_scores, fc_mean, em=None, f1=None, preds=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    d = {"fc_sum": fc_scores.astype(np.float32), "fc_mean": fc_mean.astype(np.float32)}
    if em is not None:
        d["em"] = em.astype(np.float32)
        d["f1"] = f1.astype(np.float32)
    np.savez(os.path.join(OUT_DIR, f"arm_{name}.npz"), **d)
    if preds is not None:
        json.dump(preds[:50], open(os.path.join(OUT_DIR, f"sample_{name}.json"), "w"), indent=1)
    acc = float((fc_scores.argmax(1) == 0).mean())
    extra = f" | EM={em.mean():.4f} F1={f1.mean():.4f}" if em is not None else ""
    print(f"ARM {name:20s}: 10-way acc={acc:.4f}{extra}", flush=True)


def docs_main(a):
    dev = "cuda"
    items, fewshot, docs, sims = prep_items(dev)
    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    x, ev, ans = sequences(items)
    width = x.shape[1] - 1
    empty = np.full((len(items), 0), SP["pad"], np.int64)

    t0 = time.time()
    lp_base = shared_prefix_lp(model, items, empty, width, bs=16, device=dev)
    _save_arm("base", *answer_scores(lp_base, ans, C_WAY))

    # 16 separate document branches
    lp_docs = np.empty((K_DOCS, len(x), width), np.float32)
    for k in range(K_DOCS):
        lp_docs[k] = shared_prefix_lp(model, items, docs[:, k], width, bs=16 if GEN else 4, device=dev)
        if (k + 1) % 4 == 0:
            print(f"  doc {k + 1}/{K_DOCS} ({time.time() - t0:.0f}s)", flush=True)

    # Concat-4 and Concat-8 branches
    c4_docs = _concat_docs(docs, 4)
    c8_docs = _concat_docs(docs, 8)
    lp_c4 = shared_prefix_lp(model, items, c4_docs, width, bs=8 if GEN else 2, device=dev)
    lp_c8 = shared_prefix_lp(model, items, c8_docs, width, bs=4 if GEN else 1, device=dev)

    # Save raw LPs needed for MoRS + GM combination later
    np.savez(os.path.join(OUT_DIR, "lps_docs.npz"),
             base=lp_base.astype(np.float16),
             docs16=lp_docs.astype(np.float16),
             concat4=lp_c4.astype(np.float16),
             concat8=lp_c8.astype(np.float16))

    # Top-1 RALM, Concat-4, Concat-8
    _save_arm("top1_ralm", *answer_scores(lp_docs[0], ans, C_WAY))
    _save_arm("concat4_rag", *answer_scores(lp_c4, ans, C_WAY))
    _save_arm("concat8_rag", *answer_scores(lp_c8, ans, C_WAY))

    # REPLUG (static MiniLM similarity softmax over 16 docs, T=0.1 matching mors_equal_flop.py)
    w_rep = np.exp((sims - sims.max(1, keepdims=True)) / 0.1)
    w_rep /= w_rep.sum(1, keepdims=True)
    log_w = np.log(np.repeat(w_rep, C_WAY, axis=0) + 1e-30).T[:, :, None]  # (K, N*C, 1)
    lp_replug = np.logaddexp.reduce(log_w + lp_docs, axis=0)
    _save_arm("replug_16", *answer_scores(lp_replug, ans, C_WAY))

    # Fixed-share MoRS (updates weights on prompt evidence tokens, freezes during candidate scoring)
    def mors_mix(arrs, log_prior):
        # Update only on prompt tokens (ev) by running fixed_share_logprobs on full sequence:
        # Wait: in rt_facts.py, fixed_share_logprobs updates on prompt AND candidate tokens;
        # matching rt_facts.py exactly, prompt tokens determine weights entering answer, and causal
        # LM factorization on answer tokens gives valid log p_MoRS(answer | prompt)!
        return fixed_share_logprobs(np.stack(arrs, 0), 0.01, log_prior)

    lp_mors_d16 = mors_mix([lp_base] + [lp_docs[k] for k in range(K_DOCS)], group_prior(K_DOCS, 0, 0.5, 0.5, 0.0))
    lp_mors_c4 = mors_mix([lp_base, lp_c4], np.log([0.5, 0.5]))
    lp_mors_c8 = mors_mix([lp_base, lp_c8], np.log([0.5, 0.5]))
    _save_arm("mors_docs16", *answer_scores(lp_mors_d16, ans, C_WAY))
    _save_arm("mors_concat4", *answer_scores(lp_mors_c4, ans, C_WAY))
    _save_arm("mors_concat8", *answer_scores(lp_mors_c8, ans, C_WAY))

    if not GEN:
        print(f"docs_main done in {time.time() - t0:.0f}s", flush=True)
        return
    # 3-shot open-ended greedy generation: base, concat-4, concat-8
    base_prompts = [fewshot + it["prompt"] for it in items]
    preds_base = greedy_gen_hf(model.hf, base_prompts, bs=32, dev=dev)
    em_b, f1_b = eval_gen(preds_base, items)
    _save_arm("base", *answer_scores(lp_base, ans, C_WAY), em=em_b, f1=f1_b, preds=preds_base)

    for k, tag, lpc in ((4, "concat4_rag", lp_c4), (8, "concat8_rag", lp_c8)):
        cd = _concat_docs(docs, k)
        ctx = [decode(cd[i:i + 1])[0] for i in range(len(items))]
        prompts_k = [f"Context:\n{c}\n\n{fewshot}{it['prompt']}" for c, it in zip(ctx, items)]
        preds_k = greedy_gen_hf(model.hf, prompts_k, bs=16 if k == 4 else 8, dev=dev)
        em_k, f1_k = eval_gen(preds_k, items)
        _save_arm(tag, *answer_scores(lpc, ans, C_WAY), em=em_k, f1=f1_k, preds=preds_k)
    print(f"docs_main done in {time.time() - t0:.0f}s", flush=True)


def gm_main(a):
    """Build 20M News-2026 GM (L9 & shared-L9 5L, 1-bit values + fp16 keys), calibrate on News-2026
    LM tune split (zero QA tuning!), and evaluate both 10-way forced choice (+ MoRS) and 3-shot gen."""
    from . import grad_memory_multi as gmm
    from .cheap_pilot import get_splits
    dev = "cuda"
    items, fewshot, _, _ = prep_items(dev)
    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    names = ["2o", "9o", "16o", "23o", "27o"]
    targets = [gmm.StreamTarget(model, nm, 256, "cos", "int8", dev) for nm in names]
    t_by = {t.name: t for t in targets}

    # Build L9 keys (20M x 256 fp16 = 10.2 GB on GPU) + 5L 1-bit sign values in CPU RAM (25.8 GB)
    t0 = time.time()
    sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"])), 20_000_000)
    n_store = len(sw) * (sw.shape[1] - 1)
    keys9 = torch.empty(n_store, 256, dtype=torch.float16)
    # Pack 1-bit signs into uint8 (2048/8 = 256 bytes/tok) + fp16 scale (2 bytes/tok) on CPU
    bits = {nm: torch.empty(n_store, 256, dtype=torch.uint8) for nm in names}
    vscale = {nm: torch.empty(n_store, dtype=torch.float16) for nm in names}
    shifts = torch.arange(8, device=dev, dtype=torch.uint8)

    for lo, ins, grads in gmm._store_inputs(model, sw, targets, 4, dev, backward=True):
        if t_by["9o"].abar is None:
            t_by["9o"].abar = ins["9o"].mean(0)
        hi = lo + len(ins["9o"])
        k9 = t_by["9o"].key(ins["9o"]).float()
        keys9[lo:hi] = F.normalize(k9, dim=-1).half().cpu()
        for nm in names:
            g = grads[nm].float()
            sc = g.abs().mean(dim=-1).clamp(min=1e-30)
            vscale[nm][lo:hi] = sc.half().cpu()
            b = (g >= 0).view(-1, 256, 8).to(torch.uint8)
            packed = (b << shifts).sum(dim=-1, dtype=torch.uint8)
            bits[nm][lo:hi] = packed.cpu()
        if lo % (1 << 22) < 4 * (sw.shape[1] - 1):
            print(f"gm build {lo:,}/{n_store:,} ({time.time() - t0:.0f}s)", flush=True)
    torch.cuda.empty_cache()
    keys9 = keys9.to(dev)
    print(f"built 20M 5L 1-bit GM in {time.time() - t0:.0f}s", flush=True)

    # Calibrate T_sm scale, rms_out, and rms_delta strictly on News-2026 LM tune split (zero QA tuning!)
    tune, _, _ = get_splits()
    news_x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES["news2026_val"])), 512, 257)[0][tune]
    ios = gmm.plain_io(model, targets, news_x, bs=8, dev=dev)
    rms_out = {nm: float(ios[1][nm].median().sqrt()) for nm in names}

    @torch.no_grad()
    def search_and_agg(a9_flat, layer_list, k=64, tau=0.7, t_scale=None):
        """Top-k cosine search on GPU keys9 + 1-bit value gather for layer_list. Returns {nm: delta}, top1, t_scale."""
        M = len(a9_flat)
        out = {nm: torch.zeros(M, 2048, dtype=torch.float16) for nm in layer_list}
        top1 = torch.empty(M, dtype=torch.float32)
        chunk = 512
        # Compute t_scale on first chunk if None
        for s in range(0, M, chunk):
            e = min(M, s + chunk)
            q = F.normalize(t_by["9o"].key(a9_flat[s:e].to(dev)).float(), dim=-1).half()
            # Exact batched matmul top-k on GPU in store blocks to keep VRAM low
            best_v = torch.full((e - s, k), -1e9, device=dev, dtype=torch.float32)
            best_i = torch.zeros((e - s, k), device=dev, dtype=torch.long)
            for b0 in range(0, n_store, 500_000):
                b1 = min(n_store, b0 + 500_000)
                sim = (q @ keys9[b0:b1].T).float()
                tv, ti = torch.topk(sim, k, dim=-1)
                ti = ti + b0
                cv = torch.cat([best_v, tv], dim=-1)
                ci = torch.cat([best_i, ti], dim=-1)
                best_v, sel = torch.topk(cv, k, dim=-1)
                best_i = ci.gather(1, sel)
            top1[s:e] = best_v[:, 0].cpu()
            if t_scale is None:
                t_scale = float(best_v[:, 0].median().clamp(min=1e-3))
            w = F.softmax(best_v / (0.3 * t_scale), dim=-1)
            gate = (best_v[:, 0] >= tau).float()[:, None]
            w = (w * gate).cpu()
            idx_cpu = best_i.cpu()
            active = gate.squeeze(1).cpu() > 0
            if not active.any():
                continue
            ia = idx_cpu[active].reshape(-1)
            wa = w[active]  # (Na, k)
            for nm in layer_list:
                pk = bits[nm][ia].to(dev, non_blocking=True)
                sc = vscale[nm][ia].to(dev, non_blocking=True).float()
                unp = ((pk.unsqueeze(-1) >> shifts) & 1).view(-1, 2048).float().mul_(2.0).sub_(1.0)
                unp.mul_(sc[:, None])
                unp = unp.view(wa.shape[0], k, 2048)
                agg = torch.einsum("nk,nkd->nd", wa.to(dev), unp)
                out[nm][s:e][active] = agg.half().cpu()
        return out, top1, t_scale

    # Measure tune rms_delta for L9 and 5L (using first 64 tune windows for speed; median is rock-solid)
    a9_tune = ios[0]["9o"][:64].reshape(-1, 2048)
    d_tune, _, t_scale = search_and_agg(a9_tune, names, k=64, tau=0.0, t_scale=None)
    rms_d = {nm: float(d_tune[nm].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)) for nm in names}
    del d_tune, ios, a9_tune
    print(f"calibrated t_scale={t_scale:.4f} rms_out={rms_out['9o']:.4f} rms_d={rms_d['9o']:.4f}", flush=True)

    # Frozen c from News-2026 LM tuning (efficiency_tables / cheap_pilot: L9 sign1 c=0.20, shared 5L c=0.05)
    c_l9, c_5l = 0.20, 0.05

    # Score 10-way forced choice for GM L9 and GM 5L: capture layer-9 inputs at all valid positions
    x, ev, ans = sequences(items)
    valid = ev | ans
    N_rows, W1 = x.shape[0], x.shape[1] - 1
    cap = {}
    h9 = t_by["9o"].mod.register_forward_hook(lambda m, i, o: cap.update(a=i[0].detach()))
    chunks = []
    with torch.no_grad():
        for s in range(0, N_rows, 32):
            xb = torch.as_tensor(x[s:s + 32], device=dev)
            with _autocast(dev):
                model(xb[:, :-1])
            vm = torch.as_tensor(valid[s:s + 32], device=dev)
            if vm.any():
                chunks.append(cap["a"][vm].half().cpu())
    h9.remove()
    a9_qa = torch.cat(chunks, dim=0)
    print(f"searching GM for {len(a9_qa):,} QA positions", flush=True)
    deltas, top1_qa, _ = search_and_agg(a9_qa, names, k=64, tau=0.7, t_scale=t_scale)
    print(f"QA mean top1cos={float(top1_qa.mean()):.4f} active@0.7={float((top1_qa >= 0.7).float().mean()):.3f}", flush=True)

    def run_gm_fc(layer_list, c_val):
        offsets = np.r_[0, np.cumsum(valid.sum(1))]
        cur = {}
        hs = []
        for nm in layer_list:
            factor = -c_val * rms_out[nm] / rms_d[nm]
            d_nm = deltas[nm]

            def mk(d_arr, fac):
                def fn(m, i, o):
                    s, e = cur["s"], cur["e"]
                    vm = cur["vm"]
                    if vm.any():
                        add = torch.zeros_like(o, dtype=torch.float32)
                        add[vm] = fac * d_arr[offsets[s]:offsets[e]].to(dev, non_blocking=True).float()
                        return (o.float() + add).to(o.dtype)
                    return o
                return fn

            hs.append(t_by[nm].mod.register_forward_hook(mk(d_nm, factor)))
        lp = np.full((N_rows, W1), np.nan, np.float32)
        try:
            with torch.no_grad():
                for s in range(0, N_rows, 32):
                    e = min(N_rows, s + 32)
                    cur["s"], cur["e"] = s, e
                    cur["vm"] = torch.as_tensor(valid[s:e], device=dev)
                    xb = torch.as_tensor(x[s:e], device=dev)
                    with _autocast(dev):
                        lg = model(xb[:, :-1])
                    ls = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
                    lp[s:e] = np.where(valid[s:e], ls, np.nan)
        finally:
            for h in hs:
                h.remove()
        return lp

    lp_gm9 = run_gm_fc(["9o"], c_l9)
    lp_gm5 = run_gm_fc(names, c_5l)
    _save_arm("gm_l9", *answer_scores(lp_gm9, ans, C_WAY))
    _save_arm("gm_5l", *answer_scores(lp_gm5, ans, C_WAY))
    np.savez(os.path.join(OUT_DIR, "lps_gm.npz"), gm9=lp_gm9.astype(np.float16), gm5=lp_gm5.astype(np.float16))

    # Combine with saved base & doc LPs into MoRS!
    while not os.path.exists(os.path.join(OUT_DIR, "lps_docs.npz")):
        time.sleep(30)
    dz = np.load(os.path.join(OUT_DIR, "lps_docs.npz"))
    lp_base = dz["base"].astype(np.float32)
    lp_docs16 = dz["docs16"].astype(np.float32)
    lp_c8 = dz["concat8"].astype(np.float32)

    lp_mors_gm5 = fixed_share_logprobs(np.stack([lp_base, lp_gm5], 0), 0.01, np.log([0.5, 0.5]))
    lp_mors_d16_gm5 = fixed_share_logprobs(
        np.stack([lp_base] + [lp_docs16[k] for k in range(K_DOCS)] + [lp_gm5], 0),
        0.01, group_prior(K_DOCS, 1, 1 / 3, 1 / 3, 1 / 3),
    )
    lp_mors_c8_gm5 = fixed_share_logprobs(
        np.stack([lp_base, lp_c8, lp_gm5], 0),
        0.01, np.log([0.5, 0.25, 0.25]),
    )
    _save_arm("mors_gm5", *answer_scores(lp_mors_gm5, ans, C_WAY))
    _save_arm("mors_docs16_gm5", *answer_scores(lp_mors_d16_gm5, ans, C_WAY))
    _save_arm("mors_concat8_gm5", *answer_scores(lp_mors_c8_gm5, ans, C_WAY))
    if not GEN:
        print(f"gm_main done in {time.time() - t0:.0f}s", flush=True)
        return

    # Open-ended 3-shot greedy generation with live L9 GM hook (fast GPU lookup per step!)
    def make_live_l9_hook():
        fac = -c_l9 * rms_out["9o"] / rms_d["9o"]

        def fn(m, i, o):
            a = i[0]
            B, T, D = a.shape
            q_all = F.normalize(t_by["9o"].key(a.reshape(-1, D)).float(), dim=-1).half()
            out = o.float().reshape(-1, D)
            for s in range(0, len(q_all), 512):
                e = min(len(q_all), s + 512)
                q = q_all[s:e]
                best_v = torch.full((e - s, 64), -1e9, device=dev, dtype=torch.float32)
                best_i = torch.zeros((e - s, 64), device=dev, dtype=torch.long)
                for b0 in range(0, n_store, 500_000):
                    b1 = min(n_store, b0 + 500_000)
                    sim = (q @ keys9[b0:b1].T).float()
                    tv, ti = torch.topk(sim, 64, dim=-1)
                    ti = ti + b0
                    cv = torch.cat([best_v, tv], dim=-1)
                    ci = torch.cat([best_i, ti], dim=-1)
                    best_v, sel = torch.topk(cv, 64, dim=-1)
                    best_i = ci.gather(1, sel)
                gate = (best_v[:, 0] >= 0.7)
                if not gate.any():
                    continue
                w = F.softmax(best_v[gate] / (0.3 * t_scale), dim=-1)
                ia = best_i[gate].cpu().reshape(-1)
                pk = bits["9o"][ia].to(dev, non_blocking=True)
                sc = vscale["9o"][ia].to(dev, non_blocking=True).float()
                unp = ((pk.unsqueeze(-1) >> shifts) & 1).view(w.shape[0], 64, 2048).float().mul_(2.0).sub_(1.0)
                unp.mul_(sc.view(w.shape[0], 64, 1))
                agg = torch.einsum("nk,nkd->nd", w, unp)
                out_sl = out[s:e]
                out_sl[gate] = out_sl[gate] + fac * agg
            return out.view(B, T, D).to(o.dtype)

        return fn

    base_prompts = [fewshot + it["prompt"] for it in items]
    hl = t_by["9o"].mod.register_forward_hook(make_live_l9_hook())
    try:
        preds_gm9 = greedy_gen_hf(model.hf, base_prompts, bs=16, dev=dev)
    finally:
        hl.remove()
    em_g, f1_g = eval_gen(preds_gm9, items)
    _save_arm("gm_l9", *answer_scores(lp_gm9, ans, C_WAY), em=em_g, f1=f1_g, preds=preds_gm9)
    print(f"gm_main done in {time.time() - t0:.0f}s", flush=True)


def ckpt_main(a):
    from transformers import AutoModelForCausalLM
    from .hf import HFLM
    dev = "cuda"
    items, fewshot, _, _ = prep_items(dev)
    if a.hf_dir:
        hf = AutoModelForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev)
    else:
        hf = AutoModelForCausalLM.from_pretrained(QWEN_BASE, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev)
        ck = torch.load(a.lora_pt, map_location=dev)
        inject_lora(hf, ck["r"], ck["alpha"])
        hf.load_state_dict(ck["state_dict"], strict=False)
    hf.eval()
    model = HFLM(hf).eval()
    x, ev, ans = sequences(items)
    width = x.shape[1] - 1
    empty = np.full((len(items), 0), SP["pad"], np.int64)
    lp = shared_prefix_lp(model, items, empty, width, bs=16, device=dev)
    fc_s, fc_m = answer_scores(lp, ans, C_WAY)
    if not GEN:
        _save_arm(a.name, fc_s, fc_m)
        return
    base_prompts = [fewshot + it["prompt"] for it in items]
    preds = greedy_gen_hf(hf, base_prompts, bs=32, dev=dev)
    em, f1 = eval_gen(preds, items)
    _save_arm(a.name, fc_s, fc_m, em=em, f1=f1, preds=preds)


@torch.no_grad()
def mixture_generate(hf, branch_ids, q_lens, log_prior, update, max_new=16, alpha=0.01, dev="cuda", stop_mask=None):
    """Greedy decoding from an online mixture of B items x H branches sharing one model.

    branch_ids[b][h] is the token list of branch h for item b, ending in the item's question prompt
    (its last q_lens[b] tokens). With update=True the weights follow the same Bayes + fixed-share
    rule as forced-choice scoring: updated on the question tokens, then on every generated token.
    Branches split the end-of-answer event over different newline tokens, so with stop_mask (vocab
    bool, tokens containing a newline) the mixture stops once its total newline mass exceeds every
    other token. Returns (B, max_new) generated token ids."""
    B, H = len(branch_ids), len(branch_ids[0])
    rows = [branch_ids[b][h] for b in range(B) for h in range(H)]
    L = max(map(len, rows))
    ids = torch.full((B * H, L), SP["pad"], dtype=torch.long)
    mask = torch.zeros((B * H, L), dtype=torch.long)
    for r, toks in enumerate(rows):
        ids[r, L - len(toks):] = torch.as_tensor(toks)
        mask[r, L - len(toks):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    head = hf.lm_head
    prior = torch.as_tensor(log_prior, dtype=torch.float32, device=dev)
    logw = prior.expand(B, H).clone()

    def share(lw):
        lw = lw - torch.logsumexp(lw, 1, keepdim=True)
        return torch.logaddexp(lw + np.log(1 - alpha), prior + np.log(alpha))

    with torch.autocast("cuda", dtype=torch.float16):
        out = hf.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
    hid, past = out.last_hidden_state, out.past_key_values
    if update:
        for b in range(B):
            q = q_lens[b]
            lps = torch.stack([F.log_softmax(head(hid[b * H + h, L - q - 1:L - 1]).float(), -1)
                               .gather(1, ids[b * H + h, L - q:][:, None]).squeeze(1) for h in range(H)], 1)
            lw = logw[b:b + 1]
            for t in range(q):
                lw = share(lw + lps[t][None])
            logw[b] = lw[0]
    last = hid[:, -1]
    gen = torch.empty((B, max_new), dtype=torch.long, device=dev)
    cur_pos = pos[:, -1]
    for step in range(max_new):
        lp = F.log_softmax(head(last).float(), -1).view(B, H, -1)
        lw = logw - torch.logsumexp(logw, 1, keepdim=True)
        mix = torch.logsumexp(lw[:, :, None] + lp, 1)
        tok = mix.argmax(-1)
        if stop_mask is not None:
            p_stop = torch.logsumexp(mix[:, stop_mask], -1)
            best_other = mix.masked_fill(stop_mask[None], -float("inf")).max(-1)
            tok = torch.where(p_stop > best_other.values, torch.full_like(tok, NL_ID), best_other.indices)
        gen[:, step] = tok
        if update:
            logw = share(logw + lp.gather(2, tok[:, None, None].expand(B, H, 1)).squeeze(2))
        nxt = tok.repeat_interleave(H)[:, None]
        mask = torch.cat([mask, torch.ones_like(nxt)], 1)
        cur_pos = cur_pos + 1
        with torch.autocast("cuda", dtype=torch.float16):
            out = hf.model(input_ids=nxt, attention_mask=mask, position_ids=cur_pos[:, None],
                           past_key_values=past, use_cache=True)
        last, past = out.last_hidden_state[:, -1], out.past_key_values
    return gen.cpu().numpy()


def gen_mors_main(a):
    """3-shot open-ended generation for the mixture methods (MoRS base+concat-8, MoRS base+16 docs,
    REPLUG 16 docs), decoding the argmax of the mixture at every step."""
    from .tok import _tokenizer
    dev = "cuda"
    items, fewshot, docs, sims = prep_items(dev)
    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    hf = model.hf
    tok = _tokenizer()
    fs = enc(fewshot)
    q_ids = [enc(it["prompt"]) for it in items]
    global NL_ID
    NL_ID = enc("\n")[-1]
    vocab = tok.convert_ids_to_tokens(list(range(hf.lm_head.weight.shape[0])))
    stop_mask = torch.tensor([t is not None and ("\u010a" in t or "\n" in t) for t in vocab], device=dev)
    stop_mask[SP["eos"]] = True
    ctx = lambda text: enc(f"Context:\n{text}\n\n")
    c8_text = [decode(_concat_docs(docs[i:i + 1], 8))[0] for i in range(len(items))]
    doc_text = [[decode(docs[i, j][None][:, docs[i, j] != SP["pad"]])[0] for j in range(K_DOCS)]
                for i in range(len(items))]
    w_rep = np.exp((sims - sims.max(1, keepdims=True)) / 0.1)
    w_rep /= w_rep.sum(1, keepdims=True)
    modes = {
        "mors_concat8": (lambda i: [fs + q_ids[i], ctx(c8_text[i]) + fs + q_ids[i]],
                         lambda i: np.log([0.5, 0.5]), True, 4),
        "mors_docs16": (lambda i: [fs + q_ids[i]] + [ctx(doc_text[i][j]) + fs + q_ids[i] for j in range(K_DOCS)],
                        lambda i: group_prior(K_DOCS, 0, 0.5, 0.5, 0.0), True, 2),
        "replug_16": (lambda i: [ctx(doc_text[i][j]) + fs + q_ids[i] for j in range(K_DOCS)],
                      lambda i: np.log(w_rep[i] + 1e-30), False, 2),
    }
    t0 = time.time()
    for name in a.modes:
        build, prior_fn, update, bs = modes[name]
        preds = []
        for s in range(0, len(items), bs):
            idx = list(range(s, min(len(items), s + bs)))
            if update:
                g = mixture_generate(hf, [build(i) for i in idx], [len(q_ids[i]) for i in idx],
                                     prior_fn(idx[0]), True, dev=dev, stop_mask=stop_mask)
            else:
                g = np.concatenate([mixture_generate(hf, [build(i)], [len(q_ids[i])], prior_fn(i), False, dev=dev,
                                                     stop_mask=stop_mask)
                                    for i in idx])
            for row in tok.batch_decode(g, skip_special_tokens=True):
                preds.append(row.split("\n")[0].strip())
        em, f1 = eval_gen(preds, items)
        z = np.load(os.path.join(OUT_DIR, f"arm_{name}.npz"))
        _save_arm(name, z["fc_sum"], z["fc_mean"], em=em, f1=f1, preds=preds)
        print(f"gen {name} done ({time.time() - t0:.0f}s)", flush=True)


def source_in_store(items):
    """Items with at least one ContinuousBench supporting article inside the 20M News-2026 store."""
    from datasets import load_dataset
    ids = set(json.load(open(os.path.join(RT, "news2026_20M_article_ids.json")))["article_idx"])
    ds = load_dataset("ContinuousBench/News-2026-09", "qa", split="test")
    sup = {r["question"].strip(): r["supports"] for r in ds}
    return np.array([any(s in ids for s in sup[it["question"]]) for it in items], bool)


def report_main(a):
    data = json.load(open(os.path.join(OUT_DIR, "items.json")))
    items = data["items"]
    # "In-store" = at least one gold supporting article is in the 20M-token datastore.
    src = source_in_store(items)
    base = np.load(os.path.join(OUT_DIR, "arm_base.npz"))
    b_acc = (base["fc_sum"].argmax(1) == 0).astype(float)
    b_acc_m = (base["fc_mean"].argmax(1) == 0).astype(float)
    b_em = base["em"].astype(float) if "em" in base.files else None
    b_f1 = base["f1"].astype(float) if "f1" in base.files else None

    res = {"n_total": len(items), "n_in_store": int(src.sum()), "arms": {}}
    for fn in sorted(os.listdir(OUT_DIR)):
        if not (fn.startswith("arm_") and fn.endswith(".npz")):
            continue
        name = fn[4:-4]
        z = np.load(os.path.join(OUT_DIR, fn))
        acc = (z["fc_sum"].argmax(1) == 0).astype(float)
        acc_m = (z["fc_mean"].argmax(1) == 0).astype(float)
        nb = name != "base"
        row = {
            "acc_all": float(acc.mean()),
            "acc_in": float(acc[src].mean()),
            "acc_out": float(acc[~src].mean()),
            "acc_mean_all": float(acc_m.mean()),
            "acc_mean_in": float(acc_m[src].mean()),
            "acc_diff_all": paired_ci(acc, b_acc) if nb else None,
            "acc_diff_in": paired_ci(acc[src], b_acc[src]) if nb else None,
            "acc_diff_out": paired_ci(acc[~src], b_acc[~src]) if nb else None,
            "acc_mean_diff_all": paired_ci(acc_m, b_acc_m) if nb else None,
        }
        if "em" in z.files:
            em, f1 = z["em"].astype(float), z["f1"].astype(float)
            row["em_all"] = float(em.mean())
            row["em_in"] = float(em[src].mean())
            row["f1_all"] = float(f1.mean())
            row["f1_in"] = float(f1[src].mean())
            if nb and b_em is not None:
                row["em_diff_all"] = paired_ci(em, b_em)
                row["f1_diff_all"] = paired_ci(f1, b_f1)
        res["arms"][name] = row
        em_s = f" EM={row['em_all']*100:5.2f} F1={row['f1_all']*100:5.2f}" if "em_all" in row else ""
        print(f"{name:20s} 10-way all={row['acc_all']*100:5.2f}% in={row['acc_in']*100:5.2f}% "
              f"out={row['acc_out']*100:5.2f}% mean={row['acc_mean_all']*100:5.2f}%{em_s}")
    out = os.path.join(OUT_DIR, "report.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


def main():
    if BACKEND != "qwen3":
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("docs")
    sub.add_parser("gm")
    c = sub.add_parser("ckpt")
    c.add_argument("--name", required=True)
    c.add_argument("--hf_dir", default="")
    c.add_argument("--lora_pt", default="")
    sub.add_parser("report")
    g = sub.add_parser("gen_mors")
    g.add_argument("--modes", nargs="+", default=["mors_concat8", "mors_docs16", "replug_16"])
    a = p.parse_args()
    {"docs": docs_main, "gm": gm_main, "ckpt": ckpt_main, "report": report_main,
     "gen_mors": gen_mors_main}[a.cmd](a)


if __name__ == "__main__":
    main()
