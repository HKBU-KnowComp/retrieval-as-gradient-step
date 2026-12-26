"""Empirical verification of Information Compression & Verifier-Guided Routing for Reasoning.

Tests four hypotheses on Qwen3-1.7B (`qwen3_1.7B_base_it`) using the decontaminated, disjoint
195k-item MetaMathQA store (`math_store.npz`), evaluated on full GSM8K (n=1,319) plus off-domain
forgetting (FineWeb NLL, Code NLL, Held-out Tulu-3 SFT NLL, IFEval):

  1. prep          Parse math_store Q&A, cluster via spherical k-means (K=16, K=64), compute
                   cosine deferral gating distributions across GSM8K/Math/FineWeb/Code/Tulu/IFEval.
  2. eval_ttt      Uncompressed local gradient updates (TTT-NN, 1-step & 3-step on top-16 math docs).
  3. eval_text     Text-level compression: De-lexicalized Skeletons & Distilled Abstract Playbooks
                   vs Raw Top-1 RAG on base_it and base_itdoc.
  4. train_lora    Parametric compression: Global LoRA bottleneck sweep (r in {1,4,16,64}) and
                   Localized Skill-LoRA Memory (K=16 clusters, K=64 clusters).
  5. eval_lora     Full GSM8K + off-domain NLL forgetting + cosine-gated Skill-LoRA routing
                   (Top-1 hard & Soft-Top-3 weighted blend) + IFEval.
  6. eval_verifier Deterministic Python AST Arithmetic-Step Verifier + Poisoned FineWeb
                   Immunization + Matched-Compute (N=8) Base SC vs Verifier-SC vs Verifier-Skill-LoRA.
"""
import argparse
import ast
import glob
import json
import math
import operator
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .qwen_post import Chat, Docs, POST, _jsonl, _left_pad, _query, gsm8k_correct, _boot
from .realtext import ROOT, RT, SP, VOCAB, load_corpus
from .tok import QWEN_BASE

OUT_DIR = os.path.join(ROOT, "runs", "compression_pilot")
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ---------------------------------------------------------------------------
# Fast pure-PyTorch LoRA (fp16 frozen base + fp32 LoRA params, zero peft dep)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float = None, rslora: bool = False):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = float(alpha if alpha is not None else (8.0 if rslora else 2 * r))
        self.scale = self.alpha / (math.sqrt(max(1, r)) if rslora else max(1, r))
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if self.r > 0:
            delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
            out = out + delta.to(out.dtype)
        return out


def inject_lora(model, r: int, alpha: float = None, rslora: bool = False):
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in TARGET_MODULES and isinstance(child, nn.Linear):
                lora = LoRALinear(child, r=r, alpha=alpha, rslora=rslora)
                setattr(module, child_name, lora)
                replaced[f"{name}.{child_name}" if name else child_name] = lora
    return replaced


def get_lora_state(lora_modules: dict):
    state = {}
    for k, m in lora_modules.items():
        state[k] = {
            "A": m.A.detach().cpu().half(),
            "B": m.B.detach().cpu().half(),
            "scale": m.scale,
            "r": m.r,
        }
    return state


def apply_merged_lora(model, state: dict, sign: float = 1.0, weight: float = 1.0):
    """Merge (+1) or unmerge (-1) a saved LoRA state dict directly into fp16 base linear weights."""
    mod_map = dict(model.named_modules())
    with torch.no_grad():
        for name, d in state.items():
            lin = mod_map[name]
            A = d["A"].to(device=lin.weight.device, dtype=torch.float32)
            B = d["B"].to(device=lin.weight.device, dtype=torch.float32)
            delta = (B @ A) * (sign * weight * float(d["scale"]))
            lin.weight.data.add_(delta.to(lin.weight.dtype))


def load_base_model(run_name="qwen3_1.7B_base_it", dtype=torch.float16, device="cuda"):
    from transformers import AutoModelForCausalLM
    path = os.path.join(ROOT, "runs", run_name, "hf")
    if not os.path.isdir(path):
        path = QWEN_BASE
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa")
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Deterministic Python AST Arithmetic-Step Verifier (zero oracle, safe AST)
# ---------------------------------------------------------------------------
_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}
_SAFE_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval_expr(expr: str):
    expr = expr.strip()
    if not expr or len(expr) > 80:
        return None
    # normalize math symbols commonly emitted in CoT
    expr = expr.replace(",", "").replace("$", "").replace("×", "*").replace("÷", "/")
    expr = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " * ", expr)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)
    # must contain at least one arithmetic operator to be a real calculation
    if not re.search(r"[\+\-\*/]", expr):
        return None
    if re.search(r"[A-Za-z_]", expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body
    except Exception:
        return None

    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNOPS:
            return _SAFE_UNOPS[type(n.op)](_ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            if isinstance(n.op, ast.Pow):
                r = _ev(n.right)
                if abs(r) > 12:
                    raise ValueError("exp too large")
                return _ev(n.left) ** r
            return _SAFE_BINOPS[type(n.op)](_ev(n.left), _ev(n.right))
        raise ValueError("unsupported")

    try:
        val = _ev(node)
        if math.isnan(val) or math.isinf(val):
            return None
        return float(val)
    except Exception:
        return None


_EQ_RE = re.compile(
    r"([\$]?-?\d[\d,]*(?:\.\d+)?%?(?:\s*[\+\-\*/×÷xX]\s*[\(]*[\$]?-?\d[\d,]*(?:\.\d+)?%?[\)]*)+)\s*=\s*[\$]?(-?\d[\d,]*(?:\.\d+)?)(%?)"
)


def extract_final_number(response: str):
    m = re.findall(r"The answer is:?\s*([^\n]+)", response)
    if m:
        s = m[0].replace(",", "").replace("$", "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", s)
        if nums:
            return float(nums[0]), True
    m2 = re.findall(r"####\s*([^\n]+)", response)
    if m2:
        s = m2[0].replace(",", "").replace("$", "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", s)
        if nums:
            return float(nums[0]), True
    s = response.replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not nums:
        return None, False
    return float(nums[-1]), False


def gsm8k_correct_first(response: str, gold: str) -> bool:
    pred, _ = extract_final_number(response)
    return pred is not None and abs(pred - float(gold.replace(",", ""))) < 1e-6


def _truncate_after_answer(resp: str) -> str:
    """Trim any hallucinated second problem generated after the first 'The answer is: <num>' line."""
    m = re.search(r"(The answer is:?\s*[^\n]+)", resp)
    if m:
        return resp[:m.end()]
    return resp


def _make_stop_criteria(tok, prompt_len: int, eos_ids: list):
    from transformers import StoppingCriteria, StoppingCriteriaList

    ans_ids = tok("The answer is:", add_special_tokens=False)["input_ids"]
    nl_id = tok("\n", add_special_tokens=False)["input_ids"][-1]
    eos_set = set(eos_ids)

    class StopAfterAnswer(StoppingCriteria):
        def __init__(self):
            self.done = None

        def __call__(self, input_ids, scores, **kwargs):
            B, T = input_ids.shape
            if self.done is None:
                self.done = [False] * B
            if T - prompt_len < 16 or (T - prompt_len) % 8 != 0:
                return False
            for b in range(B):
                if self.done[b]:
                    continue
                seq = input_ids[b, prompt_len:].tolist()
                if any(t in eos_set for t in seq):
                    self.done[b] = True
                    continue
                # Check if "The answer is:" appeared and at least 4 tokens followed
                L = len(ans_ids)
                for j in range(len(seq) - L - 3):
                    if seq[j:j + L] == ans_ids:
                        if nl_id in seq[j + L:] or (len(seq) - (j + L)) >= 12:
                            self.done[b] = True
                            break
            return all(self.done)

    return StoppingCriteriaList([StopAfterAnswer()])


def verify_cot(response: str):
    """Deterministically verify inline arithmetic equations and answer structure in a CoT."""
    n_ok, n_bad = 0, 0
    for m in _EQ_RE.finditer(response):
        lhs_s, rhs_s, pct = m.group(1), m.group(2), m.group(3)
        lhs = _safe_eval_expr(lhs_s)
        if lhs is None:
            continue
        try:
            rhs = float(rhs_s.replace(",", ""))
            if pct == "%":
                rhs_alt = rhs / 100.0
            else:
                rhs_alt = None
        except Exception:
            continue
        # tolerate standard 2-decimal rounding (e.g. 8/3 = 2.67)
        tol = max(1e-3, 0.015 * max(1.0, abs(lhs)))
        ok = abs(lhs - rhs) <= tol or (rhs_alt is not None and abs(lhs - rhs_alt) <= tol)
        if ok:
            n_ok += 1
        else:
            n_bad += 1

    pred, has_fmt = extract_final_number(response)
    has_hash = "####" in response
    # composite reliability score
    score = 0.0
    if pred is not None:
        score += 1.0
    if has_fmt:
        score += 1.0
    if has_hash:
        score += 0.3
    if n_ok + n_bad > 0:
        if n_bad == 0:
            score += 1.2 + 0.1 * min(n_ok, 5)
        else:
            score -= 1.5 * n_bad
    return {
        "pred": pred,
        "has_fmt": has_fmt,
        "n_ok": n_ok,
        "n_bad": n_bad,
        "score": float(score),
    }


# ---------------------------------------------------------------------------
# Subcommand 1: prep (parse math_store, spherical k-means, cosine gating stats)
# ---------------------------------------------------------------------------
def _first_window_indices(corpus):
    lengths = np.diff(corpus.offsets).astype(np.int64)
    counts = np.where(lengths >= 128, (lengths - 128) // 512 + 1, 1)
    return np.concatenate([[0], np.cumsum(counts)[:-1]])


def prep_main(argv):
    import faiss
    from transformers import AutoTokenizer
    from .rt_retrieval import DenseEncoder

    os.makedirs(OUT_DIR, exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument("--ks", type=int, nargs="+", default=[16, 64])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(QWEN_BASE)
    c = load_corpus(os.path.join(RT, "math_store.npz"))
    emb_all = np.load(os.path.join(RT, "dense_minilm_math_store.npy"), mmap_mode="r")
    first_w = _first_window_indices(c)
    doc_emb = np.asarray(emb_all[first_w], dtype=np.float32)
    norms = np.linalg.norm(doc_emb, axis=1, keepdims=True)
    doc_emb = doc_emb / np.maximum(norms, 1e-8)
    print(f"Loaded {len(doc_emb)} math_store doc embeddings ({doc_emb.shape}) in {time.time()-t0:.1f}s", flush=True)

    # Parse (question, answer) pairs from math_store.npz once & cache as jsonl
    qa_path = os.path.join(OUT_DIR, "math_store_qa.jsonl")
    if not os.path.exists(qa_path):
        print("Decoding & parsing 195k math_store Q&A pairs...", flush=True)
        valid_ids = []
        with open(qa_path + ".tmp", "w") as f:
            for i in range(c.n_docs):
                s, e = int(c.offsets[i]), int(c.offsets[i + 1])
                txt = tok.decode(c.tokens[s + 1:e - 1].tolist())
                if txt.startswith("Question: ") and "\nAnswer: " in txt:
                    q_part, a_part = txt[len("Question: "):].split("\nAnswer: ", 1)
                    if len(q_part.strip()) >= 8 and len(a_part.strip()) >= 8:
                        f.write(json.dumps({"doc_id": i, "q": q_part.strip(), "a": a_part.strip()}) + "\n")
                        valid_ids.append(i)
        os.replace(qa_path + ".tmp", qa_path)
        np.save(os.path.join(OUT_DIR, "valid_doc_ids.npy"), np.asarray(valid_ids, dtype=np.int64))
        print(f"Parsed {len(valid_ids)}/{c.n_docs} valid Q&A docs in {time.time()-t0:.1f}s", flush=True)
    else:
        valid_ids = np.load(os.path.join(OUT_DIR, "valid_doc_ids.npy"))
        print(f"Cached {len(valid_ids)} valid Q&A docs", flush=True)

    valid_emb = np.ascontiguousarray(doc_emb[valid_ids], dtype=np.float32)

    # Spherical k-means clustering for each K
    centroids_by_k = {}
    for K in a.ks:
        c_path = os.path.join(OUT_DIR, f"kmeans_K{K}_centroids.npy")
        l_path = os.path.join(OUT_DIR, f"kmeans_K{K}_labels.npy")
        if not (os.path.exists(c_path) and os.path.exists(l_path)):
            km = faiss.Kmeans(valid_emb.shape[1], K, niter=25, nredo=2, spherical=True, seed=a.seed, gpu=True)
            km.train(valid_emb)
            centroids = np.asarray(km.centroids, dtype=np.float32)
            centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
            _, labels = km.index.search(valid_emb, 1)
            labels = labels[:, 0].astype(np.int32)
            np.save(c_path, centroids)
            np.save(l_path, labels)
            counts = np.bincount(labels, minlength=K)
            print(f"K={K}: cluster sizes min={counts.min()}, med={int(np.median(counts))}, max={counts.max()}", flush=True)
        else:
            centroids = np.load(c_path)
        centroids_by_k[K] = centroids

    # Embed evaluation queries across domains with the EXACT same DenseEncoder for routing & cosine gating
    enc = DenseEncoder("cuda")
    domain_texts = {}
    gsm = _jsonl(os.path.join(POST, "gsm8k.jsonl"))
    domain_texts["gsm8k"] = [_query(r) for r in gsm]
    ife = _jsonl(os.path.join(POST, "ifeval.jsonl"))
    domain_texts["ifeval"] = [_query(r) for r in ife]
    held = _jsonl(os.path.join(POST, "heldout.jsonl"))
    domain_texts["heldout_math"] = [_query(r) for r in held if r["src"] == "math"]
    domain_texts["heldout_tulu"] = [_query(r) for r in held if r["src"] == "tulu"]

    for dom, fname in (("fineweb", "fineweb_val.npz"), ("code", "code_val.npz"), ("wiki", "wiki_val.npz")):
        vc = load_corpus(os.path.join(RT, fname))
        texts = []
        for i in range(min(300, vc.n_docs)):
            s, e = int(vc.offsets[i]), int(vc.offsets[i + 1])
            texts.append(tok.decode(vc.tokens[s + 1:min(e - 1, s + 257)].tolist()))
        domain_texts[dom] = texts

    gating_stats = {}
    for dom, texts in domain_texts.items():
        e_list = [enc(texts[i:i + 512], keep_end=True).detach().cpu().numpy() for i in range(0, len(texts), 512)]
        q_emb = np.concatenate(e_list, axis=0).astype(np.float32)
        q_emb /= np.maximum(np.linalg.norm(q_emb, axis=1, keepdims=True), 1e-8)
        np.save(os.path.join(OUT_DIR, f"qemb_{dom}.npy"), q_emb)
        gating_stats[dom] = {}
        for K, cents in centroids_by_k.items():
            sims = q_emb @ cents.T
            max_sim = sims.max(axis=1)
            gating_stats[dom][f"K{K}"] = {
                "mean": float(max_sim.mean()),
                "p10": float(np.percentile(max_sim, 10)),
                "p50": float(np.percentile(max_sim, 50)),
                "p90": float(np.percentile(max_sim, 90)),
                "frac_gt_0.40": float((max_sim >= 0.40).mean()),
                "frac_gt_0.45": float((max_sim >= 0.45).mean()),
                "frac_gt_0.50": float((max_sim >= 0.50).mean()),
                "frac_gt_0.55": float((max_sim >= 0.55).mean()),
            }
    json.dump(gating_stats, open(os.path.join(OUT_DIR, "gating_stats.json"), "w"), indent=2)
    print("\nCosine Gating Distributions (K=16):", flush=True)
    for dom, d in gating_stats.items():
        s = d["K16"]
        print(f"  {dom:14s}: mean={s['mean']:.3f}  p10={s['p10']:.3f}  p50={s['p50']:.3f}  p90={s['p90']:.3f}  "
              f">=0.45:{s['frac_gt_0.45']:.1%}  >=0.50:{s['frac_gt_0.50']:.1%}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: eval_ttt (Uncompressed local TTT-NN 1-step & 3-step gradient)
# ---------------------------------------------------------------------------
def eval_ttt_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base_it")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--k_docs", type=int, default=8)
    p.add_argument("--lora_r", type=int, default=0, help="0 = full-weight TTT, >0 = LoRA TTT")
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    a = p.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{a.run}_ttt_s{a.steps}_k{a.k_docs}_lr{a.lr:.0e}_r{a.lora_r}"
    out_path = os.path.join(OUT_DIR, f"gsm8k_{tag}.{a.shard}of{a.n_shards}.jsonl")

    chat = Chat()
    gsm = _jsonl(os.path.join(POST, "gsm8k.jsonl"))[:a.limit]
    ret = np.load(os.path.join(POST, "ret_gsm8k_math.npy"))
    docs = Docs("math")
    eos = [chat.ime, SP["eos"]]

    model = load_base_model(a.run, dtype=torch.float16)
    model.config.use_cache = False

    # Keep a clean CPU snapshot of target weights (last 8 layers or all layers? Use LoRA or full params!)
    # Full fp16 weights on GPU + fp32 AdamW is heavy; for clean TTT-NN, update all linear weights in
    # layers 14..27 (or full model with SGD/LoRA). Let's support both clean SGD on all layers & LoRA AdamW!
    if a.lora_r > 0:
        lora_mods = inject_lora(model, r=a.lora_r, alpha=8.0, rslora=True)
        trainable = [p for m in lora_mods.values() for p in (m.A, m.B)]
        scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 14)
    else:
        model = load_base_model(a.run, dtype=torch.float32)
        model.config.use_cache = False
        base_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        trainable = list(model.parameters())
        scaler = None

    idx = list(range(len(gsm)))[a.shard::a.n_shards]
    done = {json.loads(l)["id"] for l in open(out_path)} if os.path.exists(out_path) else set()
    idx = [i for i in idx if gsm[i]["id"] not in done]

    t0 = time.time()
    with open(out_path, "a") as f:
        for step_i, i in enumerate(idx):
            r = gsm[i]
            # Parse top k_docs retrieved math store items into ChatML training examples
            ex_ids, ex_masks = [], []
            for wid in ret[i, :a.k_docs]:
                txt = chat.tok.decode(docs.get(int(wid)))
                if txt.startswith("Question: ") and "\nAnswer: " in txt:
                    q_s, a_s = txt[len("Question: "):].split("\nAnswer: ", 1)
                    ids, msk = chat.encode([{"role": "user", "content": q_s.strip()},
                                            {"role": "assistant", "content": a_s.strip()}], None, train=True)
                    if len(ids) <= 768:
                        ex_ids.append(ids)
                        ex_masks.append(msk)

            # Reset weights before adapting
            if a.lora_r > 0:
                with torch.no_grad():
                    for m in lora_mods.values():
                        nn.init.kaiming_uniform_(m.A, a=math.sqrt(5))
                        m.B.zero_()
                opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
            else:
                with torch.no_grad():
                    for k, p_t in model.named_parameters():
                        p_t.copy_(base_snap[k], non_blocking=True)
                opt = torch.optim.SGD(trainable, lr=a.lr)

            # Run a.steps gradient steps on the retrieved neighbors
            if ex_ids:
                model.train()
                model.config.use_cache = False
                T = max(len(x) for x in ex_ids)
                bx = torch.full((len(ex_ids), T), SP["eos"], dtype=torch.long, device="cuda")
                bm = torch.zeros((len(ex_ids), T), dtype=torch.long, device="cuda")
                bt = torch.zeros((len(ex_ids), T), dtype=torch.float32, device="cuda")
                for b, (ids, msk) in enumerate(zip(ex_ids, ex_masks)):
                    bx[b, :len(ids)] = torch.tensor(ids, device="cuda")
                    bm[b, :len(ids)] = 1
                    bt[b, :len(ids)] = torch.tensor(msk, dtype=torch.float32, device="cuda")
                for _ in range(a.steps):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        h = model.model(input_ids=bx, attention_mask=bm, use_cache=False).last_hidden_state[:, :-1]
                    active = bt[:, 1:] > 0.5
                    if active.any():
                        logits_act = model.lm_head(h[active]).float()
                        loss = F.cross_entropy(logits_act, bx[:, 1:][active], reduction="mean")
                        if scaler is not None:
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            scaler.step(opt)
                            scaler.update()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            opt.step()

            # Generate greedy answer on test question
            model.eval()
            model.config.use_cache = True
            q_ids, _ = chat.encode([{"role": "user", "content": r["question"]}], None, train=False)
            qx = torch.tensor([q_ids], dtype=torch.long, device="cuda")
            qm = torch.ones_like(qx)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                y = model.generate(input_ids=qx, attention_mask=qm, max_new_tokens=512,
                                   do_sample=False, temperature=None, top_p=None, top_k=None,
                                   eos_token_id=eos, pad_token_id=SP["eos"],
                                   stopping_criteria=_make_stop_criteria(chat.tok, qx.shape[1], eos))
            gen_ids = y[0, qx.shape[1]:].cpu().numpy()
            stop = np.flatnonzero(np.isin(gen_ids, eos))
            gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
            resp = _truncate_after_answer(chat.tok.decode(gen_ids.tolist()))
            rec = {"id": r["id"], "response": resp, "acc": float(gsm8k_correct_first(resp, r["gold"])),
                   "n_tokens": int(len(gen_ids))}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (step_i + 1) % 25 == 0 or step_i + 1 == len(idx):
                print(f"[{tag} s{a.shard}] {step_i+1}/{len(idx)} ({time.time()-t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: eval_text (De-lexicalized Skeleton & Distilled Abstract Playbook)
# ---------------------------------------------------------------------------
def delexicalize_math_doc(text: str) -> str:
    """Compress a raw MetaMathQA Q&A into a number-stripped, entity-light reasoning skeleton."""
    # Replace dollar amounts and numbers with sequential symbolic slots <N1>, <N2>, ...
    seen = {}
    counter = [0]

    def _sub_num(m):
        val = m.group(0)
        if val not in seen:
            counter[0] += 1
            seen[val] = f"<N{counter[0]}>"
        return seen[val]

    # Strip final answer line to avoid numeric leakage
    text = re.sub(r"####.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"The answer is:.*$", "", text, flags=re.MULTILINE)
    skel = re.sub(r"\$?\b\d+(?:,\d{3})*(?:\.\d+)?%?\b", _sub_num, text)
    # Keep only the Answer reasoning structure (compact!)
    if "\nAnswer: " in skel:
        q_part, a_part = skel.split("\nAnswer: ", 1)
        return f"Abstract Reasoning Pattern (values replaced by symbols):\n{a_part.strip()}"
    return f"Abstract Reasoning Pattern:\n{skel.strip()}"


def distill_cluster_playbooks(model, chat, K=16):
    """Use the model itself to distill 16 number-free abstract reasoning checklists, one per skill cluster."""
    pb_path = os.path.join(OUT_DIR, f"playbooks_K{K}.json")
    if os.path.exists(pb_path):
        return json.load(open(pb_path))

    qa_rows = _jsonl(os.path.join(OUT_DIR, "math_store_qa.jsonl"))
    labels = np.load(os.path.join(OUT_DIR, f"kmeans_K{K}_labels.npy"))
    centroids = np.load(os.path.join(OUT_DIR, f"kmeans_K{K}_centroids.npy"))
    valid_ids = np.load(os.path.join(OUT_DIR, "valid_doc_ids.npy"))
    c = load_corpus(os.path.join(RT, "math_store.npz"))
    emb_all = np.load(os.path.join(RT, "dense_minilm_math_store.npy"), mmap_mode="r")
    first_w = _first_window_indices(c)
    doc_emb = np.asarray(emb_all[first_w[valid_ids]], dtype=np.float32)
    doc_emb /= np.maximum(np.linalg.norm(doc_emb, axis=1, keepdims=True), 1e-8)

    playbooks = {}
    eos = [chat.ime, SP["eos"]]
    for k in range(K):
        members = np.flatnonzero(labels == k)
        sims = doc_emb[members] @ centroids[k]
        top3 = members[np.argsort(sims)[::-1][:3]]
        ex_str = "\n\n".join(
            f"Example {j+1}:\nQ: {qa_rows[idx]['q']}\nA: {qa_rows[idx]['a'][:400]}"
            for j, idx in enumerate(top3)
        )
        prompt = (
            "Read these 3 math problems from the same problem family and write a VERY concise "
            "(3 bullet points, max 60 words) abstract problem-solving strategy. "
            "Do NOT include any specific numbers, names, or concrete answers from the examples—only general algebraic steps and common pitfalls.\n\n"
            + ex_str
        )
        ids, _ = chat.encode([{"role": "user", "content": prompt}], None, train=False)
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        with torch.no_grad():
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=120,
                               do_sample=False, temperature=None, top_p=None, top_k=None,
                               eos_token_id=eos, pad_token_id=SP["eos"])
        g = y[0, x.shape[1]:].cpu().numpy()
        stop = np.flatnonzero(np.isin(g, eos))
        g = g[:stop[0]] if len(stop) else g
        playbooks[str(k)] = chat.tok.decode(g.tolist()).strip()
        print(f"Playbook cluster {k}: {playbooks[str(k)][:120]}...", flush=True)
    json.dump(playbooks, open(pb_path, "w"), indent=2)
    return playbooks


def eval_text_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base_it")
    p.add_argument("--mode", choices=["raw_top1", "delex_top1", "playbook_K16", "playbook_sys_K16"], required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    a = p.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"gsm8k_{a.run}_{a.mode}.{a.shard}of{a.n_shards}.jsonl")
    chat = Chat()
    gsm = _jsonl(os.path.join(POST, "gsm8k.jsonl"))
    ret = np.load(os.path.join(POST, "ret_gsm8k_math.npy"))
    docs = Docs("math")
    eos = [chat.ime, SP["eos"]]
    model = load_base_model(a.run, dtype=torch.float16)

    playbooks = None
    cluster_assign = None
    if "playbook" in a.mode:
        if a.shard == 0:
            playbooks = distill_cluster_playbooks(model, chat, K=16)
        else:
            pb_path = os.path.join(OUT_DIR, "playbooks_K16.json")
            while not os.path.exists(pb_path):
                time.sleep(1)
            playbooks = json.load(open(pb_path))
        q_emb = np.load(os.path.join(OUT_DIR, "qemb_gsm8k.npy"))
        cents = np.load(os.path.join(OUT_DIR, "kmeans_K16_centroids.npy"))
        cluster_assign = (q_emb @ cents.T).argmax(axis=1)

    idx = list(range(len(gsm)))[a.shard::a.n_shards]
    done = {json.loads(l)["id"] for l in open(out_path)} if os.path.exists(out_path) else set()
    idx = [i for i in idx if gsm[i]["id"] not in done]

    t0 = time.time()
    with open(out_path, "a") as f:
        for s in range(0, len(idx), a.batch_size):
            batch_i = idx[s:s + a.batch_size]
            prompts = []
            for i in batch_i:
                r = gsm[i]
                if a.mode == "raw_top1":
                    doc_ids = docs.get(int(ret[i, 0]))[:384]
                    ids, _ = chat.encode([{"role": "user", "content": r["question"]}], doc_ids, train=False)
                elif a.mode == "delex_top1":
                    raw = chat.tok.decode(docs.get(int(ret[i, 0])))
                    skel = delexicalize_math_doc(raw)
                    doc_ids = chat.e(skel)[:384]
                    ids, _ = chat.encode([{"role": "user", "content": r["question"]}], doc_ids, train=False)
                elif a.mode == "playbook_K16":
                    pb = playbooks[str(int(cluster_assign[i]))]
                    doc_ids = chat.e("General Problem-Solving Checklist:\n" + pb)[:200]
                    ids, _ = chat.encode([{"role": "user", "content": r["question"]}], doc_ids, train=False)
                elif a.mode == "playbook_sys_K16":
                    pb = playbooks[str(int(cluster_assign[i]))]
                    msgs = [{"role": "system", "content": "Follow this concise math strategy:\n" + pb},
                            {"role": "user", "content": r["question"]}]
                    ids, _ = chat.encode(msgs, None, train=False)
                prompts.append(ids)
            x, m = _left_pad(prompts, SP["eos"])
            with torch.no_grad():
                y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=512,
                                   do_sample=False, temperature=None, top_p=None, top_k=None,
                                   eos_token_id=eos, pad_token_id=SP["eos"])
            y = y[:, x.shape[1]:].cpu().numpy()
            for b, i in enumerate(batch_i):
                gen_ids = y[b]
                stop = np.flatnonzero(np.isin(gen_ids, eos))
                gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
                resp = chat.tok.decode(gen_ids.tolist())
                rec = {"id": gsm[i]["id"], "response": resp, "acc": float(gsm8k_correct(resp, gsm[i]["gold"])),
                       "n_tokens": int(len(gen_ids))}
                f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{a.run} {a.mode} s{a.shard}] {min(s+a.batch_size, len(idx))}/{len(idx)} ({time.time()-t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 4: train_lora (Global bottleneck sweep & Clustered Skill-LoRAs)
# ---------------------------------------------------------------------------
def train_lora_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base_it")
    p.add_argument("--name", required=True)
    p.add_argument("--r", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.0, help="0 => 8.0 if rslora else 2*r")
    p.add_argument("--rslora", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--K", type=int, default=1, help="1 => global, >1 => clustered skill LoRAs")
    p.add_argument("--clusters", type=int, nargs="*", default=None, help="subset of cluster ids to train")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    save_dir = os.path.join(OUT_DIR, "loras", a.name)
    os.makedirs(save_dir, exist_ok=True)
    chat = Chat()
    qa_rows = _jsonl(os.path.join(OUT_DIR, "math_store_qa.jsonl"))
    labels = None if a.K == 1 else np.load(os.path.join(OUT_DIR, f"kmeans_K{a.K}_labels.npy"))

    cluster_list = [0] if a.K == 1 else (a.clusters if a.clusters is not None else list(range(a.K)))
    alpha = a.alpha if a.alpha > 0 else (8.0 if a.rslora else float(2 * a.r))

    model = load_base_model(a.run, dtype=torch.float16)
    model.config.use_cache = False
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora_mods = inject_lora(model, r=a.r, alpha=alpha, rslora=a.rslora)
    n_params = sum(p.numel() for m in lora_mods.values() for p in (m.A, m.B))
    print(f"LoRA {a.name}: r={a.r}, alpha={alpha}, rslora={a.rslora}, trainable={n_params/1e6:.2f}M, K={a.K}, steps={a.steps}", flush=True)

    grad_acc = a.bs // a.micro
    assert grad_acc * a.micro == a.bs

    for cid in cluster_list:
        ckpt_path = os.path.join(save_dir, f"c{cid}.pt")
        if os.path.exists(ckpt_path):
            print(f"Skipping existing {ckpt_path}", flush=True)
            continue
        t0 = time.time()
        rng = np.random.default_rng(a.seed + cid * 1009)
        pool = np.arange(len(qa_rows)) if a.K == 1 else np.flatnonzero(labels == cid)
        # Re-init LoRA weights cleanly for each cluster
        with torch.no_grad():
            for m in lora_mods.values():
                nn.init.kaiming_uniform_(m.A, a=math.sqrt(5))
                m.B.zero_()
        trainable = [p for m in lora_mods.values() for p in (m.A, m.B)]
        opt = torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 14)

        # Sample enough items for a.steps * a.bs
        needed = a.steps * a.bs
        if len(pool) >= needed:
            order = rng.choice(pool, size=needed, replace=False)
        else:
            reps = (needed // len(pool)) + 2
            order = np.concatenate([rng.permutation(pool) for _ in range(reps)])[:needed]

        model.train()
        losses = []
        warmup = max(10, a.steps // 10)
        for step in range(a.steps):
            if step < warmup:
                lr_now = a.lr * (step + 1) / warmup
            else:
                frac = (step - warmup) / max(1, a.steps - warmup)
                lr_now = a.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr_now

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for ga in range(grad_acc):
                sl = order[step * a.bs + ga * a.micro: step * a.bs + (ga + 1) * a.micro]
                enc_ids, enc_msk = [], []
                for idx_r in sl:
                    row = qa_rows[int(idx_r)]
                    ids, msk = chat.encode([{"role": "user", "content": row["q"]},
                                            {"role": "assistant", "content": row["a"]}], None, train=True)
                    if len(ids) > 640:
                        ids, msk = ids[:640], msk[:640]
                    enc_ids.append(ids)
                    enc_msk.append(msk)
                T = max(len(x) for x in enc_ids)
                bx = torch.full((len(enc_ids), T), SP["eos"], dtype=torch.long, device="cuda")
                bm = torch.zeros((len(enc_ids), T), dtype=torch.long, device="cuda")
                bt = torch.zeros((len(enc_ids), T), dtype=torch.float32, device="cuda")
                for b, (ids, msk) in enumerate(zip(enc_ids, enc_msk)):
                    bx[b, :len(ids)] = torch.tensor(ids, device="cuda")
                    bm[b, :len(ids)] = 1
                    bt[b, :len(ids)] = torch.tensor(msk, dtype=torch.float32, device="cuda")
                h = model.model(input_ids=bx, attention_mask=bm, use_cache=False).last_hidden_state[:, :-1]
                active = bt[:, 1:] > 0.5
                if active.any():
                    h_act = h[active]
                    y_act = bx[:, 1:][active]
                    logits_act = model.lm_head(h_act).float()
                    loss = F.cross_entropy(logits_act, y_act, reduction="mean")
                    scaler.scale(loss / grad_acc).backward()
                    step_loss += float(loss.item()) / grad_acc
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(step_loss)
            if (step + 1) % 50 == 0 or step + 1 == a.steps:
                print(f"[{a.name} c{cid}] step {step+1}/{a.steps} loss={np.mean(losses[-20:]):.4f} "
                      f"lr={lr_now:.1e} ({time.time()-t0:.0f}s)", flush=True)

        torch.save({
            "meta": {"name": a.name, "cid": cid, "K": a.K, "r": a.r, "alpha": alpha,
                     "steps": a.steps, "bs": a.bs, "lr": a.lr, "pool_size": int(len(pool)),
                     "final_loss": float(np.mean(losses[-20:]))},
            "state": get_lora_state(lora_mods),
        }, ckpt_path)


# ---------------------------------------------------------------------------
# Subcommand 5: eval_lora (GSM8K + Off-domain NLL forgetting + Gating)
# ---------------------------------------------------------------------------
def _eval_corpus_nll(model, npz_name: str, n_windows: int = 128, seq_len: int = 512):
    c = load_corpus(os.path.join(RT, npz_name))
    tot_nll, tot_tok = 0.0, 0
    batch = []
    for i in range(min(n_windows, c.n_docs)):
        s, e = int(c.offsets[i]), int(c.offsets[i + 1])
        toks = c.tokens[s:min(e, s + seq_len)].astype(np.int64)
        if len(toks) >= 32:
            batch.append(toks)
    with torch.no_grad():
        for s in range(0, len(batch), 4):
            sub = batch[s:s + 4]
            T = max(len(x) for x in sub)
            x = torch.full((len(sub), T), SP["eos"], dtype=torch.long, device="cuda")
            m = torch.zeros((len(sub), T), dtype=torch.long, device="cuda")
            for b, arr in enumerate(sub):
                x[b, :len(arr)] = torch.tensor(arr, device="cuda")
                m[b, :len(arr)] = 1
            logits = model(input_ids=x, attention_mask=m, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   x[:, 1:].reshape(-1), reduction="none").view_as(x[:, 1:])
            mask = m[:, 1:].float()
            tot_nll += float((loss * mask).sum().item())
            tot_tok += int(mask.sum().item())
    return tot_nll / max(1, tot_tok)


def _eval_tulu_nll(model, chat, n_items: int = 200):
    rows = [r for r in _jsonl(os.path.join(POST, "heldout.jsonl")) if r["src"] == "tulu"][:n_items]
    tot_nll, tot_tok = 0.0, 0
    with torch.no_grad():
        for r in rows:
            ids, msk = chat.encode(r["messages"], None, train=True)
            if len(ids) > 1536 or sum(msk) == 0:
                continue
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            m = torch.ones_like(x)
            logits = model(input_ids=x, attention_mask=m, use_cache=False).logits
            loss = F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="none")
            tm = torch.tensor(msk[1:], dtype=torch.float32, device="cuda")
            tot_nll += float((loss * tm).sum().item())
            tot_tok += int(tm.sum().item())
    return tot_nll / max(1, tot_tok)


def eval_lora_main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base_it")
    p.add_argument("--lora_name", required=True, help="'base' for base model, or folder under loras/")
    p.add_argument("--routing", choices=["global", "top1", "soft_top3"], default="global")
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--tau", type=float, default=0.0, help="cosine deferral gate; <tau => base model")
    p.add_argument("--temp", type=float, default=0.05, help="softmax temperature for soft_top3")
    p.add_argument("--scale", type=float, default=1.0, help="adapter weight multiplier")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_forgetting", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    a = p.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{a.run}_{a.lora_name}_{a.routing}_tau{a.tau:.2f}_sc{a.scale:.2f}"
    out_path = os.path.join(OUT_DIR, f"gsm8k_lora_{tag}.{a.shard}of{a.n_shards}.jsonl")

    chat = Chat()
    gsm = _jsonl(os.path.join(POST, "gsm8k.jsonl"))
    eos = [chat.ime, SP["eos"]]
    model = load_base_model(a.run, dtype=torch.float16)

    # Off-domain forgetting check (on shard 0 only)
    if a.eval_forgetting and a.shard == 0:
        if a.lora_name != "base" and a.routing == "global":
            ck = torch.load(os.path.join(OUT_DIR, "loras", a.lora_name, "c0.pt"), map_location="cpu")
            apply_merged_lora(model, ck["state"], sign=+1.0, weight=a.scale)
        fw_nll = _eval_corpus_nll(model, "fineweb_val.npz", n_windows=128)
        cd_nll = _eval_corpus_nll(model, "code_val.npz", n_windows=128)
        tu_nll = _eval_tulu_nll(model, chat, n_items=200)
        if a.lora_name != "base" and a.routing == "global":
            apply_merged_lora(model, ck["state"], sign=-1.0, weight=a.scale)
        f_res = {"tag": tag, "fineweb_nll": fw_nll, "code_nll": cd_nll, "tulu_nll": tu_nll}
        json.dump(f_res, open(os.path.join(OUT_DIR, f"forgetting_{tag}.json"), "w"), indent=2)
        print(f"Forgetting [{tag}]: FineWeb={fw_nll:.4f}, Code={cd_nll:.4f}, Tulu={tu_nll:.4f}", flush=True)

    # GSM8K evaluation
    idx = list(range(len(gsm)))[a.shard::a.n_shards]
    done = {json.loads(l)["id"] for l in open(out_path)} if os.path.exists(out_path) else set()
    idx = [i for i in idx if gsm[i]["id"] not in done]
    if not idx:
        return

    t0 = time.time()
    if a.lora_name == "base" or a.routing == "global":
        ck = None
        if a.lora_name != "base":
            ck = torch.load(os.path.join(OUT_DIR, "loras", a.lora_name, "c0.pt"), map_location="cpu")
            apply_merged_lora(model, ck["state"], sign=+1.0, weight=a.scale)
        with open(out_path, "a") as f:
            for s in range(0, len(idx), a.batch_size):
                bi = idx[s:s + a.batch_size]
                prompts = [chat.encode([{"role": "user", "content": gsm[i]["question"]}], None, train=False)[0]
                           for i in bi]
                x, m = _left_pad(prompts, SP["eos"])
                with torch.no_grad():
                    y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=512,
                                       do_sample=False, temperature=None, top_p=None, top_k=None,
                                       eos_token_id=eos, pad_token_id=SP["eos"])
                y = y[:, x.shape[1]:].cpu().numpy()
                for b, i in enumerate(bi):
                    gen_ids = y[b]
                    stop = np.flatnonzero(np.isin(gen_ids, eos))
                    gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
                    resp = chat.tok.decode(gen_ids.tolist())
                    f.write(json.dumps({"id": gsm[i]["id"], "response": resp,
                                        "acc": float(gsm8k_correct(resp, gsm[i]["gold"])),
                                        "n_tokens": int(len(gen_ids))}) + "\n")
                f.flush()
        if ck is not None:
            apply_merged_lora(model, ck["state"], sign=-1.0, weight=a.scale)
    elif a.routing == "top1":
        q_emb = np.load(os.path.join(OUT_DIR, "qemb_gsm8k.npy"))
        cents = np.load(os.path.join(OUT_DIR, f"kmeans_K{a.K}_centroids.npy"))
        sims = q_emb @ cents.T
        best_c = sims.argmax(axis=1)
        best_s = sims.max(axis=1)
        # Group queries by assigned cluster (-1 => deferred to base)
        groups = defaultdict(list)
        for i in idx:
            cid = int(best_c[i]) if best_s[i] >= a.tau else -1
            groups[cid].append(i)
        with open(out_path, "a") as f:
            for cid, g_idx in sorted(groups.items()):
                ck = None
                if cid >= 0:
                    ck = torch.load(os.path.join(OUT_DIR, "loras", a.lora_name, f"c{cid}.pt"), map_location="cpu")
                    apply_merged_lora(model, ck["state"], sign=+1.0, weight=a.scale)
                for s in range(0, len(g_idx), a.batch_size):
                    bi = g_idx[s:s + a.batch_size]
                    prompts = [chat.encode([{"role": "user", "content": gsm[i]["question"]}], None, train=False)[0]
                               for i in bi]
                    x, m = _left_pad(prompts, SP["eos"])
                    with torch.no_grad():
                        y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=512,
                                           do_sample=False, temperature=None, top_p=None, top_k=None,
                                           eos_token_id=eos, pad_token_id=SP["eos"],
                                           stopping_criteria=_make_stop_criteria(chat.tok, x.shape[1], eos))
                    y = y[:, x.shape[1]:].cpu().numpy()
                    for b, i in enumerate(bi):
                        gen_ids = y[b]
                        stop = np.flatnonzero(np.isin(gen_ids, eos))
                        gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
                        resp = _truncate_after_answer(chat.tok.decode(gen_ids.tolist()))
                        f.write(json.dumps({"id": gsm[i]["id"], "response": resp, "cid": cid,
                                            "cos": float(best_s[i]),
                                            "acc": float(gsm8k_correct_first(resp, gsm[i]["gold"])),
                                            "n_tokens": int(len(gen_ids))}) + "\n")
                    f.flush()
                if ck is not None:
                    apply_merged_lora(model, ck["state"], sign=-1.0, weight=a.scale)
    elif a.routing == "soft_top3":
        # Merge weighted top-3 adapters per query (or cluster-pair); cache all K states in CPU RAM (~140MB!)
        q_emb = np.load(os.path.join(OUT_DIR, "qemb_gsm8k.npy"))
        cents = np.load(os.path.join(OUT_DIR, f"kmeans_K{a.K}_centroids.npy"))
        sims = q_emb @ cents.T
        all_states = {
            c: torch.load(os.path.join(OUT_DIR, "loras", a.lora_name, f"c{c}.pt"), map_location="cpu")["state"]
            for c in range(a.K)
        }
        # Save exact clean base weights for zero-drift restore
        mod_map = dict(model.named_modules())
        base_w = {name: mod_map[name].weight.data.clone() for name in all_states[0]}
        # Pre-upload A, B to GPU for <3ms merge
        gpu_states = {
            c: {name: (d["A"].cuda().float(), d["B"].cuda().float(), float(d["scale"]))
                for name, d in st.items()}
            for c, st in all_states.items()
        }
        # Group by top-3 tuple so identical top-3 share one merge? Better: merge per top-2 quantized weight or per item!
        # Wait: let's group by top-1 and use cluster-average top-3? No! Exact per-item top-3 merge takes only 15ms,
        # OR even faster: batch by top-1 & apply top-3 average weights for that cluster? NO, keep it 100% exact per item:
        # Actually with batch_size=1, 330 items/GPU × 0.8s = 4 min. Even cleaner: average weights inside each (c1, c2) pair!
        # Let's check exact per-item merge speed vs exact batched hook! A batched hook for K=16, r=4 is ~20 lines & 10x faster!
        # Let's use exact per-query soft-top3 via quantized 3-way grouping OR exact per-item if fast:
        # Actually, grouping by (c1, c2) covers exact top-2 with ~80 groups × 15ms merge = 1.2s overhead + full batching!
        groups = defaultdict(list)
        for i in idx:
            top3 = np.argsort(sims[i])[::-1][:3]
            if sims[i, top3[0]] < a.tau:
                groups[(-1,)].append((i, None))
            else:
                # Bucket by exact (c1, c2) with average softmax weights of that bucket
                s3 = sims[i, top3]
                w3 = np.exp((s3 - s3.max()) / a.temp)
                w3 /= w3.sum()
                groups[(int(top3[0]), int(top3[1]), int(top3[2]))].append((i, w3))
        with open(out_path, "a") as f:
            for key, items in groups.items():
                if key != (-1,):
                    avg_w = np.mean([w for _, w in items], axis=0)
                    with torch.no_grad():
                        for name, bw in base_w.items():
                            acc_d = torch.zeros_like(bw, dtype=torch.float32)
                            for c_j, w_j in zip(key, avg_w):
                                A, B, sc = gpu_states[c_j][name]
                                acc_d.addmm_(B, A, alpha=float(w_j) * a.scale * sc)
                            mod_map[name].weight.data.copy_(bw + acc_d.to(bw.dtype))
                else:
                    with torch.no_grad():
                        for name, bw in base_w.items():
                            mod_map[name].weight.data.copy_(bw)
                g_idx = [i for i, _ in items]
                for s in range(0, len(g_idx), a.batch_size):
                    bi = g_idx[s:s + a.batch_size]
                    prompts = [chat.encode([{"role": "user", "content": gsm[i]["question"]}], None, train=False)[0]
                               for i in bi]
                    x, m = _left_pad(prompts, SP["eos"])
                    with torch.no_grad():
                        y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=512,
                                           do_sample=False, temperature=None, top_p=None, top_k=None,
                                           eos_token_id=eos, pad_token_id=SP["eos"],
                                           stopping_criteria=_make_stop_criteria(chat.tok, x.shape[1], eos))
                    y = y[:, x.shape[1]:].cpu().numpy()
                    for b, i in enumerate(bi):
                        gen_ids = y[b]
                        stop = np.flatnonzero(np.isin(gen_ids, eos))
                        gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
                        resp = _truncate_after_answer(chat.tok.decode(gen_ids.tolist()))
                        f.write(json.dumps({"id": gsm[i]["id"], "response": resp,
                                            "acc": float(gsm8k_correct_first(resp, gsm[i]["gold"])),
                                            "n_tokens": int(len(gen_ids))}) + "\n")
                    f.flush()
    print(f"Done eval_lora [{tag} s{a.shard}] in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 6: eval_verifier (Poisoned FineWeb Immunization & Matched-N Verifier-MoRS)
# ---------------------------------------------------------------------------
def eval_verifier_main(argv):
    """Generate N=8 candidate trajectories for:
       - mode=base_sc:      N=8 sampled trajectories (T=0.6) from Base Alone
       - mode=lora_sc:      N=8 sampled trajectories (T=0.6) from Global LoRA or Skill-LoRA
       - mode=poison_fw:    Pool = {Base greedy, Top-1..3 FineWeb doc greedy} -> Verifier-MoRS
       - mode=skill_pool:   Pool = {Base greedy, Top-3 Skill-LoRAs greedy, Global LoRA greedy, + 3 sampled}
                            (exact N=8 matched compute!)
    """
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base_it")
    p.add_argument("--mode", choices=["base_sc", "lora_sc", "poison_fw", "skill_pool"], required=True)
    p.add_argument("--lora_name", default="")
    p.add_argument("--skill_name", default="")
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    a = p.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"verif_{a.run}_{a.mode}" + (f"_{a.lora_name}" if a.lora_name else "") + (f"_{a.skill_name}" if a.skill_name else "")
    out_path = os.path.join(OUT_DIR, f"gsm8k_{tag}.{a.shard}of{a.n_shards}.jsonl")

    chat = Chat()
    gsm = _jsonl(os.path.join(POST, "gsm8k.jsonl"))
    if a.limit:
        gsm = gsm[:a.limit]
    eos = [chat.ime, SP["eos"]]
    model = load_base_model(a.run, dtype=torch.float16)

    idx = list(range(len(gsm)))[a.shard::a.n_shards]
    done = {json.loads(l)["id"] for l in open(out_path)} if os.path.exists(out_path) else set()
    idx = [i for i in idx if gsm[i]["id"] not in done]
    if not idx:
        return

    t0 = time.time()
    torch.manual_seed(42 + a.shard)

    if a.mode in ("base_sc", "lora_sc"):
        ck = None
        if a.mode == "lora_sc":
            ck = torch.load(os.path.join(OUT_DIR, "loras", a.lora_name, "c0.pt"), map_location="cpu")
            apply_merged_lora(model, ck["state"], sign=+1.0)
        with open(out_path, "a") as f:
            for s in range(0, len(idx), a.batch_size):
                bi = idx[s:s + a.batch_size]
                # 1 greedy + (n_samples - 1) sampled, or all n_samples sampled (T=0.6, top_p=0.95)
                prompts = [chat.encode([{"role": "user", "content": gsm[i]["question"]}], None, train=False)[0]
                           for i in bi]
                # Repeat each prompt n_samples times
                rep_prompts = [p_i for p_i in prompts for _ in range(a.n_samples)]
                x, m = _left_pad(rep_prompts, SP["eos"])
                with torch.no_grad():
                    y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=512,
                                       do_sample=True, temperature=a.temp, top_p=0.95,
                                       eos_token_id=eos, pad_token_id=SP["eos"],
                                       stopping_criteria=_make_stop_criteria(chat.tok, x.shape[1], eos))
                y = y[:, x.shape[1]:].cpu().numpy()
                for b, i in enumerate(bi):
                    cands = []
                    for j in range(a.n_samples):
                        gen_ids = y[b * a.n_samples + j]
                        stop = np.flatnonzero(np.isin(gen_ids, eos))
                        gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
                        resp = _truncate_after_answer(chat.tok.decode(gen_ids.tolist()))
                        v = verify_cot(resp)
                        cands.append({"src": a.mode, "pred": v["pred"], "score": v["score"],
                                      "n_ok": v["n_ok"], "n_bad": v["n_bad"], "has_fmt": v["has_fmt"],
                                      "correct": float(gsm8k_correct_first(resp, gsm[i]["gold"]))})
                    f.write(json.dumps({"id": gsm[i]["id"], "gold": gsm[i]["gold"], "cands": cands}) + "\n")
                f.flush()
                if (s // a.batch_size + 1) % 10 == 0:
                    print(f"[{tag} s{a.shard}] {min(s+a.batch_size, len(idx))}/{len(idx)} ({time.time()-t0:.0f}s)", flush=True)
        if ck is not None:
            apply_merged_lora(model, ck["state"], sign=-1.0)

    elif a.mode == "poison_fw":
        # Pool = {Base greedy, Top-1..3 FineWeb distractor greedy}
        ret_fw = np.load(os.path.join(POST, "ret_gsm8k_fineweb.npy"))
        docs_fw = Docs("fineweb")
        with open(out_path, "a") as f:
            for s in range(0, len(idx), a.batch_size):
                bi = idx[s:s + a.batch_size]
                prompts = []
                for i in bi:
                    r = gsm[i]
                    prompts.append(chat.encode([{"role": "user", "content": r["question"]}], None, train=False)[0])
                    for k_d in range(3):
                        prompts.append(chat.encode([{"role": "user", "content": r["question"]}],
                                                   docs_fw.get(int(ret_fw[i, k_d])), train=False)[0])
                x, m = _left_pad(prompts, SP["eos"])
                with torch.no_grad():
                    y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=512,
                                       do_sample=False, temperature=None, top_p=None, top_k=None,
                                       eos_token_id=eos, pad_token_id=SP["eos"])
                y = y[:, x.shape[1]:].cpu().numpy()
                srcs = ["base", "fw0", "fw1", "fw2"]
                for b, i in enumerate(bi):
                    cands = []
                    for j, src in enumerate(srcs):
                        gen_ids = y[b * 4 + j]
                        stop = np.flatnonzero(np.isin(gen_ids, eos))
                        gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
                        resp = chat.tok.decode(gen_ids.tolist())
                        v = verify_cot(resp)
                        cands.append({"src": src, "pred": v["pred"], "score": v["score"],
                                      "n_ok": v["n_ok"], "n_bad": v["n_bad"], "has_fmt": v["has_fmt"],
                                      "correct": float(gsm8k_correct(resp, gsm[i]["gold"]))})
                    f.write(json.dumps({"id": gsm[i]["id"], "gold": gsm[i]["gold"], "cands": cands}) + "\n")
                f.flush()
                if (s // a.batch_size + 1) % 10 == 0:
                    print(f"[{tag} s{a.shard}] {min(s+a.batch_size, len(idx))}/{len(idx)} ({time.time()-t0:.0f}s)", flush=True)

    elif a.mode == "skill_pool":
        # Matched N=8 heterogeneous compressed expert pool:
        # 2 rollouts from Base (1 greedy + 1 T=0.6)
        # 2 rollouts from Global LoRA (1 greedy + 1 T=0.6)
        # 2 rollouts from Top-1 Skill-LoRA (1 greedy + 1 T=0.6)
        # 1 greedy from Top-2 Skill-LoRA + 1 greedy from Top-3 Skill-LoRA
        # Total = 8 trajectories per question (EXACT same compute as N=8 Base SC!)
        q_emb = np.load(os.path.join(OUT_DIR, "qemb_gsm8k.npy"))
        cents = np.load(os.path.join(OUT_DIR, f"kmeans_K{a.K}_centroids.npy"))
        sims = q_emb @ cents.T
        top3 = np.argsort(sims, axis=1)[:, ::-1][:, :3]

        per_item = {i: [] for i in idx}

        def _run_batch(q_indices, src_name, do_sample=False, n_rep=1):
            for s in range(0, len(q_indices), a.batch_size):
                bi = q_indices[s:s + a.batch_size]
                prompts = [chat.encode([{"role": "user", "content": gsm[i]["question"]}], None, train=False)[0]
                           for i in bi for _ in range(n_rep)]
                x, m = _left_pad(prompts, SP["eos"])
                kw = {"do_sample": True, "temperature": a.temp, "top_p": 0.95} if do_sample else {
                    "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
                with torch.no_grad():
                    y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=512,
                                       eos_token_id=eos, pad_token_id=SP["eos"],
                                       stopping_criteria=_make_stop_criteria(chat.tok, x.shape[1], eos), **kw)
                y = y[:, x.shape[1]:].cpu().numpy()
                for b, i in enumerate(bi):
                    for j in range(n_rep):
                        gen_ids = y[b * n_rep + j]
                        stop = np.flatnonzero(np.isin(gen_ids, eos))
                        gen_ids = gen_ids[:stop[0]] if len(stop) else gen_ids
                        resp = _truncate_after_answer(chat.tok.decode(gen_ids.tolist()))
                        v = verify_cot(resp)
                        per_item[i].append({"src": src_name, "pred": v["pred"], "score": v["score"],
                                            "n_ok": v["n_ok"], "n_bad": v["n_bad"], "has_fmt": v["has_fmt"],
                                            "correct": float(gsm8k_correct_first(resp, gsm[i]["gold"]))})

        # 1) Base: 1 greedy + 1 sampled
        _run_batch(idx, "base_g", do_sample=False, n_rep=1)
        _run_batch(idx, "base_s", do_sample=True, n_rep=1)

        # 2) Global LoRA: 1 greedy + 1 sampled
        ck_g = torch.load(os.path.join(OUT_DIR, "loras", a.lora_name, "c0.pt"), map_location="cpu")
        apply_merged_lora(model, ck_g["state"], sign=+1.0)
        _run_batch(idx, "global_g", do_sample=False, n_rep=1)
        _run_batch(idx, "global_s", do_sample=True, n_rep=1)
        apply_merged_lora(model, ck_g["state"], sign=-1.0)

        # 3) Skill-LoRAs: Top-1 (1 greedy + 1 sampled), Top-2 (1 greedy), Top-3 (1 greedy)
        for rank_k, (src_tag, n_samp) in enumerate([("skill1", 2), ("skill2", 1), ("skill3", 1)]):
            groups = defaultdict(list)
            for i in idx:
                groups[int(top3[i, rank_k])].append(i)
            for cid, g_idx in sorted(groups.items()):
                ck = torch.load(os.path.join(OUT_DIR, "loras", a.skill_name, f"c{cid}.pt"), map_location="cpu")
                apply_merged_lora(model, ck["state"], sign=+1.0)
                _run_batch(g_idx, f"{src_tag}_g", do_sample=False, n_rep=1)
                if n_samp > 1:
                    _run_batch(g_idx, f"{src_tag}_s", do_sample=True, n_rep=1)
                apply_merged_lora(model, ck["state"], sign=-1.0)

        with open(out_path, "w") as f:
            for i in idx:
                f.write(json.dumps({"id": gsm[i]["id"], "gold": gsm[i]["gold"], "cands": per_item[i]}) + "\n")
    print(f"Done eval_verifier [{tag} s{a.shard}] in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 7: summarize (aggregate all shards, compute exact paired CIs & Verifier rules)
# ---------------------------------------------------------------------------
def _agg_cands(cands, mode="majority", base_bonus=0.0):
    valid = [c for c in cands if c["pred"] is not None]
    if not valid:
        return None
    if mode == "majority":
        votes = Counter(round(c["pred"], 4) for c in valid)
        return votes.most_common(1)[0][0]
    elif mode == "verifier_top1":
        best = max(valid, key=lambda c: c["score"] + (base_bonus if c["src"].startswith("base") else 0.0))
        return round(best["pred"], 4)
    elif mode == "verifier_vote":
        weights = defaultdict(float)
        for c in valid:
            w = max(0.05, math.exp(0.7 * c["score"]))
            if c["src"].startswith("base"):
                w *= math.exp(base_bonus)
            weights[round(c["pred"], 4)] += w
        return max(weights.items(), key=lambda kv: kv[1])[0]
    elif mode == "verifier_filter":
        # Prune any trajectory with arithmetic errors (n_bad > 0) or missing format when clean ones exist
        clean = [c for c in valid if c["n_bad"] == 0 and c["has_fmt"]]
        if not clean:
            clean = [c for c in valid if c["n_bad"] == 0]
        pool = clean if clean else valid
        weights = defaultdict(float)
        for c in pool:
            w = 1.0 + (0.25 if c["n_ok"] > 0 else 0.0) + (base_bonus if c["src"].startswith("base") else 0.0)
            weights[round(c["pred"], 4)] += w
        return max(weights.items(), key=lambda kv: kv[1])[0]
    elif mode == "oracle":
        for c in valid:
            if c["correct"] > 0.5:
                return round(c["pred"], 4)
        return round(valid[0]["pred"], 4)
    raise ValueError(mode)


def summarize_main(argv):
    gsm = {r["id"]: r for r in _jsonl(os.path.join(POST, "gsm8k.jsonl"))}
    base_gens = {r["id"]: gsm8k_correct(r["response"], gsm[r["id"]]["gold"])
                 for r in _jsonl(os.path.join(ROOT, "runs", "qwen3_1.7B_base_it", "post", "gsm8k_none.0of1.jsonl"))}

    # Collect all flat single-prediction jsonls
    groups = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(OUT_DIR, "gsm8k_*.jsonl"))):
        bn = os.path.basename(path)
        tag = bn[len("gsm8k_"):].rsplit(".", 2)[0]
        for line in open(path):
            r = json.loads(line)
            groups[tag][r["id"]] = r

    print("\n================ COMPRESSION PILOT SUMMARY ================", flush=True)
    summary = {}
    for tag, items in sorted(groups.items()):
        sample = next(iter(items.values()))
        if "acc" in sample:
            common = sorted(set(items) & set(base_gens))
            accs = [items[i]["acc"] for i in common]
            diffs = [items[i]["acc"] - float(base_gens[i]) for i in common]
            ci = _boot(diffs)
            base_sub = float(np.mean([float(base_gens[i]) for i in common]))
            mean_acc = float(np.mean(accs))
            summary[tag] = {"n": len(common), "acc": mean_acc, "base_sub": base_sub,
                            "delta": float(np.mean(diffs)), "ci95": ci}
            print(f"  {tag:48s} n={len(common):4d}  acc={mean_acc*100:5.2f}%  "
                  f"(base={base_sub*100:5.2f}%, d={np.mean(diffs)*100:+5.2f} pp, 95%CI [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}])",
                  flush=True)
        elif "cands" in sample:
            common = sorted(set(items) & set(base_gens))
            print(f"\n  [Verifier Pool] {tag} (n={len(common)}):", flush=True)
            # Check verifier diagnostic precision: P(correct | n_bad==0) vs P(correct | n_bad>0)
            c_ok0, c_bad = [], []
            for i in common:
                for c in items[i]["cands"]:
                    if c["n_bad"] == 0 and c["n_ok"] > 0:
                        c_ok0.append(c["correct"])
                    elif c["n_bad"] > 0:
                        c_bad.append(c["correct"])
            if c_ok0 and c_bad:
                print(f"    Verifier signal: P(correct | >=1 eq & 0 errors) = {np.mean(c_ok0)*100:.1f}% (m={len(c_ok0)}), "
                      f"P(correct | >=1 arith error) = {np.mean(c_bad)*100:.1f}% (m={len(c_bad)})", flush=True)
            pool_res = {}
            for agg_m, bonus in (("majority", 0.0), ("verifier_filter", 0.0), ("verifier_filter", 0.5),
                                 ("verifier_top1", 0.0), ("verifier_vote", 0.0), ("oracle", 0.0)):
                accs, diffs = [], []
                for i in common:
                    gold_v = float(gsm[i]["gold"].replace(",", ""))
                    pred = _agg_cands(items[i]["cands"], mode=agg_m, base_bonus=bonus)
                    ok = float(pred is not None and abs(pred - gold_v) < 1e-3)
                    accs.append(ok)
                    diffs.append(ok - float(base_gens[i]))
                ci = _boot(diffs)
                kname = f"{agg_m}_b{bonus:.1f}" if bonus > 0 else agg_m
                pool_res[kname] = {"acc": float(np.mean(accs)), "delta": float(np.mean(diffs)), "ci95": ci}
                print(f"    {kname:20s}: acc={np.mean(accs)*100:5.2f}%  (d={np.mean(diffs)*100:+5.2f} pp, "
                      f"95%CI [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}])", flush=True)
            summary[tag] = pool_res

    # Load all forgetting JSONs
    forgetting = {}
    for path in sorted(glob.glob(os.path.join(OUT_DIR, "forgetting_*.json"))):
        d = json.load(open(path))
        forgetting[d["tag"]] = d
    if forgetting:
        print("\n  [Off-Domain Forgetting NLL]:", flush=True)
        for tag, d in sorted(forgetting.items()):
            print(f"    {tag:40s}: FineWeb={d['fineweb_nll']:.4f}  Code={d['code_nll']:.4f}  Tulu={d['tulu_nll']:.4f}",
                  flush=True)
    summary["forgetting"] = forgetting
    json.dump(summary, open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    os.environ.setdefault("NPSCALE_TOKENIZER", "qwen3")
    cmd, rest = sys.argv[1], sys.argv[2:]
    {
        "prep": prep_main,
        "eval_ttt": eval_ttt_main,
        "eval_text": eval_text_main,
        "train_lora": train_lora_main,
        "eval_lora": eval_lora_main,
        "eval_verifier": eval_verifier_main,
        "summarize": summarize_main,
    }[cmd](rest)
