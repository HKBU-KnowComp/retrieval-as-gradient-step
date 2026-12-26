"""Where gradient memory adds to passage retrieval: News-2026 Event QA on Qwen3-1.7B-Base.

Same 1000 questions, candidates and 3-shot prompt as news_qa. Passage sources:
  minilm  the MiniLM question top-16 used throughout news_qa
  bm25    BM25 over the same 256-token windows
  miss    MiniLM top-64 with every passage containing the gold answer removed, first 16 kept
  rand    16 random windows
  budget  the MiniLM top-1 passage cut to its first 32 or 64 tokens
GM5 is the shared-L9 five-layer 1-bit memory of news_qa gm (same store, calibration and c), applied to
the question and answer tokens only. Forced choice combines sources with MoRS; generation runs each
context in the prompt with GM5 live on the question and the generated tokens.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.news_qa_b4 run
    NPSCALE_TOKENIZER=qwen3 python -m npscale.news_qa_b4 report
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .clusterbma import fixed_share_logprobs
from .mixvariants import group_prior
from .news_qa import BASE_DIR, C_WAY, DOC_LEN, K_DOCS, _concat_docs, eval_gen, normalize_answer, source_in_store
from .realtext import RT, SP, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows
from .rt_facts import answer_scores, sequences, shared_prefix_lp
from .rt_retrieval import DenseEncoder, DocRetriever, decode
from .tok import BACKEND, encode as enc

OUT = os.path.join(BASE_DIR, "b4")
NAMES = ["2o", "9o", "16o", "23o", "27o"]
C_5L, TAU, K = 0.05, 0.7, 64
BUDGETS = (32, 64)


def save(name, fc=None, em=None, f1=None, preds=None, **extra):
    os.makedirs(OUT, exist_ok=True)
    d = {k: v for k, v in (("fc_sum", fc), ("em", em), ("f1", f1)) if v is not None}
    d.update(extra)
    np.savez(os.path.join(OUT, f"{name}.npz"), **{k: np.asarray(v, np.float32) for k, v in d.items()})
    if preds is not None:
        json.dump(preds[:50], open(os.path.join(OUT, f"sample_{name}.json"), "w"), indent=1)
    msg = f"acc={(fc.argmax(1) == 0).mean():.4f}" if fc is not None else ""
    msg += f" EM={em.mean():.4f} F1={f1.mean():.4f}" if em is not None else ""
    print(f"B4 {name:24s} {msg}", flush=True)


def bm25_topk(texts, queries, k, k1=1.2, b=0.75):
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    X = cv.fit_transform(texts).tocsr()
    dl = np.asarray(X.sum(1)).ravel()
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5)).astype(np.float32)
    norm = k1 * (1 - b + b * dl / dl.mean())
    X.data = X.data * (k1 + 1) / (X.data + np.repeat(norm, np.diff(X.indptr)))
    X = X.multiply(idf[None]).tocsc()
    Qm = cv.transform(queries)
    Qm.data[:] = 1
    out = np.empty((len(queries), k), np.int64)
    for s in range(0, len(queries), 100):
        sc = (X @ Qm[s:s + 100].T).toarray().T
        part = np.argpartition(-sc, k, 1)[:, :k]
        out[s:s + 100] = np.take_along_axis(part, np.argsort(-np.take_along_axis(sc, part, 1), 1), 1)
    return out


def retrieve(items, dev):
    path = os.path.join(OUT, "retrieval.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {r: z[r] for r in z.files}
    os.makedirs(OUT, exist_ok=True)
    encoder = DenseEncoder(dev)
    index = DocRetriever(STORE_PATHS["news2026_20M"], encoder, DOC_LEN, 0, dev)
    n = index.n_windows
    qv = encoder([it["question"] for it in items], keep_end=True).to(index.keys.dtype)
    ids64 = index.search(qv, 64)
    t0 = time.time()
    texts = []
    for s in range(0, n, 4096):
        texts += decode(index.windows(np.arange(s, min(n, s + 4096)), DOC_LEN))
    print(f"decoded {n:,} windows ({time.time() - t0:.0f}s)", flush=True)
    ids = {"bm25": bm25_topk(texts, [it["question"] for it in items], K_DOCS)}
    rng = np.random.default_rng(0)
    miss = np.empty((len(items), K_DOCS), np.int64)
    for i, it in enumerate(items):
        g = normalize_answer(it["answer"])
        keep = [j for j in ids64[i] if g not in normalize_answer(texts[j])]
        while len(keep) < K_DOCS:
            j = int(rng.integers(n))
            if j not in keep and g not in normalize_answer(texts[j]):
                keep.append(j)
        miss[i] = keep[:K_DOCS]
    ids["miss"] = miss
    ids["rand"] = rng.integers(0, n, (len(items), K_DOCS))
    out = {}
    for r, v in ids.items():
        out[r] = index.windows(v.reshape(-1), DOC_LEN).reshape(len(items), K_DOCS, DOC_LEN).astype(np.int32)
        hit = [any(normalize_answer(it["answer"]) in normalize_answer(texts[j]) for j in v[i, :4])
               for i, it in enumerate(items)]
        out[f"{r}_hit4"] = np.asarray(hit, np.float32)
    hit = [any(normalize_answer(it["answer"]) in normalize_answer(texts[j]) for j in ids64[i, :4])
           for i, it in enumerate(items)]
    out["minilm_hit4"] = np.asarray(hit, np.float32)
    del texts, qv
    index.release()
    del encoder
    torch.cuda.empty_cache()
    np.savez(path, **out)
    print("retrieval hit@4:", {r: float(out[f"{r}_hit4"].mean()) for r in ("minilm", "bm25", "miss", "rand")},
          flush=True)
    return out


class GM5:
    """news_qa's shared-L9 five-layer 1-bit store with its News-2026 LM-tune calibration."""

    def __init__(self, model, dev, store_tokens=20_000_000):
        from . import grad_memory_multi as gmm
        from .cheap_pilot import get_splits
        self.dev = dev
        targets = [gmm.StreamTarget(model, nm, 256, "cos", "int8", dev) for nm in NAMES]
        self.t = {t.name: t for t in targets}
        t0 = time.time()
        sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"])), store_tokens)
        self.n = n = len(sw) * (sw.shape[1] - 1)
        keys = torch.empty(n, 256, dtype=torch.float16)
        self.bits = {nm: torch.empty(n, 256, dtype=torch.uint8) for nm in NAMES}
        self.vscale = {nm: torch.empty(n, dtype=torch.float16) for nm in NAMES}
        self.shifts = torch.arange(8, device=dev, dtype=torch.uint8)
        for lo, ins, grads in gmm._store_inputs(model, sw, targets, 4, dev, backward=True):
            if self.t["9o"].abar is None:
                self.t["9o"].abar = ins["9o"].mean(0)
            hi = lo + len(ins["9o"])
            keys[lo:hi] = F.normalize(self.t["9o"].key(ins["9o"]).float(), dim=-1).half().cpu()
            for nm in NAMES:
                g = grads[nm].float()
                self.vscale[nm][lo:hi] = g.abs().mean(dim=-1).clamp(min=1e-30).half().cpu()
                bt = (g >= 0).view(-1, 256, 8).to(torch.uint8)
                self.bits[nm][lo:hi] = (bt << self.shifts).sum(dim=-1, dtype=torch.uint8).cpu()
            if lo % (1 << 22) < 4 * (sw.shape[1] - 1):
                print(f"gm build {lo:,}/{n:,} ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
        self.keys = keys.to(dev)
        print(f"built 20M 5L 1-bit GM in {time.time() - t0:.0f}s", flush=True)
        tune, _, _ = get_splits()
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES["news2026_val"])), 512, 257)[0][tune]
        ios = gmm.plain_io(model, targets, x, bs=8, dev=dev)
        self.rms_out = {nm: float(ios[1][nm].median().sqrt()) for nm in NAMES}
        self.t_scale = None
        d, _ = self.lookup(ios[0]["9o"][:64].reshape(-1, 2048), tau=0.0, raw=True)
        self.rms_d = {nm: float(d[nm].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)) for nm in NAMES}
        print(f"calibrated t_scale={self.t_scale:.4f} rms_d9={self.rms_d['9o']:.5f}", flush=True)

    @torch.no_grad()
    def lookup(self, a9, tau=TAU, raw=False):
        """Per layer, the scaled delta -c * rms_out / rms_d * sum_k w_k v_k (raw: unscaled, CPU) for L9 inputs a9."""
        dev, M = self.dev, len(a9)
        out = {nm: torch.zeros(M, 2048, dtype=torch.float16 if raw else torch.float32,
                               device="cpu" if raw else dev) for nm in NAMES}
        top1 = torch.empty(M)
        for s in range(0, M, 512):
            e = min(M, s + 512)
            q = F.normalize(self.t["9o"].key(a9[s:e].to(dev)).float(), dim=-1).half()
            bv = torch.full((e - s, K), -1e9, device=dev)
            bi = torch.zeros((e - s, K), device=dev, dtype=torch.long)
            for b0 in range(0, self.n, 500_000):
                sim = (q @ self.keys[b0:b0 + 500_000].T).float()
                tv, ti = torch.topk(sim, K, dim=-1)
                bv, sel = torch.topk(torch.cat([bv, tv], -1), K, dim=-1)
                bi = torch.cat([bi, ti + b0], -1).gather(1, sel)
            top1[s:e] = bv[:, 0].cpu()
            if self.t_scale is None:
                self.t_scale = float(bv[:, 0].median().clamp(min=1e-3))
            act = bv[:, 0] >= tau
            if not act.any():
                continue
            w = F.softmax(bv[act] / (0.3 * self.t_scale), dim=-1)
            ia = bi[act].cpu().reshape(-1)
            for nm in NAMES:
                pk = self.bits[nm][ia].to(dev)
                sc = self.vscale[nm][ia].to(dev).float()
                v = ((pk.unsqueeze(-1) >> self.shifts) & 1).view(-1, 2048).float().mul_(2).sub_(1).mul_(sc[:, None])
                agg = torch.einsum("nk,nkd->nd", w, v.view(-1, K, 2048))
                if raw:
                    out[nm][s:e][act.cpu()] = agg.half().cpu()
                else:
                    out[nm][s:e][act] = -C_5L * self.rms_out[nm] / self.rms_d[nm] * agg
        return out, top1


def gm5_fc(model, gm, items, dev):
    """Forced-choice log-probs with GM5 on prompt and candidate tokens, as news_qa gm_main."""
    x, ev, ans = sequences(items)
    valid = ev | ans
    N, W1 = x.shape[0], x.shape[1] - 1
    cap, lp = {}, np.full((N, W1), np.nan, np.float32)
    mods = {nm: gm.t[nm].mod for nm in NAMES}
    for s in range(0, N, 32):
        xb = torch.as_tensor(x[s:s + 32], device=dev)
        vm = torch.as_tensor(valid[s:s + 32], device=dev)
        h = mods["9o"].register_forward_hook(lambda m, i, o: cap.update(a=i[0].detach()))
        with torch.no_grad(), _autocast(dev):
            model(xb[:, :-1])
        h.remove()
        d, _ = gm.lookup(cap["a"][vm])
        hs = []
        for nm in NAMES:
            def fn(m, i, o, nm=nm):
                add = torch.zeros_like(o, dtype=torch.float32)
                add[vm] = d[nm]
                return (o.float() + add).to(o.dtype)
            hs.append(mods[nm].register_forward_hook(fn))
        try:
            with torch.no_grad(), _autocast(dev):
                lg = model(xb[:, :-1])
        finally:
            for hh in hs:
                hh.remove()
        ls = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
        lp[s:s + 32] = np.where(valid[s:s + 32], ls, np.nan)
    return lp


@torch.no_grad()
def gm5_generate(hf, gm, prompts, q_lens, max_new=16, dev="cuda", use_gm=True):
    """Greedy decoding with GM5 live on each prompt's last q_lens tokens and on every generated token.
    The L9 keys come from the unedited model, so a plain cache and an edited cache advance together.
    use_gm=False decodes the unedited model through the same path."""
    B = len(prompts)
    L = max(map(len, prompts))
    ids = torch.full((B, L), SP["pad"], dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    edit = torch.zeros((B, L), dtype=torch.bool)
    for b, p_ in enumerate(prompts):
        ids[b, L - len(p_):] = torch.as_tensor(p_)
        mask[b, L - len(p_):] = 1
        edit[b, L - q_lens[b]:] = True
    ids, mask, edit = ids.to(dev), mask.to(dev), edit.to(dev)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    st = {"mode": "plain"}
    mods = {nm: gm.t[nm].mod for nm in NAMES}

    def mk(nm):
        def fn(m, i, o):
            if st["mode"] == "plain":
                if nm == "9o":
                    st["a"] = i[0].detach()
                return o
            add = torch.zeros_like(o, dtype=torch.float32)
            add[st["edit"]] = st["d"][nm]
            return (o.float() + add).to(o.dtype)
        return fn

    hs = [mods[nm].register_forward_hook(mk(nm)) for nm in NAMES]

    def step(inp, msk, ps, ed, past_p, past_d):
        st["mode"] = "plain"
        with torch.autocast("cuda", dtype=torch.float16):
            o = hf.model(input_ids=inp, attention_mask=msk, position_ids=ps, past_key_values=past_p, use_cache=True)
        past_p = o.past_key_values
        if not use_gm:
            return o.last_hidden_state[:, -1], past_p, None
        st["d"], _ = gm.lookup(st["a"][ed])
        st["edit"], st["mode"] = ed, "delta"
        with torch.autocast("cuda", dtype=torch.float16):
            o = hf.model(input_ids=inp, attention_mask=msk, position_ids=ps, past_key_values=past_d, use_cache=True)
        return o.last_hidden_state[:, -1], past_p, o.past_key_values

    try:
        last, past_p, past_d = step(ids, mask, pos, edit, None, None)
        gen = torch.empty((B, max_new), dtype=torch.long, device=dev)
        cur = pos[:, -1]
        ones = torch.ones((B, 1), dtype=torch.bool, device=dev)
        for t in range(max_new):
            tok = hf.lm_head(last).float().argmax(-1)
            gen[:, t] = tok
            mask = torch.cat([mask, torch.ones_like(tok[:, None])], 1)
            cur = cur + 1
            last, past_p, past_d = step(tok[:, None], mask, cur[:, None], ones, past_p, past_d)
    finally:
        for h in hs:
            h.remove()
    return gen.cpu().numpy()


def decode_preds(g):
    from .tok import _tokenizer
    return [r.split("\n")[0].strip() for r in _tokenizer().batch_decode(g, skip_special_tokens=True)]


def run_main(a):
    dev = "cuda"
    data = json.load(open(os.path.join(BASE_DIR, "items.json")))
    items, fewshot = data["items"][:a.n_items], data["fewshot"]
    z = np.load(os.path.join(BASE_DIR, "retrieved_docs.npz"))
    docs = {"minilm": z["docs"][:a.n_items]}
    docs.update({r: v for r, v in retrieve(items, dev).items() if not r.endswith("_hit4")})
    model = load_rt_model("qwen3_1.7B_base", dev).eval()
    x, ev, ans = sequences(items)
    width = x.shape[1] - 1
    dz = np.load(os.path.join(BASE_DIR, "lps_docs.npz"))
    nr = len(items) * C_WAY
    crop = lambda v: v[..., :width].astype(np.float32)
    lp_base = crop(dz["base"][:nr])
    lps = {"minilm": {"docs16": crop(dz["docs16"][:, :nr]), "concat4": crop(dz["concat4"][:nr])}}
    t0 = time.time()

    lp_path = os.path.join(OUT, "lps.npz")
    cache = dict(np.load(lp_path)) if os.path.exists(lp_path) else {}
    for r in ("bm25", "miss", "rand"):
        if f"{r}_concat4" not in cache:
            cache[f"{r}_docs16"] = np.stack([shared_prefix_lp(model, items, docs[r][:, k], width, bs=8, device=dev)
                                            for k in range(K_DOCS)]).astype(np.float16)
            cache[f"{r}_concat4"] = shared_prefix_lp(model, items, _concat_docs(docs[r], 4), width, bs=4,
                                                     device=dev).astype(np.float16)
            np.savez(lp_path, **cache)
            print(f"scored {r} passages ({time.time() - t0:.0f}s)", flush=True)
        lps[r] = {k: cache[f"{r}_{k}"].astype(np.float32) for k in ("docs16", "concat4")}
    for n in BUDGETS:
        if f"budget{n}" not in cache:
            cut = docs["minilm"][:, 0, :n]
            cache[f"budget{n}"] = shared_prefix_lp(model, items, cut, width, bs=16, device=dev).astype(np.float16)
            np.savez(lp_path, **cache)
        save(f"budget{n}", answer_scores(cache[f"budget{n}"].astype(np.float32), ans, C_WAY)[0])

    gm = GM5(model, dev, a.store_tokens)
    if "gm5" not in cache:
        cache["gm5"] = gm5_fc(model, gm, items, dev).astype(np.float16)
        np.savez(lp_path, **cache)
    lp_gm5 = cache["gm5"].astype(np.float32)
    save("base", answer_scores(lp_base, ans, C_WAY)[0])
    save("gm5", answer_scores(lp_gm5, ans, C_WAY)[0])
    for r, d in lps.items():
        c4, d16 = d["concat4"], [d["docs16"][k] for k in range(K_DOCS)]
        mix = lambda arrs, pr: answer_scores(fixed_share_logprobs(np.stack(arrs), 0.01, pr), ans, C_WAY)[0]
        save(f"concat4_{r}", answer_scores(c4, ans, C_WAY)[0])
        save(f"mors_docs16_{r}", mix([lp_base] + d16, group_prior(K_DOCS, 0, 0.5, 0.5, 0.0)))
        save(f"mors_docs16_{r}_gm5", mix([lp_base] + d16 + [lp_gm5], group_prior(K_DOCS, 1, 1 / 3, 1 / 3, 1 / 3)))
        save(f"mors_concat4_{r}_gm5", mix([lp_base, c4, lp_gm5], np.log([0.5, 0.25, 0.25])))
    for n in BUDGETS:
        b = cache[f"budget{n}"].astype(np.float32)
        save(f"mors_budget{n}_gm5", answer_scores(fixed_share_logprobs(np.stack([lp_base, b, lp_gm5]), 0.01,
                                                                       np.log([0.5, 0.25, 0.25])), ans, C_WAY)[0])
    print(f"forced choice done ({time.time() - t0:.0f}s)", flush=True)

    fs = enc(fewshot)
    q_ids = [enc(it["prompt"]) for it in items]
    ctx = {"none": [[] for _ in items]}
    for r, dd in docs.items():
        ctx[r] = [enc(f"Context:\n{decode(_concat_docs(dd[i:i + 1], 4))[0]}\n\n") for i in range(len(items))]
    for n in BUDGETS:
        ctx[f"budget{n}"] = [enc(f"Context:\n{decode(docs['minilm'][i:i + 1, 0, :n])[0]}\n\n")
                             for i in range(len(items))]
    for name, cx in ctx.items():
        bs = 16 if name == "none" or name.startswith("budget") else 8
        for use_gm in (False, True):
            tag = f"gen_{name}" + ("_gm5" if use_gm else "")
            if os.path.exists(os.path.join(OUT, f"{tag}.npz")):
                continue
            preds = []
            for s in range(0, len(items), bs):
                idx = range(s, min(len(items), s + bs))
                g = gm5_generate(model.hf, gm, [[SP["bos"]] + cx[i] + fs + q_ids[i] for i in idx],
                                 [len(q_ids[i]) for i in idx], dev=dev, use_gm=use_gm)
                preds += decode_preds(g)
            em, f1 = eval_gen(preds, items)
            save(tag, em=em, f1=f1, preds=preds)
        print(f"gen {name} done ({time.time() - t0:.0f}s)", flush=True)


def report_main(a):
    data = json.load(open(os.path.join(BASE_DIR, "items.json")))
    items = data["items"]
    src = source_in_store(items)
    hits = np.load(os.path.join(OUT, "retrieval.npz"))
    res = {"n_in_store": int(src.sum()),
           "hit4": {r: float(hits[f"{r}_hit4"].mean()) for r in ("minilm", "bm25", "miss", "rand")}}
    b_acc = (np.load(os.path.join(OUT, "base.npz"))["fc_sum"].argmax(1) == 0).astype(float)
    b_em = np.load(os.path.join(OUT, "gen_none.npz"))["em"].astype(float)
    gens = {}
    for fn in sorted(os.listdir(OUT)):
        if fn.endswith(".npz") and fn not in ("retrieval.npz", "lps.npz"):
            gens.setdefault(fn[:-4], np.load(os.path.join(OUT, fn)))
    for name, z in sorted(gens.items()):
        row = {}
        if "fc_sum" in z.files and not name.startswith("gen_"):
            acc = (z["fc_sum"].argmax(1) == 0).astype(float)
            row.update(acc_all=float(acc.mean()), acc_in=float(acc[src].mean()),
                       acc_in_diff=paired_ci(acc[src], b_acc[src]))
        if "em" in z.files:
            em, f1 = z["em"].astype(float), z["f1"].astype(float)
            row.update(em_all=float(em.mean()), em_in=float(em[src].mean()), f1_all=float(f1.mean()),
                       f1_in=float(f1[src].mean()), em_in_diff=paired_ci(em[src], b_em[src]))
        res[name] = row
        s = " ".join(f"{k}={v * 100:5.1f}" for k, v in row.items() if isinstance(v, float))
        print(f"{name:26s} {s}")
    json.dump(res, open(os.path.join(OUT, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    if BACKEND != "qwen3":
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "report"])
    p.add_argument("--n_items", type=int, default=1000)
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    OUT = a.out
    {"run": run_main, "report": report_main}[a.cmd](a)
