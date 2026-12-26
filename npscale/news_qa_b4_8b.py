"""Where gradient memory adds to passage retrieval at 8B: News-2026 Event QA on Qwen3-8B-Base.

Same 1000 questions, candidates, 3-shot prompt and passage sets as news_qa_b4 (MiniLM top-16, gold-free
MiniLM, random, MiniLM top-1 cut to 32 tokens), scored by fp16 Qwen3-8B-Base. GM 5L is the 8B memory of
the paper: one shared cosine search at layer 12, 1-bit values at layers 3, 12, 21, 30 and 35, c=0.05,
tau=0.7, over the same 20M News-2026 tokens. No scored sequence starts with <|endoftext|> (151643): on
Qwen3-8B-Base a leading 151643 is an attention-sink artifact (see qwen8b_anchor), so it is dropped from
passages, prompts and calibration windows, and the first prompt target is left out of every arm. Two jobs write disjoint files under one directory:

    score  passages and plain generation (1 GPU)
    gm     memory build, forced choice and generation with GM (2 GPUs: model, keys)
    report merge both into report.json (CPU)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .clusterbma import fixed_share_logprobs
from .grad_memory import io_dims
from .mixvariants import group_prior
from .news_qa import BASE_DIR, C_WAY, K_DOCS, _concat_docs, eval_gen, source_in_store
from .realtext import RT, SP, _autocast, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, store_windows
from .rt_facts import answer_scores, sequences, shared_prefix_lp
from .rt_retrieval import decode
from .tok import BACKEND, encode as enc

OUT = os.path.join(BASE_DIR, "b4_8b")
NAMES = ["3o", "12o", "21o", "30o", "35o"]
SEARCH = "12o"
C_5L, TAU, K = 0.05, 0.7, 64
BUDGET = 32
RETR = ("minilm", "miss", "rand")
CTXS = ("none",) + RETR + (f"budget{BUDGET}",)


def save(name, fc=None, em=None, f1=None, preds=None):
    os.makedirs(OUT, exist_ok=True)
    d = {k: v for k, v in (("fc_sum", fc), ("em", em), ("f1", f1)) if v is not None}
    np.savez(os.path.join(OUT, f"{name}.npz"), **{k: np.asarray(v, np.float32) for k, v in d.items()})
    if preds is not None:
        json.dump(preds[:50], open(os.path.join(OUT, f"sample_{name}.json"), "w"), indent=1)
    msg = f"acc={(fc.argmax(1) == 0).mean():.4f}" if fc is not None else ""
    msg += f" EM={em.mean():.4f} F1={f1.mean():.4f}" if em is not None else ""
    print(f"B4-8B {name:24s} {msg}", flush=True)


def strip_leading(d):
    """Shift every passage row that starts with 151643 left by one token."""
    d = np.array(d, copy=True)
    m = d[..., 0] == SP["bos"]
    d[m] = np.concatenate([d[m][:, 1:], np.full((int(m.sum()), 1), SP["pad"], d.dtype)], 1)
    return d


def load_docs(n_items):
    z = np.load(os.path.join(BASE_DIR, "retrieved_docs.npz"))
    r = np.load(os.path.join(BASE_DIR, "b4", "retrieval.npz"))
    return {k: strip_leading(v) for k, v in
            {"minilm": z["docs"][:n_items], "miss": r["miss"][:n_items], "rand": r["rand"][:n_items]}.items()}


def base_lp(model, items, width, dev, bs=8):
    """Prompt-only scores with the prompt's leading 151643 dropped, aligned to sequences(items)."""
    assert all(it["prompt_ids"][0] == SP["bos"] for it in items)
    short = [dict(it, prompt_ids=it["prompt_ids"][1:]) for it in items]
    empty = np.full((len(items), 0), SP["pad"], np.int64)
    out = np.full((len(items) * C_WAY, width), np.nan, np.float32)
    out[:, 1:] = shared_prefix_lp(model, short, empty, width - 1, bs=bs, device=dev)
    return out


class GM8:
    """Shared-search five-layer 1-bit gradient memory; keys may live on a second GPU."""

    def __init__(self, model, dev, key_dev, store_tokens=20_000_000, build=True):
        from . import grad_memory_multi as gmm
        from .cheap_pilot import get_splits
        self.dev, self.kdev = dev, key_dev
        targets = [gmm.StreamTarget(model, nm, 256, "cos", "int8", dev) for nm in NAMES]
        self.t = {t.name: t for t in targets}
        if not build:
            return
        self.D = {nm: self.t[nm].d_out for nm in NAMES}
        self.Din = io_dims(self.t[SEARCH].mod)[0]
        t0 = time.time()
        sw = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"])), store_tokens)
        self.n = n = len(sw) * (sw.shape[1] - 1)
        keys = torch.empty(n, 256, dtype=torch.float16)
        self.bits = {nm: torch.empty(n, self.D[nm] // 8, dtype=torch.uint8) for nm in NAMES}
        self.vscale = {nm: torch.empty(n, dtype=torch.float16) for nm in NAMES}
        self.shifts = torch.arange(8, device=dev, dtype=torch.uint8)
        for lo, ins, grads in gmm._store_inputs(model, sw, targets, 2, dev, backward=True):
            if self.t[SEARCH].abar is None:
                self.t[SEARCH].abar = ins[SEARCH].mean(0)
            hi = lo + len(ins[SEARCH])
            keys[lo:hi] = F.normalize(self.t[SEARCH].key(ins[SEARCH]).float(), dim=-1).half().cpu()
            for nm in NAMES:
                g = grads[nm].float()
                self.vscale[nm][lo:hi] = g.abs().mean(dim=-1).clamp(min=1e-30).half().cpu()
                bt = (g >= 0).view(-1, self.D[nm] // 8, 8).to(torch.uint8)
                self.bits[nm][lo:hi] = (bt << self.shifts).sum(dim=-1, dtype=torch.uint8).cpu()
            if lo % (1 << 21) < 2 * (sw.shape[1] - 1):
                print(f"gm build {lo:,}/{n:,} ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
        self.keys = keys.to(key_dev)
        del keys
        print(f"built {n:,}-token 5L 1-bit GM in {time.time() - t0:.0f}s", flush=True)
        tune, _, _ = get_splits()
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES["news2026_val"])), 512, 257)[0][tune][:, 1:]
        ios = gmm.plain_io(model, targets, x, bs=8, dev=dev)
        self.rms_out = {nm: float(ios[1][nm].median().sqrt()) for nm in NAMES}
        self.t_scale = None
        d, _ = self.lookup(ios[0][SEARCH][:64].reshape(-1, self.Din), tau=0.0, raw=True)
        self.rms_d = {nm: float(d[nm].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)) for nm in NAMES}
        print(f"calibrated t_scale={self.t_scale:.4f} rms_d12={self.rms_d[SEARCH]:.5f}", flush=True)

    @torch.no_grad()
    def lookup(self, a, tau=None, raw=False):
        """Per layer, the scaled delta -c * rms_out / rms_d * sum_k w_k v_k (raw: unscaled, CPU) for search inputs a."""
        tau = TAU if tau is None else tau
        dev, M = self.dev, len(a)
        out = {nm: torch.zeros(M, self.D[nm], dtype=torch.float16 if raw else torch.float32,
                               device="cpu" if raw else dev) for nm in NAMES}
        top1 = torch.empty(M)
        for s in range(0, M, 512):
            e = min(M, s + 512)
            q = F.normalize(self.t[SEARCH].key(a[s:e].to(dev)).float(), dim=-1).half().to(self.kdev)
            bv = torch.full((e - s, K), -1e9, device=self.kdev)
            bi = torch.zeros((e - s, K), device=self.kdev, dtype=torch.long)
            for b0 in range(0, self.n, 500_000):
                sim = (q @ self.keys[b0:b0 + 500_000].T).float()
                tv, ti = torch.topk(sim, K, dim=-1)
                bv, sel = torch.topk(torch.cat([bv, tv], -1), K, dim=-1)
                bi = torch.cat([bi, ti + b0], -1).gather(1, sel)
            bv, bi = bv.to(dev), bi.to(dev)
            top1[s:e] = bv[:, 0].cpu()
            if self.t_scale is None:
                self.t_scale = float(bv[:, 0].median().clamp(min=1e-3))
            act = bv[:, 0] >= tau
            if not act.any():
                continue
            w = F.softmax(bv[act] / (0.3 * self.t_scale), dim=-1)
            ia = bi[act].cpu().reshape(-1)
            for nm in NAMES:
                D = self.D[nm]
                pk = self.bits[nm][ia].to(dev)
                sc = self.vscale[nm][ia].to(dev).float()
                v = ((pk.unsqueeze(-1) >> self.shifts) & 1).view(-1, D).float().mul_(2).sub_(1).mul_(sc[:, None])
                agg = torch.einsum("nk,nkd->nd", w, v.view(-1, K, D))
                if raw:
                    out[nm][s:e][act.cpu()] = agg.half().cpu()
                else:
                    out[nm][s:e][act] = -C_5L * self.rms_out[nm] / self.rms_d[nm] * agg
        return out, top1


def gm_fc(model, gm, items, dev, bs=16):
    """Forced-choice log-probs with GM 5L on prompt and candidate tokens."""
    x, ev, ans = sequences(items)
    assert (x[:, 0] == SP["bos"]).all()
    N, W1 = x.shape[0], x.shape[1] - 1
    x, valid = x[:, 1:], (ev | ans)[:, 1:]
    cap, lp = {}, np.full((N, W1), np.nan, np.float32)
    mods = {nm: gm.t[nm].mod for nm in NAMES}
    for s in range(0, N, bs):
        xb = torch.as_tensor(x[s:s + bs], device=dev)
        vm = torch.as_tensor(valid[s:s + bs], device=dev)
        h = mods[SEARCH].register_forward_hook(lambda m, i, o: cap.update(a=i[0].detach()))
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
        lp[s:s + bs, 1:] = np.where(valid[s:s + bs], ls, np.nan)
        del lg
    return lp


@torch.no_grad()
def generate(hf, gm, prompts, q_lens, max_new=16, dev="cuda", use_gm=True):
    """Greedy decoding with GM 5L live on each prompt's last q_lens tokens and on every generated token.
    The search keys come from the unedited model, so a plain cache and an edited cache advance together.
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
                if nm == SEARCH:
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


def contexts(items, docs):
    ctx = {"none": [[] for _ in items]}
    for r in RETR:
        ctx[r] = [enc(f"Context:\n{decode(_concat_docs(docs[r][i:i + 1], 4))[0]}\n\n") for i in range(len(items))]
    ctx[f"budget{BUDGET}"] = [enc(f"Context:\n{decode(docs['minilm'][i:i + 1, 0, :BUDGET])[0]}\n\n")
                              for i in range(len(items))]
    return ctx


def run_gen(model, gm, items, fewshot, docs, use_gm, t0):
    fs = enc(fewshot)
    q_ids = [enc(it["prompt"]) for it in items]
    for name, cx in contexts(items, docs).items():
        tag = f"gen_{name}" + ("_gm5" if use_gm else "")
        if os.path.exists(os.path.join(OUT, f"{tag}.npz")):
            continue
        bs = 8 if name == "none" or name.startswith("budget") else 4
        preds = []
        for s in range(0, len(items), bs):
            idx = range(s, min(len(items), s + bs))
            g = generate(model.hf, gm, [cx[i] + fs + q_ids[i] for i in idx],
                         [len(q_ids[i]) for i in idx], dev="cuda", use_gm=use_gm)
            preds += decode_preds(g)
        em, f1 = eval_gen(preds, items)
        save(tag, em=em, f1=f1, preds=preds)
        print(f"{tag} done ({time.time() - t0:.0f}s)", flush=True)


def load_items(n):
    data = json.load(open(os.path.join(BASE_DIR, "items.json")))
    return data["items"][:n], data["fewshot"]


def score_main(a):
    dev = "cuda"
    items, fewshot = load_items(a.n_items)
    docs = load_docs(a.n_items)
    os.makedirs(OUT, exist_ok=True)
    model = load_rt_model("qwen3_8B_base", dev).eval()
    x, ev, ans = sequences(items)
    width = x.shape[1] - 1
    t0 = time.time()
    path = os.path.join(OUT, "lps_score.npz")
    cache = dict(np.load(path)) if os.path.exists(path) else {}

    def put(key, fn):
        if key not in cache:
            cache[key] = fn().astype(np.float16)
            np.savez(path, **cache)
            print(f"scored {key} ({time.time() - t0:.0f}s)", flush=True)

    put("base", lambda: base_lp(model, items, width, dev))
    for r in RETR:
        put(f"{r}_concat4", lambda: shared_prefix_lp(model, items, _concat_docs(docs[r], 4), width, bs=2, device=dev))
        put(f"{r}_docs16", lambda: np.stack([shared_prefix_lp(model, items, docs[r][:, k], width, bs=4, device=dev)
                                             for k in range(K_DOCS)]))
    put(f"budget{BUDGET}", lambda: shared_prefix_lp(model, items, docs["minilm"][:, 0, :BUDGET], width, bs=8,
                                                    device=dev))
    print(f"passages scored ({time.time() - t0:.0f}s)", flush=True)
    run_gen(model, GM8(model, dev, dev, build=False), items, fewshot, docs, False, t0)


def gm_main(a):
    dev, kdev = "cuda:0", ("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    torch.cuda.set_device(0)
    items, fewshot = load_items(a.n_items)
    docs = load_docs(a.n_items)
    os.makedirs(OUT, exist_ok=True)
    model = load_rt_model("qwen3_8B_base", dev).eval()
    t0 = time.time()
    gm = GM8(model, dev, kdev, int(a.store_tokens))
    path = os.path.join(OUT, "lps_gm.npz")
    if not os.path.exists(path):
        np.savez(path, gm5=gm_fc(model, gm, items, dev).astype(np.float16))
    print(f"gm forced choice done ({time.time() - t0:.0f}s)", flush=True)
    run_gen(model, gm, items, fewshot, docs, True, t0)


def report_main(a):
    from .rt_evidence import paired_ci
    items, _ = load_items(a.n_items)
    x, ev, ans = sequences(items)
    src = source_in_store(items)
    S = {k: v.astype(np.float32) for k, v in np.load(os.path.join(OUT, "lps_score.npz")).items()}
    g = np.load(os.path.join(OUT, "lps_gm.npz"))["gm5"].astype(np.float32)
    for v in list(S.values()) + [g]:
        v[..., 0] = 0.0
    b = S["base"]
    acc = lambda lp: (answer_scores(lp, ans, C_WAY)[0].argmax(1) == 0).astype(float)
    mix = lambda arrs, pr: fixed_share_logprobs(np.stack(arrs), 0.01, pr)
    arms = {"base": b, "gm5": g}
    for r in RETR:
        d16 = [S[f"{r}_docs16"][k] for k in range(K_DOCS)]
        arms[f"concat4_{r}"] = S[f"{r}_concat4"]
        arms[f"mors_docs16_{r}"] = mix([b] + d16, group_prior(K_DOCS, 0, 0.5, 0.5, 0.0))
        arms[f"mors_docs16_{r}_gm5"] = mix([b] + d16 + [g], group_prior(K_DOCS, 1, 1 / 3, 1 / 3, 1 / 3))
        arms[f"mors_concat4_{r}_gm5"] = mix([b, S[f"{r}_concat4"], g], np.log([0.5, 0.25, 0.25]))
    bud = S[f"budget{BUDGET}"]
    arms[f"budget{BUDGET}"] = bud
    arms[f"mors_budget{BUDGET}"] = mix([b, bud], np.log([0.5, 0.5]))
    arms[f"mors_budget{BUDGET}_gm5"] = mix([b, bud, g], np.log([0.5, 0.25, 0.25]))
    A = {k: acc(v) for k, v in arms.items()}
    res = {"n_items": len(items), "n_in_store": int(src.sum()), "fc": {}, "gen": {}, "gm_vs_psg": {}}
    for k, v in A.items():
        res["fc"][k] = {"acc_all": float(v.mean()), "acc_in": float(v[src].mean())}
    pairs = [("none", "base", "gm5")] + [(r, f"mors_docs16_{r}", f"mors_docs16_{r}_gm5") for r in RETR]
    pairs.append((f"budget{BUDGET}", f"budget{BUDGET}", f"mors_budget{BUDGET}_gm5"))
    for name, p0, p1 in pairs:
        d = A[p1][src] - A[p0][src]
        boot = np.random.default_rng(0).integers(0, len(d), (10000, len(d)))
        res["gm_vs_psg"][name] = {"psg": float(A[p0][src].mean()), "psg_gm5": float(A[p1][src].mean()),
                                  "diff": float(d.mean()), "p_one_sided": float((d[boot].mean(1) <= 0).mean()),
                                  **paired_ci(A[p1][src], A[p0][src])}
    for name in CTXS:
        row = {}
        for tag in (f"gen_{name}", f"gen_{name}_gm5"):
            fn = os.path.join(OUT, f"{tag}.npz")
            if os.path.exists(fn):
                z = np.load(fn)
                row[tag] = {"em_all": float(z["em"].mean()), "em_in": float(z["em"][src].mean()),
                            "f1_all": float(z["f1"].mean()), "f1_in": float(z["f1"][src].mean())}
        res["gen"][name] = row
    json.dump(res, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    for name, v in res["gm_vs_psg"].items():
        print(f"{name:10s} psg={v['psg'] * 100:5.1f} +gm5={v['psg_gm5'] * 100:5.1f} "
              f"diff={v['diff'] * 100:+5.1f} p={v['p_one_sided']:.4f}")
    for name, row in res["gen"].items():
        print(name, {k: round(r["em_in"] * 100, 1) for k, r in row.items()})


if __name__ == "__main__":
    if BACKEND != "qwen3":
        raise SystemExit("set NPSCALE_TOKENIZER=qwen3")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["score", "gm", "report"])
    p.add_argument("--n_items", type=int, default=1000)
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--out", default=OUT)
    p.add_argument("--tau", type=float, default=TAU)
    a = p.parse_args()
    OUT, TAU = a.out, a.tau
    {"score": score_main, "gm": gm_main, "report": report_main}[a.cmd](a)
