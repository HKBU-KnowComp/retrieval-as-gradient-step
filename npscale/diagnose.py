"""Evaluation-only diagnosis on trained checkpoints.

    knn      arm B: kNN-LM on a parametric checkpoint (lambda / temperature sweep), memorization with and
             without same-document keys, D2 (fixed vs learned interpolation), D3 (copy-only positions)
    rag      arm C: parametric checkpoint with neighbors prepended at inference only
    d1       neighbor parse-state precision for n-gram keys, frozen-LM keys, oracle and random retrieval
    d6       PFN/CCA checkpoint: loss vs test-time k (incl. k > train k), order sensitivity, noise robustness
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .data import get_corpus, fresh_docs, make_batch
from .datastore import ChunkIndex, NgramFeaturizer, LMFeaturizer, retrieve_for_batch
from .evaluate import score_docs, kl_per_token, completion_accuracy, neighbor_state_precision, true_logprob
from .knnlm import KNNLM
from .model import GPT, GPTConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_run(name, device="cuda"):
    d = os.path.join(ROOT, "runs", name)
    cfg = json.load(open(os.path.join(d, "config.json")))
    st = torch.load(os.path.join(d, "model_fp16.pt"), map_location=device)
    m = GPT(GPTConfig(**st["cfg"])).to(device)
    m.load_state_dict({k: v.float() for k, v in st["model"].items()})
    return m.eval(), cfg


def knn_eval(model, cfg, corpus, heldout, dev, n_eval=500):
    res = {}
    rng = np.random.default_rng(0)
    knn = KNNLM(model, corpus, k=32, device=dev)
    res["knn_store_tokens"] = int(len(knn.vals))
    res["knn_store_bytes"] = int(knn.key_bytes())
    ev = np.arange(min(n_eval, heldout.n_docs))
    best = None
    for temp, (out, st) in knn.score_docs(heldout, ev, temps=(0.3, 1.0, 3.0, 10.0)).items():
        for lam, lq in out.items():
            kl, _ = kl_per_token(heldout, lq, ev)
            res[f"gen_kl_T{temp}_lam{lam}"] = kl
            if best is None or kl < best[0]:
                best = (kl, temp, lam)
        res[f"knn_top1_acc_T{temp}"] = st["knn_top1_acc"]
    res["gen_kl_best"], res["best_temp"], res["best_lam"] = best
    res["gen_kl_lm_only"] = res[f"gen_kl_T{best[1]}_lam0.0"]
    knn.temp = best[1]
    mem_ids = rng.choice(corpus.n_docs, 500, replace=False)
    mem_c = corpus.subset(mem_ids)
    mem_c.grammars = corpus.grammars
    for excl in (False, True):
        out, _ = knn.score_docs(mem_c, np.arange(mem_c.n_docs), in_index=True, index_doc_ids=mem_ids, exclude_same_doc=excl)
        tag = "L2" if excl else "L0"
        res[f"mem_kl_{tag}_by_lam"] = {str(l): kl_per_token(mem_c, lq)[0] for l, lq in out.items()}
    # D2: learned, context-dependent interpolation weight vs the best constant weight
    res["d2"] = learned_gate(model, knn, heldout, dev)
    # D3: positions whose true next token never appears among the k neighbors' values
    res["d3"] = copy_only(model, knn, heldout, dev, lam=best[2])
    res["gen_acc_knn"], _ = completion_accuracy(model, heldout, np.arange(256), knn=knn_with(knn, best[2]))
    return res


class knn_with:
    def __init__(self, knn, lam):
        self.knn, self.lam = knn, lam

    def mix(self, logits, h):
        return self.knn.mix(logits, h, lam=self.lam)


def _collect(model, knn, corpus, ids, dev):
    pad = corpus.sp["pad"]
    H, Y, PL, PK, HIT = [], [], [], [], []
    for s in range(0, len(ids), 32):
        x, _, _ = make_batch(corpus, ids[s:s + 32], dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            logits, h = model(x[:, :-1], return_hidden=True)
        y = x[:, 1:]
        m = y != pad
        dist, idx = knn.search(h[m])
        w = F.softmax(-dist / knn.temp, 1)
        pk = torch.zeros(int(m.sum()), knn.vocab, device=dev).scatter_add_(1, knn.vals[idx], w)
        HIT.append((knn.vals[idx] == y[m][:, None]).any(1))
        feats = torch.cat([h[m].float(), pk, F.softmax(logits[m].float(), -1), dist[:, :1], dist.mean(1, keepdim=True)], 1)
        H.append(feats); Y.append(y[m]); PL.append(F.softmax(logits[m].float(), -1)); PK.append(pk)
    return torch.cat(H), torch.cat(Y), torch.cat(PL), torch.cat(PK), torch.cat(HIT)


def learned_gate(model, knn, heldout, dev):
    ids = np.arange(min(600, heldout.n_docs))
    X, Y, PL, PK, _ = _collect(model, knn, heldout, ids, dev)
    n = len(X)
    tr = torch.arange(n, device=dev) < int(0.6 * n)
    te = ~tr
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-5
    Xn = (X - mu) / sd
    gate = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, 1)).to(dev)
    agg = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, knn.vocab)).to(dev)
    opt = torch.optim.Adam(list(gate.parameters()) + list(agg.parameters()), 3e-3)
    for it in range(1500):
        b = torch.randint(0, int(tr.sum()), (4096,), device=dev)
        lam = torch.sigmoid(gate(Xn[tr][b]))
        p = (1 - lam) * PL[tr][b] + lam * PK[tr][b]
        loss_g = -torch.log(p.gather(1, Y[tr][b][:, None]) + 1e-9).mean()
        loss_a = F.cross_entropy(agg(Xn[tr][b]), Y[tr][b])
        opt.zero_grad(); (loss_g + loss_a).backward(); opt.step()

    def nll(p):
        return float(-torch.log(p.gather(1, Y[te][:, None]) + 1e-9).mean())
    with torch.no_grad():
        consts = {str(l): nll((1 - l) * PL[te] + l * PK[te]) for l in (0.0, 0.05, 0.1, 0.25, 0.5)}
        lam = torch.sigmoid(gate(Xn[te]))
        return {"nll_const_lam": consts, "nll_learned_gate": nll((1 - lam) * PL[te] + lam * PK[te]),
                "nll_learned_aggregator": nll(F.softmax(agg(Xn[te]), -1)), "n_test_tokens": int(te.sum())}


def copy_only(model, knn, heldout, dev, lam):
    ids = np.arange(min(400, heldout.n_docs))
    _, Y, PL, PK, HIT = _collect(model, knn, heldout, ids, dev)
    p_mix = (1 - lam) * PL + lam * PK
    out = {"frac_positions_target_not_in_neighbors": float((~HIT).float().mean())}
    for tag, m in (("target_in_neighbors", HIT), ("target_not_in_neighbors", ~HIT)):
        if m.sum() == 0:
            continue
        out[f"nll_lm_{tag}"] = float(-torch.log(PL[m].gather(1, Y[m][:, None]) + 1e-9).mean())
        out[f"nll_knnlm_{tag}"] = float(-torch.log(p_mix[m].gather(1, Y[m][:, None]) + 1e-9).mean())
    return out


@torch.no_grad()
def rag_infer(model, corpus, heldout, dev, k=4, n_eval=500):
    """Arm C: a parametric model gets neighbors only at inference, prepended to the document.

    Neighbors are retrieved once with the first 32 input tokens as key; the score covers tokens after
    the first 64 input positions, compared with the same tokens scored without neighbors."""
    index = ChunkIndex(corpus, featurizer=NgramFeaturizer(pad_id=corpus.sp["pad"]), device=dev, build_dups=False)
    pad = corpus.sp["pad"]
    ids = np.arange(min(n_eval, heldout.n_docs))
    tot = {"with": 0.0, "without": 0.0, "n": 0}
    for s in range(0, len(ids), 32):
        x, _, _ = make_batch(heldout, ids[s:s + 32], dev)
        cid = index.search(x[:, :32], k, level="L0")
        vals = index.values(cid).reshape(len(x), -1)
        vals = torch.where(vals == pad, torch.full_like(vals, corpus.sp["sep"]), vals)
        inp = torch.cat([vals, x], 1)
        with torch.autocast("cuda", dtype=torch.float16):
            lw = model(inp[:, :-1]).float()[:, vals.shape[1]:]
            lo = model(x[:, :-1]).float()
        y = x[:, 1:]
        m = y != pad
        m[:, :64] = False
        for tag, lg in (("with", lw), ("without", lo)):
            tot[tag] += (F.cross_entropy(lg.transpose(1, 2), y, reduction="none", ignore_index=pad) * m).sum().item()
        tot["n"] += m.sum().item()
    return {"rag_nll_after64": tot["with"] / tot["n"], "noretr_nll_after64": tot["without"] / tot["n"]}


def d1_keys(model_param, corpus, heldout, dev, k=4):
    """Precision of neighbors w.r.t. ground-truth parse state for different similarity spaces."""
    pad = corpus.sp["pad"]
    ev = np.arange(min(300, heldout.n_docs))
    out = {}
    feats = {"ngram": NgramFeaturizer(pad_id=pad), "lm_state": LMFeaturizer(model_param, pad), "lm_ctx": None}
    for name, f in feats.items():
        idx = ChunkIndex(corpus, featurizer=f, device=dev, build_dups=False,
                         ctx_model=model_param if name == "lm_ctx" else None)
        out[name] = neighbor_state_precision(idx, heldout, ev, k)
        if name == "ngram":
            out["oracle"] = neighbor_state_precision(idx, heldout, ev, k, mode="oracle")
            out["random"] = neighbor_state_precision(idx, heldout, ev, k, mode="random")
        del idx
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def d6(model, cfg, corpus, heldout, dev):
    km = load_run(cfg["key_model"], dev)[0] if cfg.get("key_model") else None
    index = ChunkIndex(corpus, key_len=cfg["chunk"], stride=cfg["chunk"] // 2, value_len=cfg["value_len"],
                       featurizer=NgramFeaturizer(pad_id=corpus.sp["pad"]), device=dev, build_dups=False,
                       ctx_model=km)
    ev = np.arange(min(500, heldout.n_docs))
    res = {"nll_vs_k": {}, "kl_vs_k": {}}
    for k in (0, 1, 2, 4, 8, 16):
        r = None if k == 0 else {"index": index, "k": k, "level": "L0"}
        lq, s = score_docs(model, heldout, ev, retr=r)
        res["nll_vs_k"][k] = s["nll"]
        res["kl_vs_k"][k] = kl_per_token(heldout, lq, ev)[0]
    # order sensitivity: reverse neighbor order
    rev = _ReversedIndex(index)
    lq, s = score_docs(model, heldout, ev, retr={"index": rev, "k": cfg["k"], "level": "L0"})
    res["nll_reversed_order"] = s["nll"]
    # robustness: replace a fraction of neighbors with random chunks
    for frac in (0.25, 0.5, 1.0):
        noisy = _NoisyIndex(index, frac)
        lq, s = score_docs(model, heldout, ev, retr={"index": noisy, "k": cfg["k"], "level": "L0"})
        res[f"nll_noise{frac}"] = s["nll"]
    return res


class _ReversedIndex:
    def __init__(self, idx):
        self.__dict__.update(idx.__dict__)
        self._idx = idx

    def search(self, *a, **kw):
        return self._idx.search(*a, **kw).flip(1)

    def values(self, cid):
        return self._idx.values(cid)


class _NoisyIndex(_ReversedIndex):
    def __init__(self, idx, frac):
        super().__init__(idx)
        self.frac = frac

    def search(self, *a, **kw):
        c = self._idx.search(*a, **kw)
        swap = (torch.rand(c.shape, device=c.device) < self.frac) & (c >= 0)
        return torch.where(swap, torch.randint(0, self._idx.n, c.shape, device=c.device), c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--what", nargs="+", default=["knn", "rag", "d1"])
    a = p.parse_args()
    dev = "cuda"
    model, cfg = load_run(a.run, dev)
    corpus = get_corpus(cfg["spec"], cfg["n_docs"], seed=0)
    heldout = fresh_docs(corpus, 1000, seed=1234)
    out_path = os.path.join(ROOT, "runs", a.run, "diagnose.json")
    part_path = out_path + ".part"   # launch.py treats diagnose.json as the done marker
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    if os.path.exists(part_path):
        res.update(json.load(open(part_path)))
    for w in a.what:
        if w in res:
            continue
        if w == "knn":
            res["knn"] = knn_eval(model, cfg, corpus, heldout, dev)
        elif w == "rag":
            res["rag"] = rag_infer(model, corpus, heldout, dev)
        elif w == "d1":
            res["d1"] = d1_keys(model, corpus, heldout, dev)
        elif w == "d6":
            res["d6"] = d6(model, cfg, corpus, heldout, dev)
        json.dump(res, open(part_path, "w"), indent=1, default=float)
        torch.cuda.empty_cache()
        print(w, "done", flush=True)
    if os.path.exists(part_path):
        os.replace(part_path, out_path)
    print(json.dumps(res, default=float)[:3000])


if __name__ == "__main__":
    main()
