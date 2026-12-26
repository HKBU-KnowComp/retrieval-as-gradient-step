"""Replace the oracle evidence of the evidence experiments with real document-level retrieval.

The datastore holds the evidence documents of the unseen test grammars plus `--n_distract` documents
of training-pool grammars. A query retrieves E documents using only its first P tokens; evaluation
uses the finished oracle-trained evidence models (no retraining).

Key spaces (document-level):
    ngram       hashed n-gram bag of the prefix / of the whole stored document
    lm          mean-pooled final hidden states of a frozen GPT (an E=0 evidence run)
    learned     small MLP on [lm, ngram] features trained contrastively (InfoNCE) on pool grammars:
                a prefix and another document of the same grammar are a positive pair
    oracle      E documents of the query's grammar (the upper bound of the evidence table)
    random      E random store documents

Metrics: same-grammar precision@E, and for each evidence model and key space the unseen-grammar KL
(whole document) and NLL on tokens after the prefix (leak-free: the retrieval never saw them).

    python -m npscale.docretrieval --models ev_setx_E4_1.3M ev_setx_E1_1.3M ev_prefix_E4_1.3M
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .datastore import NgramFeaturizer
from .diagnose import load_run
from .evaluate import kl_per_token
from .evidence import get_pool, eval_sets, build_inputs, micro_batches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def padded(corpus, ids, P=None):
    docs = [corpus.doc(i)[:P] if P else corpus.doc(i) for i in ids]
    T = max(len(d) for d in docs)
    x = np.full((len(docs), T), corpus.sp["pad"], np.int64)
    for b, d in enumerate(docs):
        x[b, :len(d)] = d
    return torch.as_tensor(x, device="cuda")


@torch.no_grad()
def features(corpus, ids, key_model, ngram, P=None, bs=1024):
    """-> (lm (n, d), ng (n, 512)) unit-normalized float16 features of whole docs or P-token prefixes."""
    pad = corpus.sp["pad"]
    lm, ng = [], []
    for s in range(0, len(ids), bs):
        x = padded(corpus, ids[s:s + bs], P)
        with torch.autocast("cuda", dtype=torch.float16):
            _, h = key_model(x, return_hidden=True)
        m = (x != pad).unsqueeze(-1).float()
        lm.append(F.normalize((h.float() * m).sum(1) / m.sum(1), dim=1).half())
        ng.append(ngram(x).half())
    return torch.cat(lm), torch.cat(ng)


class KeyNet(torch.nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.q = torch.nn.Sequential(torch.nn.Linear(d_in, 512), torch.nn.GELU(), torch.nn.Linear(512, d))
        self.k = torch.nn.Sequential(torch.nn.Linear(d_in, 512), torch.nn.GELU(), torch.nn.Linear(512, d))

    def enc(self, f, side):
        return F.normalize((self.q if side == "q" else self.k)(f.float()), dim=1)


def train_keynet(pool, fq, fk, steps=3000, G=512, temp=0.05, seed=0):
    """InfoNCE over pool grammars: query = prefix features of one doc, key = whole-doc features of
    another doc of the same grammar; the other G-1 grammars in the batch are negatives."""
    rng = np.random.default_rng(seed)
    order = np.argsort(pool.gid, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(pool.gid, minlength=len(pool.grammars)))])
    net = KeyNet(fq.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    for step in range(steps):
        gs = rng.choice(len(pool.grammars), G, replace=False)
        a = np.empty(G, np.int64)
        b = np.empty(G, np.int64)
        for j, g in enumerate(gs):
            a[j], b[j] = rng.choice(order[start[g]:start[g + 1]], 2, replace=False)
        q = net.enc(fq[torch.as_tensor(a, device="cuda")], "q")
        k = net.enc(fk[torch.as_tensor(b, device="cuda")], "k")
        loss = F.cross_entropy(q @ k.T / temp, torch.arange(G, device="cuda"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"keynet step {step + 1} loss {loss.item():.3f}", flush=True)
    return net.eval()


@torch.no_grad()
def topk(q, keys, k, bs=1024):
    out = []
    for s in range(0, len(q), bs):
        out.append((q[s:s + bs].float() @ keys.float().T).topk(k, dim=1).indices)
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def score_with(model, arm, qc, ev_lists, store, P, tb):
    """Per query log q(doc) and NLL on target positions >= P (inputs after the retrieval prefix)."""
    model.eval()
    n = qc.n_docs
    logq = np.zeros(n)
    tot, cnt = 0.0, 0
    E = len(ev_lists[0])
    for s, e in micro_batches(n, E, tb * 2):
        q = np.arange(s, e)
        x, tm, neigh = build_inputs(arm, qc, q, [ev_lists[i] for i in q], store, "cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(x[:, :-1], neighbors=neigh)
        lp = -F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction="none") * tm
        logq[s:e] = lp.sum(1).cpu().numpy()
        # query target positions: the last len(doc)-1 True entries of tm per row; keep those >= P
        qpos = tm.cumsum(1) - 1
        late = tm & (qpos >= P - 1)
        tot -= (lp * late).sum().item()
        cnt += int(late.sum())
    return logq, tot / cnt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["ev_setx_E4_1.3M", "ev_setx_E1_1.3M", "ev_prefix_E4_1.3M",
                                                     "ev_prefix_E1_1.3M"])
    p.add_argument("--key_model", default="ev_prefix_E0_1.3M")
    p.add_argument("--n_distract", type=int, nargs="+", default=[0, 65536, 524288])
    p.add_argument("--E", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--P", type=int, default=64)
    p.add_argument("--keynet_steps", type=int, default=3000)
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "docretrieval.json"))
    a = p.parse_args(argv)
    torch.manual_seed(0)
    pool = get_pool(16384, 32, 2000)
    sets = eval_sets(pool, 2000)
    uq, usrc, _ = sets["unseen"]
    ev = usrc.c
    key_model = load_run(a.key_model)[0]
    ngram = NgramFeaturizer(pad_id=pool.sp["pad"])

    # features: pool docs (prefix + whole), unseen evidence docs (whole), unseen queries (prefix)
    pool_ids = np.arange(pool.n_docs)
    pq_lm, pq_ng = features(pool, pool_ids, key_model, ngram, P=a.P)
    pk_lm, pk_ng = features(pool, pool_ids, key_model, ngram)
    ek_lm, ek_ng = features(ev, np.arange(ev.n_docs), key_model, ngram)
    qq_lm, qq_ng = features(uq, np.arange(uq.n_docs), key_model, ngram, P=a.P)
    net = train_keynet(pool, torch.cat([pq_lm, pq_ng], 1), torch.cat([pk_lm, pk_ng], 1), a.keynet_steps)
    with torch.no_grad():
        learned = lambda lm, ng, side: torch.cat([net.enc(torch.cat([lm[s:s + 65536], ng[s:s + 65536]], 1), side)
                                                  for s in range(0, len(lm), 65536)]).half()
        spaces = {
            "ngram": (qq_ng, ek_ng, pk_ng),
            "lm": (qq_lm, ek_lm, pk_lm),
            "learned": (learned(qq_lm, qq_ng, "q"), learned(ek_lm, ek_ng, "k"), learned(pk_lm, pk_ng, "k")),
        }

    rng = np.random.default_rng(0)
    res = {"P": a.P, "n_queries": int(uq.n_docs), "n_unseen_grammars": len(uq.grammars), "precision": {}, "models": {}}
    retrieved = {}
    Emax = max(a.E)
    for nd in a.n_distract:
        dist_ids = np.sort(rng.choice(pool.n_docs, nd, replace=False)) if nd else np.zeros(0, np.int64)
        # store = unseen evidence docs (labels = their grammar) + pool distractors (label -1)
        store = ev.concat(pool.subset(dist_ids)) if nd else ev
        label = np.concatenate([ev.gid, -np.ones(nd, np.int64)])
        for name, (qf, ekf, pkf) in spaces.items():
            keys = torch.cat([ekf, pkf[torch.as_tensor(dist_ids, device="cuda")]]) if nd else ekf
            idx = topk(qf, keys, Emax)
            hit = label[idx] == uq.gid[:, None]
            res["precision"][f"{name}_d{nd}"] = {E: float(hit[:, :E].mean()) for E in a.E}
            retrieved[(name, nd)] = (store, idx)
            print(name, nd, res["precision"][f"{name}_d{nd}"], flush=True)
        r = np.random.default_rng(1)
        retrieved[("random", nd)] = (store, r.integers(0, store.n_docs, (uq.n_docs, Emax)))
    oracle = np.stack([usrc.pick(int(g), Emax, np.random.default_rng([7, i])) for i, g in enumerate(uq.gid)])
    retrieved[("oracle", 0)] = (ev, oracle)
    del pk_lm, pk_ng, pq_lm, pq_ng
    torch.cuda.empty_cache()

    for m in a.models:
        model, cfg = load_run(m)
        arm, tb = cfg["arm"], cfg["tok_budget"]
        out = {}
        lq, late = score_with(model, arm, uq, [np.zeros(0, np.int64)] * uq.n_docs, ev, a.P, tb)
        out["E0"] = {"kl": kl_per_token(uq, lq)[0], "nll_after_prefix": late}
        for (name, nd), (store, idx) in retrieved.items():
            for E in a.E:
                lq, late = score_with(model, arm, uq, [row[:E] for row in idx], store, a.P, tb)
                out[f"{name}_d{nd}_E{E}"] = {"kl": kl_per_token(uq, lq)[0], "nll_after_prefix": late}
        res["models"][m] = out
        print(m, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out.items()}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
