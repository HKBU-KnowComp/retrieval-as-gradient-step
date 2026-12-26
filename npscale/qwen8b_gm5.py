"""Five-layer 1-bit gradient memory on Qwen3-8B-Base with one shared search (20M News-2026 store).

Keys come from the input of layer 12's o_proj (as in qwen8b_gm); values are 1-bit signs of the o_proj
output gradients at layers 3, 12, 21, 30 and 35, the 8B counterparts of 1.7B's 2/9/16/23/27. Only
layer 3's output is a gradient leaf, so the gradients at later layers keep every path above layer 3.

shard  fp16 8B on one GPU: writes keys and per-layer values for 1/n of the store under --shard_root
       and keeps each evaluation query's running top-k (global token ids).
merge  exact fp32 8B: global top-k, per-layer aggregated deltas, scores at several (c, tau).
report  GM 5L alone, MoRS (16 passages + GM 5L), and MoRS with the c ladder as three sources.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen8b_gm5 shard --shard 0 --n_shards 4 --shard_root /tmp/x
    NPSCALE_TOKENIZER=qwen3 NPSCALE_NO_AMP=1 python -m npscale.qwen8b_gm5 merge --n_shards 4 --shard_root /tmp/x
    python -m npscale.qwen8b_gm5 report
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .clusterbma import fixed_share_logprobs
from .grad_memory import LOSS_SCALE
from .knnlm import l2_topk
from .mixvariants import group_prior
from .mors_equal_flop import wnll
from .qwen8b_gm import EVALS, N_EVAL, Q, PREFIX, K, DIM, TEMP, Keyer, eval_rows, get_splits
from .realtext import RT, load_corpus, load_rt_model
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows

OUT_DIR = os.path.join("runs", "qwen3_8B_fp32")
LAYERS = (3, 12, 21, 30, 35)
SEARCH = 12
CS = (0.02, 0.05, 0.1)
TAUS = (0.0, 0.7)


def o_proj(model, layer):
    return model.hf.model.layers[layer].self_attn.o_proj


@torch.no_grad()
def capture(model, seqs, bs, dev, layer=SEARCH):
    mod, cap, out = o_proj(model, layer), {}, []
    h = mod.register_forward_hook(lambda m, i, o: cap.__setitem__("a", i[0].detach()))
    try:
        for s in range(0, len(seqs), bs):
            model(torch.as_tensor(seqs[s:s + bs], device=dev))
            out.append(cap.pop("a"))
    finally:
        h.remove()
    return out


@torch.no_grad()
def update_topk(Qk, best_ip, best_idx, keys, offset, dev, qchunk=4096):
    keys = keys.to(dev)
    knorm = torch.zeros(len(keys), device=dev)
    for c in range(0, len(Qk), qchunk):
        c1 = min(len(Qk), c + qchunk)
        q = Qk[c:c1].to(dev)
        _, idx = l2_topk(q, keys, knorm, K)
        ip = torch.einsum("qd,qkd->qk", q.float(), keys[idx].float()).cpu()
        cand_ip = torch.cat([best_ip[c:c1], ip], 1)
        cand_idx = torch.cat([best_idx[c:c1], idx.cpu() + offset], 1)
        top, order = cand_ip.topk(K, dim=1)
        best_ip[c:c1], best_idx[c:c1] = top, cand_idx.gather(1, order)
    del keys, knorm


def shard_main(a):
    from .hf import load_hf
    dev = "cuda"
    model = load_hf("Qwen/Qwen3-8B-Base", dev, torch.float16).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    smod = o_proj(model, SEARCH)
    d_in, d_out = smod.in_features, smod.out_features
    nb = d_out // 8
    keyer = Keyer(d_in, dev)
    windows = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"])), 2e7)
    keyer.abar = capture(model, windows[:4, :-1], 4, dev)[0].float().reshape(-1, d_in).mean(0)

    rows = eval_rows()
    Qs = {}
    for e in EVALS:
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0][rows[e]]
        Qs[e] = torch.cat([keyer(t.reshape(-1, d_in)).cpu() for t in capture(model, x[:, 1:-1], 8, dev)])
    best_ip = {e: torch.full((len(q), K), -1e30) for e, q in Qs.items()}
    best_idx = {e: torch.zeros((len(q), K), dtype=torch.long) for e, q in Qs.items()}

    W = len(windows)
    w0, w1 = a.shard * W // a.n_shards, (a.shard + 1) * W // a.n_shards
    sw = windows[w0:w1][:a.limit_windows or None]
    per = sw.shape[1] - 1
    n_tok, tok0 = len(sw) * per, w0 * per
    d = os.path.join(a.shard_root, f"s{a.shard}")
    os.makedirs(d, exist_ok=True)
    keys_mm = np.lib.format.open_memmap(os.path.join(d, "keys.npy"), "w+", np.float16, (n_tok, DIM))
    vals_mm = {l: np.lib.format.open_memmap(os.path.join(d, f"vals_L{l}.npy"), "w+", np.uint8, (n_tok, nb))
               for l in LAYERS}
    sc_mm = {l: np.lib.format.open_memmap(os.path.join(d, f"sc_L{l}.npy"), "w+", np.float32, (n_tok,))
             for l in LAYERS}
    print(f"shard {a.shard}/{a.n_shards}: {n_tok:,} tokens from global token {tok0:,}", flush=True)

    cap = {}
    first = min(LAYERS)

    def make_hook(l):
        def fn(m, i, o):
            if l == first:
                o = o.detach().requires_grad_()
            else:
                o.retain_grad()
            if l == SEARCH:
                cap["a"] = i[0].detach()
            cap[l] = o
            return o
        return fn

    hooks = [o_proj(model, l).register_forward_hook(make_hook(l)) for l in LAYERS]
    t0, bad = time.time(), 0
    try:
        for cw in range(0, len(sw), a.chunk_windows):
            sub = sw[cw:cw + a.chunk_windows]
            base = cw * per
            ck = torch.empty(len(sub) * per, DIM, dtype=torch.float16)
            for s in range(0, len(sub), a.bs):
                xb = torch.as_tensor(sub[s:s + a.bs], device=dev)
                for scale in (LOSS_SCALE, 16.0, 1.0, 1 / 16):
                    cap.clear()
                    with torch.enable_grad():
                        lg = model(xb[:, :-1])
                        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1),
                                               reduction="sum")
                        (loss * scale).backward()
                    bs_ = {l: cap[l].grad.float().reshape(-1, d_out) / scale for l in LAYERS}
                    if all(torch.isfinite(b).all() for b in bs_.values()):
                        break
                ai = cap["a"].float().reshape(-1, d_in)
                ok = torch.isfinite(ai).all(1)
                for b in bs_.values():
                    ok &= torch.isfinite(b).all(1)
                bad += int((~ok).sum())
                p0 = s * per
                n = len(ai)
                ck[p0:p0 + n] = keyer(torch.where(ok[:, None], ai, keyer.abar[None])).cpu()
                for l, b in bs_.items():
                    b = torch.where(ok[:, None], b, torch.zeros_like(b))
                    vals_mm[l][base + p0:base + p0 + n] = np.packbits((b > 0).cpu().numpy(), axis=1)
                    sc_mm[l][base + p0:base + p0 + n] = b.abs().mean(1).cpu().numpy()
                del lg, loss, bs_, ai
                cap.clear()
            keys_mm[base:base + len(ck)] = ck.numpy()
            torch.cuda.empty_cache()
            for e in EVALS:
                update_topk(Qs[e], best_ip[e], best_idx[e], ck, tok0 + base, dev)
            done = (cw + len(sub)) * per
            el = time.time() - t0
            print(f"shard {a.shard}: {done:,}/{n_tok:,} tok {el:.0f}s ({done / el:.0f} tok/s) "
                  f"non-finite {bad}", flush=True)
    finally:
        for h in hooks:
            h.remove()
    for mm in [keys_mm, *vals_mm.values(), *sc_mm.values()]:
        mm.flush()
    for e in EVALS:
        np.save(os.path.join(d, f"{e}_ip.npy"), best_ip[e].numpy())
        np.save(os.path.join(d, f"{e}_idx.npy"), best_idx[e].numpy())
    json.dump({"build_s": time.time() - t0, "n_tokens": n_tok, "tok0": tok0, "non_finite": bad},
              open(os.path.join(d, "meta.json"), "w"))
    print(f"shard {a.shard} saved in {time.time() - t0:.0f}s", flush=True)


def global_topk(e, n_shards, root):
    dirs = [os.path.join(root, f"s{i}") for i in range(n_shards)]
    ip = torch.cat([torch.from_numpy(np.load(os.path.join(d, f"{e}_ip.npy"))) for d in dirs], 1)
    idx = torch.cat([torch.from_numpy(np.load(os.path.join(d, f"{e}_idx.npy"))) for d in dirs], 1)
    top, order = ip.topk(K, dim=1)
    return top, idx.gather(1, order)


def shard_offsets(n_shards, root):
    metas = [json.load(open(os.path.join(root, f"s{i}", "meta.json"))) for i in range(n_shards)]
    return [m["tok0"] for m in metas], [m["n_tokens"] for m in metas]


def layer_store(l, n_shards, root):
    """All shards' 1-bit values and scales for one layer, loaded into RAM in global token order."""
    vals = np.concatenate([np.load(os.path.join(root, f"s{i}", f"vals_L{l}.npy")) for i in range(n_shards)])
    sc = np.concatenate([np.load(os.path.join(root, f"s{i}", f"sc_L{l}.npy")) for i in range(n_shards)])
    return vals, sc


def build_deltas(a, mod_out, dev, tune_locals):
    """Write each (eval, layer) aggregated delta, normalized to unit median rms on tune rows, to shard_root."""
    tok0s, ntoks = shard_offsets(a.n_shards, a.shard_root)
    assert all(tok0s[i] + ntoks[i] == tok0s[i + 1] for i in range(len(tok0s) - 1)) and tok0s[0] == 0
    tops = {e: global_topk(e, a.n_shards, a.shard_root) for e in EVALS}
    lut = torch.from_numpy(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
                           .astype(np.float32) * 2 - 1).to(dev)
    T = Q - 2
    for l in LAYERS:
        if all(os.path.exists(os.path.join(a.shard_root, f"D_{e}_L{l}.npy")) for e in EVALS):
            continue
        t0 = time.time()
        vals, sc = layer_store(l, a.n_shards, a.shard_root)
        for e in EVALS:
            top, gidx = tops[e]
            scale = top[:2048, 0].median().clamp(min=1e-3)
            D = np.empty((len(top), mod_out), np.float16)
            for c in range(0, len(top), 2048):
                c1 = min(len(top), c + 2048)
                ii = gidx[c:c1].numpy()
                v = lut[torch.from_numpy(vals[ii]).to(dev).long()].reshape(c1 - c, K, mod_out)
                v = v * torch.from_numpy(sc[ii]).to(dev)[..., None]
                w = F.softmax(top[c:c1].to(dev) / (TEMP * scale), -1)
                D[c:c1] = torch.einsum("ck,ckd->cd", w, v).half().cpu().numpy()
            n_rows = len(top) // T
            Dv = D.reshape(n_rows, T, mod_out)
            rms = np.sqrt(np.median((Dv[tune_locals[e]].astype(np.float32) ** 2).mean(-1)))
            np.save(os.path.join(a.shard_root, f"D_{e}_L{l}.npy"), (Dv / max(float(rms), 1e-30)).astype(np.float16))
        del vals, sc
        print(f"deltas layer {l} done ({time.time() - t0:.0f}s)", flush=True)
    return {e: tops[e][0][:, 0].view(-1, T) for e in EVALS}


@torch.no_grad()
def score(model, window, deltas, dev):
    seq = torch.as_tensor(window[1:][None], device=dev)
    hs = [o_proj(model, l).register_forward_hook(
        lambda m, i, o, d=d: o + d.to(o.device, o.dtype)[None]) for l, d in deltas.items()]
    try:
        lg = model(seq[:, :-1])
    finally:
        for h in hs:
            h.remove()
    n = len(window) - 2
    lp = -F.cross_entropy(lg[0, -n:].float(), seq[0, -n:], reduction="none")
    row = np.full(len(window) - 1, np.nan, np.float32)
    row[1:] = lp.cpu().numpy()
    row[:PREFIX - 1] = np.nan
    return row


def merge_main(a):
    dev = "cuda"
    model = load_rt_model("qwen3_8B_fp32", dev).eval()
    d_out = o_proj(model, SEARCH).out_features
    tune, _, _ = get_splits()
    tune_set = set(np.asarray(tune).tolist())
    rows = eval_rows()
    tune_locals = {e: np.array([i for i, j in enumerate(rows[e]) if j in tune_set]) for e in EVALS}
    top1 = build_deltas(a, d_out, dev, tune_locals)
    saved = dict(np.load(a.out)) if os.path.exists(a.out) else {}
    info = {}
    t0 = time.time()
    for e in EVALS:
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0]
        r, tl = rows[e], tune_locals[e]
        rms_out = {}
        for l in LAYERS:
            ms = []
            h = o_proj(model, l).register_forward_hook(lambda m, i, o: ms.append(o.float().pow(2).mean(-1).cpu()))
            try:
                with torch.no_grad():
                    for j in tl[:64]:
                        model(torch.as_tensor(x[r[j]][1:-1][None], device=dev))
            finally:
                h.remove()
            rms_out[l] = float(torch.cat(ms).flatten().median().sqrt())
        D = {l: np.load(os.path.join(a.shard_root, f"D_{e}_L{l}.npy"), mmap_mode="r") for l in LAYERS}
        info[e] = {"rms_out": rms_out, "fire_0.7": float((top1[e][:, PREFIX - 2:] >= 0.7).float().mean())}
        for c in a.cs:
            for tau in TAUS:
                key = f"{e}__gm5_c{c}_tau{tau}"
                if key in saved:
                    continue
                arr = np.full((N_EVAL, Q - 1), np.nan, np.float32)
                for j, ri in enumerate(r[:a.max_rows]):
                    gate = (top1[e][j] >= tau).float()[:, None] if tau > 0 else 1.0
                    dl = {l: -c * rms_out[l] * torch.from_numpy(np.asarray(D[l][j])).float() * gate for l in LAYERS}
                    arr[ri] = score(model, x[ri], dl, dev)
                saved[key] = arr
                np.savez(a.out, **saved)
                print(f"8B GM5 {e} c={c} tau={tau} done ({time.time() - t0:.0f}s)", flush=True)
        json.dump(info, open(os.path.join(OUT_DIR, "gm5_merge_info.json"), "w"), indent=1)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", flush=True)


def report(path):
    tune, test, clean = get_splits()
    base = np.load(os.path.join(OUT_DIR, "base_anchor_lps.npz"))
    gm = dict(np.load(path))
    z = {}
    for fn in sorted(os.listdir(OUT_DIR)):
        if fn.startswith("rag") and fn.endswith("_lps.npz"):
            z.update(dict(np.load(os.path.join(OUT_DIR, fn))))
    bn = base["news2026_val__base"]
    sel = {}
    for tau in TAUS:
        tn = {c: float(wnll(gm[f"news2026_val__gm5_c{c}_tau{tau}"], tune).mean()) for c in CS}
        sel[tau] = min(tn, key=tn.get)
        print(f"tau={tau} tune NLL by c:", {c: round(v, 4) for c, v in tn.items()},
              "base", round(float(wnll(bn, tune).mean()), 4))
    res = {"selected_c": {str(t): c for t, c in sel.items()}}
    for e in EVALS:
        b = base[f"{e}__base"]
        docs = [z[f"{e}__doc{d}"] for d in range(16)]
        g0, g7 = gm[f"{e}__gm5_c{sel[0.0]}_tau0.0"], gm[f"{e}__gm5_c{sel[0.7]}_tau0.7"]
        ladder = [gm[f"{e}__gm5_c{c}_tau0.0"] for c in CS]
        arms = {
            "base": b,
            "gm5": g0,
            "gm5_tau0.7": g7,
            "base_gm5": fixed_share_logprobs([b, g0], 0.01, group_prior(0, 1, 0.5, 0.0, 0.5)),
            "mors_docs16": fixed_share_logprobs([b] + docs, 0.01, group_prior(16, 0, 0.5, 0.5, 0.0)),
            "mors_docs16_gm5": fixed_share_logprobs([b] + docs + [g0], 0.01,
                                                    group_prior(16, 1, 1 / 3, 1 / 3, 1 / 3)),
            "mors_docs16_gm5_gated": fixed_share_logprobs([b] + docs + [g7], 0.01,
                                                          group_prior(16, 1, 1 / 3, 1 / 3, 1 / 3)),
            "mors_docs16_gm5_ladder": fixed_share_logprobs([b] + docs + ladder, 0.01,
                                                           group_prior(16, len(CS), 1 / 3, 1 / 3, 1 / 3)),
        }
        res[e] = {}
        for name, lp in arms.items():
            r = {"nll": float(wnll(lp, test).mean())}
            if name != "base":
                r.update(paired_ci(wnll(lp, test), wnll(b, test)))
            if e == "news2026_val":
                r["clean_nll"] = float(wnll(lp, clean).mean())
            res[e][name] = r
        print(e, {k: round(v["nll"], 4) for k, v in res[e].items()})
        if e == "news2026_val":
            print("  clean", {k: round(v["clean_nll"], 4) for k, v in res[e].items()})
    json.dump(res, open(os.path.join(OUT_DIR, "gm5_report.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["shard", "merge", "report"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=4)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--chunk_windows", type=int, default=1024)
    p.add_argument("--shard_root", default="/tmp/gm8b5")
    p.add_argument("--out", default=os.path.join(OUT_DIR, "gm5_lps.npz"))
    p.add_argument("--cs", type=float, nargs="+", default=list(CS))
    p.add_argument("--max_rows", type=int, default=N_EVAL)
    p.add_argument("--limit_windows", type=int, default=0)
    a = p.parse_args()
    {"shard": shard_main, "merge": merge_main, "report": lambda x: report(x.out)}[a.mode](a)
