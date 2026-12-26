"""Single-layer 1-bit gradient memory on Qwen3-8B-Base (20M News-2026 store) and MoRS with the 8B passages.

shard  fp16 8B on one GPU builds 1/n of the store (cosine keys, 1-bit sign values with a per-token
       mean-|b| scale) and keeps the exact running top-k for every evaluation query.
merge  exact fp32 8B on two GPUs (as in qwen8b_anchor / qwen8b_rag: leading column dropped, scored
       positions 64..256) merges the shards, scores GM at several (c, tau), and mixes the best arm with
       the base model and the 16 retrieved passages from qwen8b_rag.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.qwen8b_gm shard --shard 0 --n_shards 4
    NPSCALE_TOKENIZER=qwen3 NPSCALE_NO_AMP=1 python -m npscale.qwen8b_gm merge --n_shards 4
    python -m npscale.qwen8b_gm report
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
from .realtext import RT, load_corpus, load_rt_model, random_projection
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, paired_ci, store_windows

OUT_DIR = os.path.join("runs", "qwen3_8B_fp32")
SHARD_ROOT = os.path.join(OUT_DIR, "gm_shards")
EVALS = ("news2026_val", "fineweb_val", "code_val")
N_EVAL, Q, PREFIX, K, DIM, LAYER, TEMP = 512, 257, 64, 64, 256, 12, 0.3
CS = (0.05, 0.1, 0.2, 0.3)
TAUS = (0.0, 0.7)


def get_splits():
    from .cheap_pilot import get_splits as gs
    return gs()


def eval_rows():
    """News: all 512 windows (tune half selects c and tau). FineWeb / Code: test half + 32 tune windows."""
    tune, test, _ = get_splits()
    tune, test = np.asarray(tune), np.asarray(test)
    return {e: np.arange(N_EVAL) if e == "news2026_val" else np.sort(np.concatenate([test, tune[:32]]))
            for e in EVALS}


def o_proj(model):
    return model.hf.model.layers[LAYER].self_attn.o_proj


class Keyer:
    def __init__(self, d_in, dev):
        self.P = random_projection(d_in, DIM, 0).to(dev)
        self.abar = None

    def __call__(self, a):
        k = torch.nan_to_num(a.float(), nan=0.0, posinf=0.0, neginf=0.0) - self.abar
        k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        k = k @ self.P
        return (k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)).half()


@torch.no_grad()
def capture_inputs(model, seqs, bs, dev):
    mod, cap, out = o_proj(model), {}, []
    h = mod.register_forward_hook(lambda m, i, o: cap.__setitem__("a", i[0].detach()))
    try:
        for s in range(0, len(seqs), bs):
            model(torch.as_tensor(seqs[s:s + bs], device=dev))
            out.append(cap.pop("a"))
    finally:
        h.remove()
    return out


@torch.no_grad()
def merge_topk(Q, best_ip, best_vals, best_sc, ckeys, cvals, csc, dev, qchunk=4096):
    keys = ckeys.to(dev)
    knorm = torch.zeros(len(keys), device=dev)
    for c in range(0, len(Q), qchunk):
        c1 = min(len(Q), c + qchunk)
        q = Q[c:c1].to(dev)
        _, idx = l2_topk(q, keys, knorm, K)
        ip = torch.einsum("qd,qkd->qk", q.float(), keys[idx].float()).cpu()
        idx = idx.cpu()
        top, order = torch.cat([best_ip[c:c1], ip], 1).topk(K, dim=1)
        changed = (order >= K).any(1)
        if not changed.any():
            continue
        rows = changed.nonzero(as_tuple=False).squeeze(1)
        g = rows + c
        o = order[rows]
        new_v = best_vals[g].gather(1, o.clamp(max=K - 1)[..., None].expand(-1, -1, best_vals.shape[2]))
        new_s = best_sc[g].gather(1, o.clamp(max=K - 1))
        ri, ki = (o >= K).nonzero(as_tuple=True)
        src = idx[rows[ri], o[ri, ki] - K]
        new_v[ri, ki] = cvals[src]
        new_s[ri, ki] = csc[src]
        best_ip[g], best_vals[g], best_sc[g] = top[rows], new_v, new_s
    del keys, knorm


def shard_main(a):
    from .hf import load_hf
    dev = "cuda"
    model = load_hf("Qwen/Qwen3-8B-Base", dev, torch.float16).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    mod = o_proj(model)
    keyer = Keyer(mod.in_features, dev)
    windows = store_windows(load_corpus(os.path.join(RT, STORE_PATHS["news2026_20M"])), 2e7)
    a0 = capture_inputs(model, windows[:4, :-1], 4, dev)[0]
    keyer.abar = a0.float().reshape(-1, mod.in_features).mean(0)

    rows = eval_rows()
    Qs = {}
    for e in EVALS:
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0][rows[e]]
        acts = capture_inputs(model, x[:, 1:-1], 8, dev)
        Qs[e] = torch.cat([keyer(t.reshape(-1, mod.in_features)).cpu() for t in acts])
    nb = mod.out_features // 8
    best_ip = {e: torch.full((len(q), K), -1e30) for e, q in Qs.items()}
    best_vals = {e: torch.zeros((len(q), K, nb), dtype=torch.uint8) for e, q in Qs.items()}
    best_sc = {e: torch.zeros((len(q), K)) for e, q in Qs.items()}

    W = len(windows)
    sw = windows[a.shard * W // a.n_shards:(a.shard + 1) * W // a.n_shards]
    per = sw.shape[1] - 1
    print(f"shard {a.shard}/{a.n_shards}: {len(sw) * per:,} tokens", flush=True)
    cap = {}

    def grab(m, i, o):
        o2 = o.detach().requires_grad_()
        cap["io"] = (i[0].detach(), o2)
        return o2

    hook = mod.register_forward_hook(grab)
    t0, bad = time.time(), 0
    try:
        for cw in range(0, len(sw), a.chunk_windows):
            sub = sw[cw:cw + a.chunk_windows]
            m = len(sub) * per
            ck = torch.empty(m, DIM, dtype=torch.float16)
            cv = torch.empty(m, nb, dtype=torch.uint8)
            cs = torch.empty(m)
            for s in range(0, len(sub), a.bs):
                xb = torch.as_tensor(sub[s:s + a.bs], device=dev)
                for scale in (LOSS_SCALE, 16.0, 1.0, 1 / 16):
                    cap.clear()
                    with torch.enable_grad():
                        lg = model(xb[:, :-1])
                        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1),
                                               reduction="sum")
                        (loss * scale).backward()
                    b = cap["io"][1].grad.float().reshape(-1, mod.out_features) / scale
                    if torch.isfinite(b).all():
                        break
                ai = cap["io"][0].float().reshape(-1, mod.in_features)
                ok = torch.isfinite(b).all(1) & torch.isfinite(ai).all(1)
                bad += int((~ok).sum())
                b = torch.where(ok[:, None], b, torch.zeros_like(b))
                k_ = keyer(torch.where(ok[:, None], ai, keyer.abar[None]))
                p0 = s * per
                ck[p0:p0 + len(b)] = k_.cpu()
                cv[p0:p0 + len(b)] = torch.from_numpy(np.packbits((b > 0).cpu().numpy(), axis=1))
                cs[p0:p0 + len(b)] = b.abs().mean(1).cpu()
                del lg, loss, b, ai
                cap.clear()
            torch.cuda.empty_cache()
            for e in EVALS:
                merge_topk(Qs[e], best_ip[e], best_vals[e], best_sc[e], ck, cv, cs, dev)
            done = (cw + len(sub)) * per
            el = time.time() - t0
            print(f"shard {a.shard}: {done:,}/{len(sw) * per:,} tok {el:.0f}s ({done / el:.0f} tok/s) "
                  f"non-finite {bad}", flush=True)
    finally:
        hook.remove()
    d = os.path.join(a.shard_root, f"s{a.shard}")
    os.makedirs(d, exist_ok=True)
    for e in EVALS:
        np.save(os.path.join(d, f"{e}_ip.npy"), best_ip[e].numpy())
        np.save(os.path.join(d, f"{e}_vals.npy"), best_vals[e].numpy())
        np.save(os.path.join(d, f"{e}_sc.npy"), best_sc[e].numpy())
    json.dump({"build_s": time.time() - t0, "n_tokens": len(sw) * per, "non_finite": bad},
              open(os.path.join(d, "meta.json"), "w"))
    print(f"shard {a.shard} saved in {time.time() - t0:.0f}s", flush=True)


def deltas(e, n_rows, n_shards, d_out, tune_local, dev, root):
    dirs = [os.path.join(root, f"s{i}") for i in range(n_shards)]
    ip = torch.cat([torch.from_numpy(np.load(os.path.join(d, f"{e}_ip.npy"))) for d in dirs], 1)
    vals = [np.load(os.path.join(d, f"{e}_vals.npy"), mmap_mode="r") for d in dirs]
    scs = [np.load(os.path.join(d, f"{e}_sc.npy")) for d in dirs]
    top, order = ip.topk(K, dim=1)
    sh, pos = (order // K).numpy(), (order % K).numpy()
    scale = top[:2048, 0].median().clamp(min=1e-3)
    lut = torch.from_numpy(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float32) * 2 - 1).to(dev)
    D = torch.empty(len(top), d_out, dtype=torch.float16)
    for c in range(0, len(top), 2048):
        c1 = min(len(top), c + 2048)
        v8 = np.empty((c1 - c, K, d_out // 8), np.uint8)
        sc = np.empty((c1 - c, K), np.float32)
        for si in range(n_shards):
            ri, ki = np.nonzero(sh[c:c1] == si)
            if len(ri):
                v8[ri, ki] = vals[si][ri + c, pos[c:c1][ri, ki]]
                sc[ri, ki] = scs[si][ri + c, pos[c:c1][ri, ki]]
        v = lut[torch.from_numpy(v8).to(dev).long()].reshape(c1 - c, K, d_out)
        v = v * torch.from_numpy(sc).to(dev)[..., None]
        w = F.softmax(top[c:c1].to(dev) / (TEMP * scale), -1)
        D[c:c1] = torch.einsum("ck,ckd->cd", w, v).half().cpu()
    T = Q - 2
    D = D.view(n_rows, T, d_out)
    rms = D[tune_local].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
    return (D.float() / rms).half(), top[:, 0].view(n_rows, T)


@torch.no_grad()
def score(model, window, delta, dev):
    seq = torch.as_tensor(window[1:][None], device=dev)
    mod = o_proj(model)
    h = None
    if delta is not None:
        h = mod.register_forward_hook(lambda m, i, o: o + delta.to(o.device, o.dtype)[None])
    try:
        lg = model(seq[:, :-1])
    finally:
        if h is not None:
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
    mod = o_proj(model)
    tune, test, _ = get_splits()
    tune_set = set(np.asarray(tune).tolist())
    rows = eval_rows()
    out_path = a.out
    saved = dict(np.load(out_path)) if os.path.exists(out_path) else {}
    info = {}
    t0 = time.time()
    for e in EVALS:
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), N_EVAL, Q)[0]
        r = rows[e]
        tl = np.array([i for i, j in enumerate(r) if j in tune_set])
        D, top1 = deltas(e, len(r), a.n_shards, mod.out_features, tl, dev, a.shard_root)
        ms = []
        h = mod.register_forward_hook(lambda m, i, o: ms.append(o.float().pow(2).mean(-1).cpu()))
        try:
            for j in tl[:64]:
                with torch.no_grad():
                    model(torch.as_tensor(x[r[j]][1:-1][None], device=dev))
        finally:
            h.remove()
        rms_out = float(torch.cat(ms).flatten().median().sqrt())
        info[e] = {"rms_out": rms_out, "fire_0.7": float((top1[:, PREFIX - 2:] >= 0.7).float().mean())}
        for c in a.cs:
            for tau in TAUS:
                key = f"{e}__gm_c{c}_tau{tau}"
                if key in saved:
                    continue
                arr = np.full((N_EVAL, Q - 1), np.nan, np.float32)
                for j, ri in enumerate(r[:a.max_rows]):
                    gate = (top1[j] >= tau).float()[:, None] if tau > 0 else 1.0
                    arr[ri] = score(model, x[ri], -c * rms_out * D[j].float() * gate, dev)
                saved[key] = arr
                np.savez(out_path, **saved)
                print(f"8B GM {e} c={c} tau={tau} done ({time.time() - t0:.0f}s)", flush=True)
        if f"{e}__plain_check" not in saved:
            arr = np.full((N_EVAL, Q - 1), np.nan, np.float32)
            for ri in r[:16]:
                arr[ri] = score(model, x[ri], None, dev)
            saved[f"{e}__plain_check"] = arr
            np.savez(out_path, **saved)
        json.dump(info, open(os.path.join(OUT_DIR, "gm_merge_info.json"), "w"), indent=1)
    print(f"wrote {out_path} in {time.time() - t0:.0f}s", flush=True)


def report():
    tune, test, clean = get_splits()
    base = np.load(os.path.join(OUT_DIR, "base_anchor_lps.npz"))
    gm = dict(np.load(os.path.join(OUT_DIR, "gm_lps.npz")))
    z = {}
    for fn in sorted(os.listdir(OUT_DIR)):
        if fn.startswith("rag") and fn.endswith("_lps.npz"):
            z.update(dict(np.load(os.path.join(OUT_DIR, fn))))
    bn = base["news2026_val__base"]
    sel = {}
    for tau in TAUS:
        tune_nll = {c: float(wnll(gm[f"news2026_val__gm_c{c}_tau{tau}"], tune).mean()) for c in CS}
        sel[tau] = min(tune_nll, key=tune_nll.get)
        print(f"tau={tau} tune NLL by c:", {c: round(v, 4) for c, v in tune_nll.items()},
              "base", round(float(wnll(bn, tune).mean()), 4))
    res = {"selected_c": {str(t): c for t, c in sel.items()}}
    for e in EVALS:
        b = base[f"{e}__base"]
        g0, g7 = gm[f"{e}__gm_c{sel[0.0]}_tau0.0"], gm[f"{e}__gm_c{sel[0.7]}_tau0.7"]
        docs = [z[f"{e}__doc{d}"] for d in range(16)]
        arms = {
            "base": b,
            "gm_l12": g0,
            "gm_l12_tau0.7": g7,
            "base_gm": fixed_share_logprobs([b, g0], 0.01, group_prior(0, 1, 0.5, 0.0, 0.5)),
            "mors_docs16": fixed_share_logprobs([b] + docs, 0.01, group_prior(16, 0, 0.5, 0.5, 0.0)),
            "mors_docs16_gm": fixed_share_logprobs([b] + docs + [g0], 0.01, group_prior(16, 1, 1 / 3, 1 / 3, 1 / 3)),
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
    json.dump(res, open(os.path.join(OUT_DIR, "gm_report.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["shard", "merge", "report"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=4)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--chunk_windows", type=int, default=1024)
    p.add_argument("--shard_root", default=SHARD_ROOT)
    p.add_argument("--out", default=os.path.join(OUT_DIR, "gm_lps.npz"))
    p.add_argument("--cs", type=float, nargs="+", default=list(CS))
    p.add_argument("--max_rows", type=int, default=N_EVAL)
    a = p.parse_args()
    {"shard": shard_main, "merge": merge_main, "report": lambda _: report()}[a.mode](a)
