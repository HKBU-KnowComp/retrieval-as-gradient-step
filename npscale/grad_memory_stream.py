"""Exact streaming & sharded single-target Gradient Memory for large stores (e.g. 100M tokens on 2B models).

Splits the store across N shards (run in parallel on separate GPUs). Each shard streams through its
windows in small sub-chunks (~2M tokens) and maintains the exact running top-k (ip, int8 val, scale)
for every evaluation query, writing compact per-eval numpy arrays to a shard directory. A final
``--mode merge`` pass combines all shards into the exact global top-k and runs the standard
evaluation sweep, producing outputs identical to ``npscale.grad_memory_multi``.

Shard pass (run once per shard in parallel):
    python -m npscale.grad_memory_stream --mode shard --run qwen3_1.7B_base --store wiki100M \
        --target 9o --store_tokens 1e8 --key_norm cos --bs 8 --eval_bs 8 \
        --evals wikipedia_val fineweb_val --shard 0 --n_shards 3 --shard_dir /tmp/gm_s0

Merge pass:
    python -m npscale.grad_memory_stream --mode merge --run qwen3_1.7B_base --store wiki100M \
        --target 9o --store_tokens 1e8 --key_norm cos --eval_bs 8 \
        --evals wikipedia_val fineweb_val --shard_dirs /tmp/gm_s0 /tmp/gm_s1 /tmp/gm_s2 \
        --out runs/qwen3_1.7B_base/grad_memory_wiki100M_9o.npz
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from .grad_memory import LOSS_SCALE, module_of
from .grad_memory_multi import lps, plain_io
from .knnlm import l2_topk
from .realtext import RT, _autocast, load_corpus, load_rt_model, random_projection
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, store_windows


class StreamTarget:
    """Lightweight target descriptor with projection P, mean abar, and running G (no full-store buffers)."""

    def __init__(self, model, name, dim, key_norm, dev, seed=0):
        m = re.fullmatch(r"(\d+)(o|down)", name)
        self.name, self.mod = name, module_of(model, int(m[1]), m[2])
        self.d_in, self.d_out = self.mod.in_features, self.mod.out_features
        self.key_norm = key_norm
        self.P = random_projection(self.d_in, dim, seed).to(dev).half()
        self.G = torch.zeros(self.d_out, self.d_in, device=dev)
        self.abar = None

    def key(self, a):
        k = a.float() - self.abar
        if self.key_norm == "cos":
            k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return k.half() @ self.P


@torch.no_grad()
def compute_abar(model, target, windows, abar_bs=4, dev="cuda"):
    """Exact same abar as grad_memory_multi (mean input activation on first abar_bs store windows)."""
    cap = {}
    h = target.mod.register_forward_hook(lambda m, i, o: cap.__setitem__("a", i[0].detach()))
    try:
        xb = torch.as_tensor(windows[:abar_bs], device=dev)
        with _autocast(dev):
            model(xb[:, :-1])
        return cap["a"].float().reshape(-1, target.d_in).mean(0).to(dev)
    finally:
        h.remove()


@torch.no_grad()
def update_topk_from_chunk(Q_evals, best_ip, best_vals, best_vscale, ckeys, cvals, cvscale, k, dev, qchunk=4096):
    """Exact streaming top-k merge of one store sub-chunk into the per-eval running top-k buffers."""
    keys_gpu = ckeys.to(dev)
    knorm = torch.zeros(len(keys_gpu), device=dev)
    d_out = cvals.shape[1]
    for e, Q in Q_evals.items():
        bip, bvals, bvs = best_ip[e], best_vals[e], best_vscale[e]
        for c in range(0, len(Q), qchunk):
            c1 = min(len(Q), c + qchunk)
            q = Q[c:c1].to(dev)
            _, idx = l2_topk(q, keys_gpu, knorm, k)
            ip = torch.einsum("qd,qkd->qk", q.float(), keys_gpu[idx].float()).cpu()
            idx_cpu = idx.cpu()
            cur_ip = bip[c:c1]
            cip = torch.cat([cur_ip, ip], dim=1)
            top_ip, order = cip.topk(k, dim=1, largest=True)
            changed = (order >= k).any(dim=1)
            if changed.any():
                rows = changed.nonzero(as_tuple=False).squeeze(1)
                grows = rows + c
                ord_r = order[rows]
                old_v = bvals[grows]
                old_s = bvs[grows]
                is_new = ord_r >= k
                old_idx = ord_r.clamp(max=k - 1)
                new_v = old_v.gather(1, old_idx.unsqueeze(-1).expand(-1, -1, d_out))
                new_s = old_s.gather(1, old_idx)
                ri, ki = is_new.nonzero(as_tuple=True)
                src_tok = idx_cpu[rows[ri], ord_r[ri, ki] - k]
                new_v[ri, ki] = cvals[src_tok]
                new_s[ri, ki] = cvscale[src_tok]
                bip[grows] = top_ip[rows]
                bvals[grows] = new_v
                bvs[grows] = new_s
    del keys_gpu, knorm


def run_shard(a):
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    target = StreamTarget(model, a.target, a.dim, a.key_norm, dev)

    windows = store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), a.store_tokens)
    target.abar = compute_abar(model, target, windows, abar_bs=a.abar_bs, dev=dev)

    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    Q_evals = {}
    for e, x in evals.items():
        ain, _ = plain_io(model, [target], x, bs=a.eval_bs, dev=dev)
        a_flat = ain[target.name].reshape(-1, target.d_in)
        qs = [target.key(a_flat[c:c + 4096].to(dev)).cpu() for c in range(0, len(a_flat), 4096)]
        Q_evals[e] = torch.cat(qs)
        del ain, a_flat

    W = len(windows)
    lo_w = a.shard * W // a.n_shards
    hi_w = (a.shard + 1) * W // a.n_shards
    shard_w = windows[lo_w:hi_w]
    per = shard_w.shape[1] - 1
    n_tok = len(shard_w) * per
    print(f"shard {a.shard}/{a.n_shards}: windows [{lo_w}, {hi_w}) = {n_tok:,} tokens", flush=True)

    best_ip = {e: torch.full((len(Q), a.k), -1e30, dtype=torch.float32) for e, Q in Q_evals.items()}
    best_vals = {e: torch.zeros((len(Q), a.k, target.d_out), dtype=torch.int8) for e, Q in Q_evals.items()}
    best_vscale = {e: torch.zeros((len(Q), a.k), dtype=torch.float32) for e, Q in Q_evals.items()}

    # Detaching at the single target output skips backward through all earlier layers with zero numerical diff
    cap = {}

    def grab(m, i, o):
        o2 = o.detach().requires_grad_()
        cap["io"] = (i[0].detach(), o2)
        return o2

    hook = target.mod.register_forward_hook(grab)
    t0 = time.time()
    try:
        for cw0 in range(0, len(shard_w), a.chunk_windows):
            cw1 = min(len(shard_w), cw0 + a.chunk_windows)
            sub_w = shard_w[cw0:cw1]
            m_tok = len(sub_w) * per
            ckeys = torch.empty(m_tok, a.dim, dtype=torch.float16)
            cvals = torch.empty(m_tok, target.d_out, dtype=torch.int8)
            cvscale = torch.empty(m_tok, dtype=torch.float32)
            for s in range(0, len(sub_w), a.bs):
                xb = torch.as_tensor(sub_w[s:s + a.bs], device=dev)
                for scale in (LOSS_SCALE, 16.0, 1.0, 1 / 16):
                    cap.clear()
                    with _autocast(dev):
                        lg = model(xb[:, :-1])
                    loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), reduction="sum")
                    (loss * scale).backward()
                    b = cap["io"][1].grad.float().reshape(-1, target.d_out) / scale
                    if torch.isfinite(b).all():
                        break
                    print(f"non-finite gradient at shard {a.shard} w {cw0 + s} scale {scale}", flush=True)
                a_in = cap["io"][0].float().reshape(-1, target.d_in)
                b = torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
                target.G += b.T @ a_in
                p0 = s * per
                p1 = p0 + len(a_in)
                ckeys[p0:p1] = target.key(a_in).cpu()
                sc = b.abs().amax(1).clamp(min=1e-30)
                cvals[p0:p1] = torch.round(b / sc[:, None] * 127).to(torch.int8).cpu()
                cvscale[p0:p1] = (sc / 127).cpu()
                del lg, loss, b, a_in
                cap.clear()
            torch.cuda.empty_cache()
            t_m = time.time()
            update_topk_from_chunk(Q_evals, best_ip, best_vals, best_vscale, ckeys, cvals, cvscale, a.k, dev)
            del ckeys, cvals, cvscale
            torch.cuda.empty_cache()
            done_tok = cw1 * per
            el = time.time() - t0
            print(f"shard {a.shard}: {done_tok:,}/{n_tok:,} tok ({100*done_tok/n_tok:.1f}%) "
                  f"{el:.0f}s ({done_tok/el:.0f} tok/s, merge {time.time()-t_m:.1f}s)", flush=True)
    finally:
        hook.remove()

    os.makedirs(a.shard_dir, exist_ok=True)
    torch.save({
        "G": target.G.cpu(),
        "abar": target.abar.cpu(),
        "build_s": time.time() - t0,
        "n_tokens": n_tok,
        "config": vars(a),
    }, os.path.join(a.shard_dir, "meta.pt"))
    for e in a.evals:
        np.save(os.path.join(a.shard_dir, f"{e}_ip.npy"), best_ip[e].numpy())
        np.save(os.path.join(a.shard_dir, f"{e}_vals.npy"), best_vals[e].numpy())
        np.save(os.path.join(a.shard_dir, f"{e}_vscale.npy"), best_vscale[e].numpy())
    print(f"shard {a.shard} saved to {a.shard_dir} in {time.time() - t0:.0f}s", flush=True)


def run_merge(a):
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    target = StreamTarget(model, a.target, a.dim, a.key_norm, dev)

    metas = [torch.load(os.path.join(d, "meta.pt"), map_location="cpu", weights_only=False) for d in a.shard_dirs]
    target.abar = metas[0]["abar"].to(dev)
    for m in metas[1:]:
        assert torch.allclose(metas[0]["abar"], m["abar"], atol=1e-5), "abar mismatch across shards!"
    target.G = sum(m["G"] for m in metas).to(dev)
    build_s = sum(m["build_s"] for m in metas)
    n_tokens = sum(m["n_tokens"] for m in metas)

    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    tune = torch.as_tensor(np.sort(np.random.default_rng(0).permutation(a.n)[:a.n // 2]))
    info = {
        "config": vars(a),
        "build_s": build_s,
        "n_tokens": int(n_tokens),
        "G_over_W_fro": {target.name: float(target.G.norm() / target.mod.weight.norm())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({target.name: {"G": target.G.cpu(), "abar": target.abar.cpu()}}, a.out.replace(".npz", "_G.pt"))
    print(json.dumps(info), flush=True)

    ios = {e: plain_io(model, [target], x, bs=a.eval_bs, dev=dev) for e, x in evals.items()}
    rms_out = {e: {target.name: float(ios[e][1][target.name][tune].median().sqrt())} for e in evals}
    del ios

    mem = {e: {} for e in evals}
    t1 = time.time()
    n_sh = len(a.shard_dirs)
    for e in evals:
        ips = [torch.from_numpy(np.load(os.path.join(d, f"{e}_ip.npy"))) for d in a.shard_dirs]
        v_mmaps = [np.load(os.path.join(d, f"{e}_vals.npy"), mmap_mode="r") for d in a.shard_dirs]
        s_arrs = [np.load(os.path.join(d, f"{e}_vscale.npy")) for d in a.shard_dirs]
        all_ip = torch.cat(ips, dim=1)  # (N, n_sh * k)
        top_ip, order = all_ip.topk(a.k, dim=1, largest=True)
        src_sh = (order // a.k).numpy()
        src_pos = (order % a.k).numpy()

        N = len(top_ip)
        T_len = a.Q - 1
        out = {v: torch.empty(N, target.d_out, dtype=torch.float16) for v in ["lin"] + [f"soft{T_}" for T_ in a.temps]}
        scale = top_ip[:2048, 0].median().clamp(min=1e-3).to(dev)
        chunk = 2048
        for c in range(0, N, chunk):
            c1 = min(N, c + chunk)
            B = c1 - c
            v_int8 = np.empty((B, a.k, target.d_out), dtype=np.int8)
            vs = np.empty((B, a.k), dtype=np.float32)
            sh_b = src_sh[c:c1]
            pos_b = src_pos[c:c1]
            for si in range(n_sh):
                mask = sh_b == si
                if mask.any():
                    ri, ki = np.nonzero(mask)
                    v_int8[ri, ki] = v_mmaps[si][ri + c, pos_b[ri, ki]]
                    vs[ri, ki] = s_arrs[si][ri + c, pos_b[ri, ki]]
            v = torch.from_numpy(v_int8).to(dev, non_blocking=True).float()
            v *= torch.from_numpy(vs).to(dev, non_blocking=True)[..., None]
            ip = top_ip[c:c1].to(dev)
            out["lin"][c:c1] = torch.einsum("ck,ckd->cd", ip / scale, v).cpu().half()
            for T_ in a.temps:
                w = F.softmax(ip / (T_ * scale), -1)
                out[f"soft{T_}"][c:c1] = torch.einsum("ck,ckd->cd", w, v).cpu().half()
        res = {}
        for name, D in out.items():
            D = D.view(a.n, T_len, -1)
            rms = D[tune].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
            res[name] = (D.float() / rms).half()
        mem[e][target.name] = res
        print(f"merged {e} in {time.time() - t1:.0f}s", flush=True)

    saved = {}
    zero = lambda s, i: torch.zeros((), device=dev)
    for e, x in evals.items():
        t2 = time.time()
        saved[f"{e}__plain"] = lps(model, x, a.prefix, [(target, zero)], bs=a.eval_bs, dev=dev)
        plain = -np.nanmean(saved[f"{e}__plain"].astype(np.float32))
        ain = plain_io(model, [target], x[tune[:64].numpy()], bs=a.eval_bs, dev=dev)[0][target.name].to(dev).float()
        Gt = target.G.T.contiguous()
        r = float((ain @ Gt).pow(2).mean(-1).median().sqrt())
        dense_G = (Gt / r).contiguous()
        del ain
        best = {}
        for v in ["dense", "lin"] + [f"soft{T_}" for T_ in a.temps]:
            for c in a.cs:
                ro = rms_out[e][target.name]
                if v == "dense":
                    f = lambda s, i, G=dense_G, ro=ro, c=c: -c * ro * (i.float() @ G)
                else:
                    f = lambda s, i, D=mem[e][target.name][v], ro=ro, c=c: \
                        -c * ro * D[s:s + len(i)].to(dev, non_blocking=True).float()
                lp = lps(model, x, a.prefix, [(target, f)], bs=a.eval_bs, dev=dev)
                key = f"{target.name}:{v}_c{c}"
                saved[f"{e}__{a.store}__{key}"] = lp
                best[key] = float(-np.nanmean(lp.astype(np.float32)) - plain)
        top = sorted(best.items(), key=lambda kv: kv[1])[:6]
        print(e, f"plain {plain:.4f}", json.dumps({k: round(v, 4) for k, v in top}), f"{time.time() - t2:.0f}s", flush=True)
        info[e] = {"best": best, "rms_out": rms_out[e]}
        np.savez(a.out, **saved)
        json.dump(info, open(a.out.replace(".npz", ".json"), "w"), indent=1)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["shard", "merge"], required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--store", choices=list(STORE_PATHS), default="wiki100M")
    p.add_argument("--evals", nargs="+", choices=list(EVAL_FILES), default=["wikipedia_val", "fineweb_val"])
    p.add_argument("--target", default="9o")
    p.add_argument("--store_tokens", type=float, default=1e8)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--key_norm", choices=["center", "cos"], default="cos")
    p.add_argument("--temps", type=float, nargs="+", default=[0.3])
    p.add_argument("--cs", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5])
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--eval_bs", type=int, default=8)
    p.add_argument("--abar_bs", type=int, default=4)
    p.add_argument("--chunk_windows", type=int, default=4096)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=3)
    p.add_argument("--shard_dir", default=None)
    p.add_argument("--shard_dirs", nargs="+", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.mode == "shard":
        assert a.shard_dir, "--shard_dir required in shard mode"
        run_shard(a)
    else:
        assert a.shard_dirs and a.out, "--shard_dirs and --out required in merge mode"
        run_merge(a)


if __name__ == "__main__":
    main()
