"""Gradient memory at several layers at once (see npscale.grad_memory for one layer).

Targets are linear maps named LAYER + KIND, e.g. ``9o`` (layer 9 attention o_proj) or ``2down`` (layer 2
MLP down_proj). One backward pass over the store gives every target's values b_i = dL/d out_i exactly
(the gradient enters at the token embeddings, so no target cuts another's path). Values are stored as
int8 with a per-token absmax scale (``--val_dtype int8``, half the bytes of fp16). Keys are the
inputs minus their mean (``--key_norm center``) or additionally scaled to unit norm (``cos``), which
removes the dominance of outlier channels in early layers, then randomly projected to ``--dim``.

Retrieval for every target uses the plain model's inputs at that target (later targets do not see
the earlier targets' memory), so all retrievals are computed once per evaluation set; the dense
step uses the live inputs and is exactly one joint SGD step on all targets. Each target's delta is
scaled so that its median per-position rms is c times that of the target's output on the tuning half. Variants, per target alone and with all
targets together (``all``): dense, lin, soft_T (as in grad_memory).

    python -m npscale.grad_memory_multi --run qwen3_1.7B_base --targets 2o 9o 16o \
        --out runs/qwen3_1.7B_base/grad_memory_multi_o.npz
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from .grad_memory import LOSS_SCALE, io_dims, module_of
from .knnlm import l2_topk
from .realtext import RT, _autocast, load_corpus, load_rt_model, random_projection
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, store_windows


class Target:
    def __init__(self, model, name, n, dim, key_norm, val_dtype, dev, seed=0):
        m = re.fullmatch(r"(\d+)(o|down)", name)
        self.name, self.mod = name, module_of(model, int(m[1]), m[2])
        d_in, d_out = io_dims(self.mod)
        self.key_norm, self.val_dtype = key_norm, val_dtype
        self.P = random_projection(d_in, dim, seed).to(dev).half()
        self.keys = torch.empty(n, dim, dtype=torch.float16)
        self.vals = torch.empty(n, d_out, dtype=torch.int8 if val_dtype == "int8" else torch.float16)
        self.vscale = torch.empty(n, dtype=torch.float32)
        self.G = torch.zeros(d_out, d_in, device=dev)
        self.abar = None

    def key(self, a):
        k = a.float() - self.abar
        if self.key_norm == "cos":
            k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return k.half() @ self.P

    def put(self, lo, a, b):
        if self.abar is None:
            self.abar = a.mean(0)
        self.G += b.T @ a
        self.keys[lo:lo + len(a)] = self.key(a).cpu()
        if self.val_dtype == "int8":
            s = b.abs().amax(1).clamp(min=1e-30)
            self.vals[lo:lo + len(a)] = torch.round(b / s[:, None] * 127).to(torch.int8).cpu()
            self.vscale[lo:lo + len(a)] = (s / 127).cpu()
        else:
            s = b.pow(2).mean(1).sqrt().clamp(min=1e-30)
            self.vals[lo:lo + len(a)] = (b / s[:, None]).half().cpu()
            self.vscale[lo:lo + len(a)] = s.cpu()

    def values(self, idx):
        """Dequantized values (len(idx), k, d_out) on the GPU for a CPU (len, k) index tensor."""
        v = self.vals[idx].to("cuda", non_blocking=True).float()
        return v * self.vscale[idx].to("cuda")[..., None]

    def release(self):
        self.keys = self.vals = self.vscale = None


def build(model, windows, names, dim, key_norm, val_dtype, bs=4, dev="cuda"):
    per = windows.shape[1] - 1
    n = len(windows) * per
    targets = [Target(model, t, n, dim, key_norm, val_dtype, dev) for t in names]
    cap = {}
    for p_ in model.parameters():
        p_.requires_grad_(False)
    emb = model.wte
    hooks = [emb.register_forward_hook(lambda m, i, o: o.detach().requires_grad_())]

    def grab(t):
        def h(m, i, o):
            o.retain_grad()
            cap[t.name] = (i[0].detach(), o)
        return h

    hooks += [t.mod.register_forward_hook(grab(t)) for t in targets]
    t0 = time.time()
    try:
        for s in range(0, len(windows), bs):
            xb = torch.as_tensor(windows[s:s + bs], device=dev)
            # fp16 backward can overflow on a few batches; redo those with a smaller loss scale
            for scale in (LOSS_SCALE, 16.0, 1.0, 1 / 16):
                cap.clear()
                with _autocast(dev):
                    lg = model(xb[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), reduction="sum")
                (loss * scale).backward()
                bs_ = {}
                ok = True
                for t in targets:
                    d_in, d_out = io_dims(t.mod)
                    grad = cap[t.name][1].grad
                    if grad is None or not torch.isfinite(grad).all():
                        ok = False
                        break
                    bs_[t.name] = (grad.float().reshape(-1, d_out) / scale, d_in)
                if ok and all(torch.isfinite(b).all() for b, _ in bs_.values()):
                    break
                print(f"non-finite gradient at batch {s} with loss scale {scale}", flush=True)
            for t in targets:
                b, d_in = bs_[t.name]
                b = torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
                t.put(s * per, cap[t.name][0].float().reshape(-1, d_in), b)
            del lg, loss
            cap.clear()
            if s % (bs * 1000) == 0:
                print(f"store {(s + len(xb)) * per}/{n} tokens {time.time() - t0:.0f}s", flush=True)
    finally:
        for h in hooks:
            h.remove()
    return targets


class StreamTarget(Target):
    """A target whose store is never materialized (``--stream``): see ``stream_build``."""

    def __init__(self, model, name, dim, key_norm, val_dtype, dev, seed=0):
        m = re.fullmatch(r"(\d+)(o|down)", name)
        self.name, self.mod = name, module_of(model, int(m[1]), m[2])
        d_in, d_out = io_dims(self.mod)
        self.d_out = d_out
        self.key_norm, self.val_dtype = key_norm, val_dtype
        self.P = random_projection(d_in, dim, seed).to(dev).half()
        self.G = torch.zeros(d_out, d_in, device=dev)
        self.abar = None

    def quantized(self, b):
        """Values exactly as ``put``/``values`` would store and return them."""
        if self.val_dtype == "int8":
            s = b.abs().amax(1).clamp(min=1e-30)
            return torch.round(b / s[:, None] * 127).to(torch.int8).float() * (s / 127)[:, None]
        if self.val_dtype == "sign1":
            amp = b.abs().mean(1, keepdim=True)
            return torch.where(b >= 0, amp, -amp)
        s = b.pow(2).mean(1).sqrt().clamp(min=1e-30)
        return (b / s[:, None]).half().float() * s[:, None]


def _store_inputs(model, windows, targets, bs, dev, backward):
    """Yield (lo, {name: inputs}, {name: output grads or None}) per store batch, as in ``build``."""
    per = windows.shape[1] - 1
    cap = {}
    for p_ in model.parameters():
        p_.requires_grad_(False)
    hooks = []
    if backward:
        hooks.append(model.wte.register_forward_hook(lambda m, i, o: o.detach().requires_grad_()))

    def grab(t):
        def h(m, i, o):
            if backward:
                o.retain_grad()
            cap[t.name] = (i[0].detach(), o)
        return h

    hooks += [t.mod.register_forward_hook(grab(t)) for t in targets]
    try:
        for s in range(0, len(windows), bs):
            xb = torch.as_tensor(windows[s:s + bs], device=dev)
            if not backward:
                cap.clear()
                with torch.no_grad(), _autocast(dev):
                    model(xb[:, :-1])
                yield s * per, {t.name: cap[t.name][0].float().reshape(-1, io_dims(t.mod)[0]) for t in targets}, None
                continue
            for scale in (LOSS_SCALE, 16.0, 1.0, 1 / 16):
                cap.clear()
                with _autocast(dev):
                    lg = model(xb[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), reduction="sum")
                (loss * scale).backward()
                bs_, ok = {}, True
                for t in targets:
                    grad = cap[t.name][1].grad
                    if grad is None or not torch.isfinite(grad).all():
                        ok = False
                        break
                    bs_[t.name] = grad.float().reshape(-1, io_dims(t.mod)[1]) / scale
                if ok and all(torch.isfinite(b).all() for b in bs_.values()):
                    break
                print(f"non-finite gradient at batch {s} with loss scale {scale}", flush=True)
            ins = {t.name: cap[t.name][0].float().reshape(-1, io_dims(t.mod)[0]) for t in targets}
            yield s * per, ins, {k: torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0) for k, b in bs_.items()}
            del lg, loss
            cap.clear()
    finally:
        for h in hooks:
            h.remove()


def stream_build(model, windows, targets, eval_ins, k, temps, tune, variants,
                 bs=4, bs2=None, cache=None, dev="cuda", key_chunk=1 << 20, q_chunk=1 << 14, pass1_only=False):
    """Same retrievals as ``build`` + ``retrieve`` without holding the store in memory.

    Pass 1 (forward only) keeps every evaluation query's exact top-k store positions by inner product,
    merging over key chunks. Pass 2 (forward and backward) quantizes each store value exactly as
    ``Target.put`` would and adds it, with its retrieval weight, to the queries that retrieved it.
    ``eval_ins[e][name]`` are the plain inputs (n, T, d_in) at each target. ``bs2`` is pass 2's batch
    (the sums do not depend on it; pass 1's ``bs`` sets the key centering). Pass 1's top-k is saved to
    and reloaded from ``cache``. Returns (mem, timing)."""
    names = [t.name for t in targets]
    evals = list(eval_ins)
    t0 = time.time()
    st = {}
    buf = {t.name: [] for t in targets}

    def flush(t, lo):
        keys = torch.cat(buf[t.name])
        buf[t.name].clear()
        s = st[t.name]
        knorm = torch.zeros(len(keys), device=dev)
        for c in range(0, len(s["q"]), q_chunk):
            q = s["q"][c:c + q_chunk]
            _, idx = l2_topk(q, keys, knorm, min(k, len(keys)))
            ip = torch.einsum("qd,qkd->qk", q.float(), keys[idx].float())
            cip = torch.cat([s["ip"][c:c + q_chunk], ip], 1)
            cidx = torch.cat([s["idx"][c:c + q_chunk], idx + lo], 1)
            top, o = cip.topk(k, dim=1)
            s["ip"][c:c + q_chunk], s["idx"][c:c + q_chunk] = top, cidx.gather(1, o)

    if cache and os.path.exists(cache):
        saved = torch.load(cache)
        for t in targets:
            t.abar = saved[t.name]["abar"].to(dev)
            st[t.name] = {"ip": saved[t.name]["ip"].to(dev), "idx": saved[t.name]["idx"].to(dev)}
        pass1_s = saved["pass1_s"]
        del saved
        print(f"pass 1 loaded from {cache}", flush=True)
    else:
        lo0 = {t.name: 0 for t in targets}
        for lo, ins, _ in _store_inputs(model, windows, targets, bs, dev, backward=False):
            for t in targets:
                a = ins[t.name]
                if t.abar is None:
                    t.abar = a.mean(0)
                    qs = []
                    for e in evals:
                        A = eval_ins[e][t.name].reshape(-1, eval_ins[e][t.name].shape[-1])
                        qs += [t.key(A[c:c + q_chunk].to(dev)) for c in range(0, len(A), q_chunk)]
                    q = torch.cat(qs)
                    st[t.name] = {"q": q, "ip": torch.full((len(q), k), -1e30, device=dev),
                                  "idx": torch.zeros((len(q), k), dtype=torch.int64, device=dev)}
                buf[t.name].append(t.key(a))
                if sum(len(b) for b in buf[t.name]) >= key_chunk:
                    flush(t, lo0[t.name])
                    lo0[t.name] = lo + len(a)
            if lo % (key_chunk * 4) < bs * (windows.shape[1] - 1):
                print(f"pass 1: {lo}/{len(windows) * (windows.shape[1] - 1)} tokens {time.time() - t0:.0f}s", flush=True)
        for t in targets:
            if buf[t.name]:
                flush(t, lo0[t.name])
            del st[t.name]["q"]
        pass1_s = time.time() - t0
        if cache:
            torch.save({**{t.name: {"abar": t.abar.cpu(), "ip": st[t.name]["ip"].cpu(), "idx": st[t.name]["idx"].cpu()}
                           for t in targets}, "pass1_s": pass1_s}, cache)
    torch.cuda.empty_cache()
    if pass1_only:
        return None, {"pass1_s": pass1_s}

    sizes = {e: eval_ins[e][names[0]].shape[0] * eval_ins[e][names[0]].shape[1] for e in evals}
    offs = np.cumsum([0] + [sizes[e] for e in evals])
    vnames = (["lin"] if "lin" in variants else []) + ([f"soft{T_}" for T_ in temps] if "soft" in variants else [])
    inv, acc, hits, knorm = {}, {}, {}, {}
    n_store = len(windows) * (windows.shape[1] - 1)
    for t in targets:
        s = st.pop(t.name)
        hits[t.name] = (s["ip"].cpu(), s["idx"].cpu())
        knorm[t.name] = torch.zeros(n_store, device=dev)
        ws = {v: torch.empty_like(s["ip"]) for v in vnames}
        for i, e in enumerate(evals):
            sl = slice(int(offs[i]), int(offs[i + 1]))
            ip = s["ip"][sl]
            scale = ip[:2048, 0].median().clamp(min=1e-3)
            if "lin" in ws:
                ws["lin"][sl] = ip / scale
            for T_ in temps:
                if f"soft{T_}" in ws:
                    ws[f"soft{T_}"][sl] = F.softmax(ip / (T_ * scale), -1)
        j = s["idx"].reshape(-1)
        order = torch.argsort(j)
        qid = torch.arange(len(s["idx"]), device=dev).repeat_interleave(k)[order]
        inv[t.name] = (j[order], qid, {v: w.reshape(-1)[order] for v, w in ws.items()})
        acc[t.name] = {v: torch.zeros(int(offs[-1]), t.d_out, dtype=torch.float32) for v in vnames}
        del s, ws
    t1 = time.time()
    bs2 = bs2 or bs
    for lo, ins, grads in _store_inputs(model, windows, targets, bs2, dev, backward=True):
        for t in targets:
            a, b = ins[t.name], grads[t.name]
            t.G += b.T @ a
            knorm[t.name][lo:lo + len(a)] = t.key(a).float().norm(dim=-1)
            v = t.quantized(b)
            js, qid, ws = inv[t.name]
            l, r = torch.searchsorted(js, torch.tensor([lo, lo + len(a)], device=dev)).tolist()
            if r == l:
                continue
            # a few store positions (attention sinks) are retrieved by a large share of all queries
            for c0 in range(l, r, 1 << 15):
                c1 = min(r, c0 + (1 << 15))
                vj = v[js[c0:c1] - lo]
                q_cpu = qid[c0:c1].cpu()
                for vn, w in ws.items():
                    acc[t.name][vn].index_add_(0, q_cpu, (vj * w[c0:c1, None]).cpu())
        if lo % (key_chunk * 4) < bs2 * (windows.shape[1] - 1):
            print(f"pass 2: {lo} tokens {time.time() - t1:.0f}s", flush=True)
    pass2_s = time.time() - t1

    mem = {e: {} for e in evals}
    for t in targets:
        ip, idx = hits.pop(t.name)
        kn = knorm.pop(t.name).cpu()
        for i, e in enumerate(evals):
            n, T = eval_ins[e][t.name].shape[:2]
            for vn in vnames:
                D = acc[t.name][vn][int(offs[i]):int(offs[i + 1])].half().view(n, T, -1)
                rms = D[tune].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
                mem[e].setdefault(t.name, {})[vn] = (D.float() / rms).half()
            # projected keys are not unit norm, so the gate uses the exact cosine of the best neighbor
            A = eval_ins[e][t.name].reshape(-1, eval_ins[e][t.name].shape[-1])
            qn = torch.cat([t.key(A[c:c + q_chunk].to(dev)).float().norm(dim=-1).cpu()
                            for c in range(0, len(A), q_chunk)])
            sl = slice(int(offs[i]), int(offs[i + 1]))
            cos = ip[sl] / (qn[:, None] * kn[idx[sl]]).clamp(min=1e-12)
            mem[e][t.name]["top1cos"] = cos.max(1).values.view(n, T)
        del acc[t.name], inv[t.name], ip, idx, kn
    return mem, {"pass1_s": pass1_s, "pass2_s": pass2_s}


@torch.no_grad()
def plain_io(model, targets, x, bs=8, dev="cuda"):
    """Per target: inputs (n, T, d_in) fp16 on the CPU and outputs' mean square per position (n, T)."""
    cap, ins, ms = {}, {t.name: [] for t in targets}, {t.name: [] for t in targets}
    hooks = [t.mod.register_forward_hook(lambda m, i, o, t=t: cap.update({t.name: (i[0], o)})) for t in targets]
    try:
        for s in range(0, len(x), bs):
            with _autocast(dev):
                model(torch.as_tensor(x[s:s + bs], device=dev)[:, :-1])
            for t in targets:
                a, o = cap[t.name]
                ins[t.name].append(a.half().cpu())
                ms[t.name].append(o.float().pow(2).mean(2).cpu())
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v) for k, v in ins.items()}, {k: torch.cat(v) for k, v in ms.items()}


@torch.no_grad()
def retrieve(t, ain, k, temps, tune, chunk=2048, key_chunk=20_000_000):
    """{variant: (n, T, d_out) fp16 CPU tensor scaled to unit rms on the tuning windows}."""
    n, T, _ = ain.shape
    a = ain.reshape(n * T, -1)
    out = {v: torch.empty(n * T, t.vals.shape[1], dtype=torch.float16) for v in ["lin"] + [f"soft{T_}" for T_ in temps]}
    n_keys = len(t.keys)
    if n_keys <= key_chunk:
        keys = t.keys.to("cuda")
        knorm = torch.zeros(n_keys, device="cuda")
        scale = None
        for c in range(0, len(a), chunk):
            q = t.key(a[c:c + chunk].to("cuda"))
            _, idx = l2_topk(q, keys, knorm, k)
            ip = torch.einsum("qd,qkd->qk", q.float(), keys[idx].float())
            if scale is None:
                scale = ip[:, 0].median().clamp(min=1e-3)
            v = t.values(idx.cpu())
            out["lin"][c:c + chunk] = torch.einsum("ck,ckd->cd", ip / scale, v).cpu().half()
            for T_ in temps:
                w = F.softmax(ip / (T_ * scale), -1)
                out[f"soft{T_}"][c:c + chunk] = torch.einsum("ck,ckd->cd", w, v).cpu().half()
        del keys
    else:
        # Chunk keys on GPU to support stores larger than GPU VRAM (e.g., 60M-100M tokens)
        best_ip = torch.full((len(a), k), -1e30, dtype=torch.float32)
        best_idx = torch.zeros((len(a), k), dtype=torch.int64)
        for k0 in range(0, n_keys, key_chunk):
            k1 = min(n_keys, k0 + key_chunk)
            keys = t.keys[k0:k1].to("cuda")
            knorm = torch.zeros(k1 - k0, device="cuda")
            for c in range(0, len(a), chunk):
                q = t.key(a[c:c + chunk].to("cuda"))
                _, idx = l2_topk(q, keys, knorm, k)
                ip = torch.einsum("qd,qkd->qk", q.float(), keys[idx].float()).cpu()
                gidx = idx.cpu() + k0
                cip = torch.cat([best_ip[c:c + chunk], ip], dim=1)
                cidx = torch.cat([best_idx[c:c + chunk], gidx], dim=1)
                top_ip, o = cip.topk(k, dim=1, largest=True)
                best_ip[c:c + chunk] = top_ip
                best_idx[c:c + chunk] = cidx.gather(1, o)
            del keys, knorm
        scale = best_ip[:chunk, 0].median().clamp(min=1e-3).to("cuda")
        for c in range(0, len(a), chunk):
            ip = best_ip[c:c + chunk].to("cuda")
            v = t.values(best_idx[c:c + chunk])
            out["lin"][c:c + chunk] = torch.einsum("ck,ckd->cd", ip / scale, v).cpu().half()
            for T_ in temps:
                w = F.softmax(ip / (T_ * scale), -1)
                out[f"soft{T_}"][c:c + chunk] = torch.einsum("ck,ckd->cd", w, v).cpu().half()
    res = {}
    for name, D in out.items():
        D = D.view(n, T, -1)
        rms = D[tune].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
        res[name] = (D.float() / rms).half()
    return res


@torch.no_grad()
def lps(model, x, prefix, deltas, bs=8, dev="cuda"):
    """(n, Q-1) fp16 target log-probs with ``deltas[target](s, a) -> delta`` added at each target."""
    cur = {}
    hooks = [t.mod.register_forward_hook(lambda m, i, o, f=f: o.float() + f(cur["s"], i[0]))
             for t, f in deltas]
    out = np.full((len(x), x.shape[1] - 1), np.nan, np.float16)
    try:
        for s in range(0, len(x), bs):
            cur["s"] = s
            xb = torch.as_tensor(x[s:s + bs], device=dev)
            with _autocast(dev):
                lg = model(xb[:, :-1])
            lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
            lp[:, :prefix - 1] = np.nan
            out[s:s + len(xb)] = lp
    finally:
        for h in hooks:
            h.remove()
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--store", choices=list(STORE_PATHS), default="wiki20M")
    p.add_argument("--evals", nargs="+", choices=list(EVAL_FILES), default=["wikipedia_val", "fineweb_val", "code_val"])
    p.add_argument("--targets", nargs="+", default=["9o"])
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--key_norm", choices=["center", "cos"], default="center")
    p.add_argument("--val_dtype", choices=["int8", "fp16"], default="int8")
    p.add_argument("--temps", type=float, nargs="+", default=[0.3])
    p.add_argument("--cs", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5])
    p.add_argument("--no_singles", action="store_true", help="only all targets together")
    p.add_argument("--val_ranks", type=int, nargs="*", default=[],
                   help="also evaluate soft_T with values projected on their top-r principal directions")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--eval_bs", type=int, default=8)
    p.add_argument("--stream", action="store_true",
                   help="two passes over the store instead of holding it in host memory (stream_build)")
    p.add_argument("--bs2", type=int, default=None, help="--stream pass-2 batch (default --bs)")
    p.add_argument("--variants", nargs="+", choices=["dense", "lin", "soft"], default=["dense", "lin", "soft"])
    p.add_argument("--singles", nargs="*", default=None, help="targets also evaluated alone (default: all)")
    p.add_argument("--taus", type=float, nargs="*", default=[],
                   help="--stream: also evaluate soft variants gated by top-1 cosine >= tau, per target")
    p.add_argument("--cache", default=None, help="--stream pass-1 cache (default: <out>_pass1.pt)")
    p.add_argument("--seed", type=int, default=0, help="random key-projection seed (--stream only)")
    p.add_argument("--pass1_only", action="store_true", help="--stream: save the pass-1 cache and exit")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    tune = torch.as_tensor(np.sort(np.random.default_rng(0).permutation(a.n)[:a.n // 2]))
    windows = store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), a.store_tokens)
    t0 = time.time()
    if a.stream:
        targets = [StreamTarget(model, t, a.dim, a.key_norm, a.val_dtype, dev, seed=a.seed) for t in a.targets]
        ios = {e: plain_io(model, targets, x, bs=a.eval_bs, dev=dev) for e, x in evals.items()}
        t0 = time.time()
        mem, timing = stream_build(model, windows, targets, {e: ios[e][0] for e in evals}, a.k, a.temps, tune,
                                   a.variants, bs=a.bs, bs2=a.bs2,
                                   cache=a.cache or a.out.replace(".npz", "_pass1.pt"), dev=dev,
                                   pass1_only=a.pass1_only)
        if a.pass1_only:
            print(json.dumps(timing), flush=True)
            with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
                json.dump(timing, f)
            return
    else:
        targets = build(model, windows, a.targets, a.dim, a.key_norm, a.val_dtype, bs=a.bs, dev=dev)
        timing = {}
    info = {"config": vars(a), "build_s": time.time() - t0, **timing,
            "G_over_W_fro": {t.name: float(t.G.norm() / t.mod.weight.norm()) for t in targets}}
    torch.save({t.name: {"G": t.G.cpu(), "abar": t.abar.cpu()} for t in targets}, a.out.replace(".npz", "_G.pt"))
    print(json.dumps(info), flush=True)

    if not a.stream:
        ios = {e: plain_io(model, targets, x, bs=a.eval_bs, dev=dev) for e, x in evals.items()}
        mem = {e: {} for e in evals}
    # medians, not means, over positions: a few attention-sink positions carry outputs orders of magnitude larger
    rms_out = {e: {t.name: float(ios[e][1][t.name][tune].median().sqrt()) for t in targets} for e in evals}
    for t in ([] if a.stream else targets):
        t1 = time.time()
        for e in evals:
            mem[e][t.name] = retrieve(t, ios[e][0][t.name], a.k, a.temps, tune)
        if a.val_ranks:
            # aggregation is linear in the values, so projecting the retrieved delta on the values' top-r
            # principal directions equals storing r-dimensional values
            sub = torch.randperm(len(t.vals), generator=torch.Generator().manual_seed(0))[:200000]
            V = t.values(sub[:, None]).squeeze(1)
            ev, U = torch.linalg.eigh(V.T @ V / len(V))
            ev, U = ev.flip(0), U.flip(1)
            info.setdefault("val_energy", {})[t.name] = {r: float(ev[:r].sum() / ev.sum()) for r in a.val_ranks}
            for e in evals:
                for T_ in a.temps:
                    D = mem[e][t.name][f"soft{T_}"]
                    for r in a.val_ranks:
                        Ur = U[:, :r]
                        out = torch.empty_like(D)
                        for c0 in range(0, len(D), 64):
                            out[c0:c0 + 64] = ((D[c0:c0 + 64].to("cuda").float() @ Ur) @ Ur.T).half().cpu()
                        rms = out[tune].float().pow(2).mean(-1).median().sqrt().clamp(min=1e-30)
                        mem[e][t.name][f"soft{T_}_r{r}"] = (out.float() / rms).half()
            del V, U
        t.release()
        print(t.name, f"retrieved {time.time() - t1:.0f}s", flush=True)
    del ios

    saved = {}
    zero = lambda s, i: torch.zeros((), device=dev)
    for e, x in evals.items():
        t1 = time.time()
        saved[f"{e}__plain"] = lps(model, x, a.prefix, [(targets[0], zero)], bs=a.eval_bs, dev=dev)
        plain = -np.nanmean(saved[f"{e}__plain"].astype(np.float32))
        dense = {}
        for t in targets:
            # one step on the tuning windows' inputs sets the dense scale; G is folded with it out of fp16 range
            ain = plain_io(model, [t], x[tune[:64].numpy()], bs=a.eval_bs, dev=dev)[0][t.name].to(dev).float()
            Gt = t.G.T.contiguous()
            r = float((ain @ Gt).pow(2).mean(-1).median().sqrt())
            dense[t.name] = (Gt / r).contiguous()
            del ain
        singles = [t for t in targets if a.singles is None or t.name in a.singles]
        groups = [] if a.no_singles else [[t] for t in singles]
        if len(targets) > 1:
            groups.append(targets)
        best = {}
        vlist = [v for v in ("dense", "lin") if v in a.variants]
        if "soft" in a.variants:
            vlist += [f"soft{T_}" for T_ in a.temps]
        gated = [(f"soft{T_}", tau) for T_ in a.temps for tau in a.taus] if a.stream and "soft" in a.variants else []
        for grp in groups:
            label = grp[0].name if len(grp) == 1 else "all"
            vs = [(v, None) for v in vlist + [f"soft{T_}_r{r}" for T_ in a.temps
                                               for r in (a.val_ranks if len(grp) == 1 else [])]] + gated
            for v, tau in vs:
                for c in a.cs:
                    fns = []
                    for t in grp:
                        ro = rms_out[e][t.name]
                        if v == "dense":
                            f = lambda s, i, G=dense[t.name], ro=ro, c=c: -c * ro * (i.float() @ G)
                        elif tau is None:
                            f = lambda s, i, D=mem[e][t.name][v], ro=ro, c=c: \
                                -c * ro * D[s:s + len(i)].to(dev, non_blocking=True).float()
                        else:
                            m = (mem[e][t.name]["top1cos"] >= tau).half()[..., None]
                            f = lambda s, i, D=mem[e][t.name][v], m=m, ro=ro, c=c: \
                                -c * ro * (D[s:s + len(i)] * m[s:s + len(i)]).to(dev, non_blocking=True).float()
                        fns.append((t, f))
                    lp = lps(model, x, a.prefix, fns, bs=a.eval_bs, dev=dev)
                    key = f"{label}:{v}_c{c}" if tau is None else f"{label}:{v}_tau{tau}_c{c}"
                    saved[f"{e}__{a.store}__{key}"] = lp
                    best[key] = float(-np.nanmean(lp.astype(np.float32)) - plain)
        if gated:
            info.setdefault("active_frac", {})[e] = {
                t.name: {str(tau): float((mem[e][t.name]["top1cos"][:, a.prefix - 1:] >= tau).float().mean())
                         for tau in a.taus} for t in targets}
            info.setdefault("mean_top1cos", {})[e] = {
                t.name: float(mem[e][t.name]["top1cos"][:, a.prefix - 1:].mean()) for t in targets}
        top = sorted(best.items(), key=lambda kv: kv[1])[:6]
        print(e, f"plain {plain:.4f}", json.dumps({k: round(v, 4) for k, v in top}), f"{time.time() - t1:.0f}s", flush=True)
        info[e] = {"best": best, "rms_out": rms_out[e]}
        np.savez(a.out, **saved)
        json.dump(info, open(a.out.replace(".npz", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
