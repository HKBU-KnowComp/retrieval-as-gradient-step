"""Gradient memory: retrieval that reads like one gradient step on a single weight matrix.

For a linear map out = W a inside the network (here a decoder layer's attention o_proj or MLP
down_proj), one gradient-descent step on stored text changes W by -eta * G with
G = sum_i b_i a_i^T, where a_i is the map's input at store token i and b_i = dL/d out_i the loss
gradient at its output (L: the summed next-token loss of the store windows). For a query,
    dW a = -eta * sum_i <a, a_i> b_i,
exactly: a memory with keys a_i and values b_i, read with a linear kernel, added to the map's output,
with the rest of the network run as usual. kNN-LM is the special case of a memory at the output layer
with one-hot values. Variants, each scaled so that rms(delta) / rms(out) = c on the tuning half:

    dense       delta = G a                         (one full-batch SGD step on W, no retrieval)
    bias        delta = sum_i b_i                   (control: the mean value, the same for every query)
    lin         sum over the top-k keys by inner product of <a - abar, a_j - abar> b_j
    soft_T      sum_j softmax(<.,.> / (T * median top-1 product)) b_j (attention over the top-k)

Keys are a - abar (abar: mean input over the first store batch) randomly projected to ``--dim``;
inner products of projected keys estimate those of the full inputs. Values are kept in host memory.
Per-token target log-probs of every (variant, c) are saved for the summary, which tunes c on the
tuning half and reports the test half (window split as in rt_baselines).

    python -m npscale.grad_memory --run qwen3_1.7B_base --stores wiki20M --layer 9 --kind o \
        --out runs/qwen3_1.7B_base/grad_memory_L9o.npz
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .knnlm import l2_topk
from .realtext import RT, _autocast, load_corpus, load_rt_model, random_projection
from .rt_evidence import EVAL_FILES, STORE_PATHS, eval_windows_q, store_windows

LOSS_SCALE = 256.0


def module_of(model, layer, kind):
    if hasattr(model, "hf"):
        if hasattr(model.hf, "model"):
            blk = model.hf.model.layers[layer]
            return blk.self_attn.o_proj if kind == "o" else blk.mlp.down_proj
        blk = model.hf.transformer.h[layer]
        return blk.attn.c_proj if kind == "o" else blk.mlp.c_proj
    blk = model.blocks[layer]
    return blk.attn.proj if kind == "o" else blk.mlp.proj


def io_dims(mod):
    """(in, out) of a Linear or a GPT-2 Conv1D."""
    if hasattr(mod, "in_features"):
        return mod.in_features, mod.out_features
    return int(mod.weight.shape[0]), int(mod.weight.shape[1])


class GradMemory:
    def __init__(self, model, windows, layer, kind, dim=256, bs=4, dev="cuda", seed=0):
        mod = module_of(model, layer, kind)
        d_in, d_out = io_dims(mod)
        per = windows.shape[1] - 1
        n = len(windows) * per
        self.P = random_projection(d_in, dim, seed).to(dev).half()
        self.keys = torch.empty(n, dim, dtype=torch.float16, device=dev)
        self.vals = torch.empty(n, d_out, dtype=torch.float16)
        self.G = torch.zeros(d_out, d_in, device=dev)
        self.Cb = torch.zeros(d_out, d_out, device=dev, dtype=torch.float64)
        self.bsum = torch.zeros(d_out, device=dev)
        self.abar = self.vscale = None
        cap = {}

        def hook(m, inp, out):
            cap["a"] = inp[0].detach()
            o = out.detach().requires_grad_()
            cap["o"] = o
            return o

        for p_ in model.parameters():
            p_.requires_grad_(False)
        h = mod.register_forward_hook(hook)
        loss_sum, t0 = 0.0, time.time()
        try:
            for s in range(0, len(windows), bs):
                xb = torch.as_tensor(windows[s:s + bs], device=dev)
                with _autocast(dev):
                    lg = model(xb[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), reduction="sum")
                (loss * LOSS_SCALE).backward()
                loss_sum += float(loss)
                b = cap["o"].grad.float().reshape(-1, d_out) / LOSS_SCALE
                a = cap["a"].float().reshape(-1, d_in)
                assert torch.isfinite(b).all()
                if self.abar is None:
                    self.abar = a.mean(0)
                    self.vscale = float(1.0 / b.pow(2).mean().sqrt())
                self.G += b.T @ a
                self.bsum += b.sum(0)
                self.Cb += (b.T @ b).double()
                lo = s * per
                self.keys[lo:lo + len(a)] = ((a - self.abar).half() @ self.P)
                self.vals[lo:lo + len(a)] = (b * self.vscale).half().cpu()
                del lg, loss, cap["o"]
                if s % (bs * 500) == 0:
                    print(f"store {lo + len(a)}/{n} tokens {time.time() - t0:.0f}s", flush=True)
        finally:
            h.remove()
        self.mean_loss = loss_sum / n
        ev = torch.linalg.eigvalsh(self.Cb).flip(0)
        self.value_energy = {r: float(ev[:r].sum() / ev.sum()) for r in (16, 64, 256, 1024)}

    def search(self, a, k, chunk=8192):
        """Top-k keys by inner product with centred, projected queries: (ids, products)."""
        q = (a.float() - self.abar).half() @ self.P
        _, idx = l2_topk(q, self.keys, torch.zeros(len(self.keys), device=self.keys.device), k)
        ip = torch.cat([torch.einsum("qd,qkd->qk", q[c:c + chunk].float(), self.keys[idx[c:c + chunk]].float())
                        for c in range(0, len(q), chunk)])
        return idx, ip


@torch.no_grad()
def layer_io(model, mod, x, bs=8, dev="cuda"):
    """Input and output of ``mod`` at every position of ``x[:, :-1]``, as fp16 (n, T, d) tensors."""
    cap, ins, outs = {}, [], []
    h = mod.register_forward_hook(lambda m, i, o: cap.update(a=i[0].detach(), o=o.detach()))
    try:
        for s in range(0, len(x), bs):
            with _autocast(dev):
                model(torch.as_tensor(x[s:s + bs], device=dev)[:, :-1])
            ins.append(cap["a"].half())
            outs.append(cap["o"].half())
    finally:
        h.remove()
    return torch.cat(ins), torch.cat(outs)


@torch.no_grad()
def aggregates(mem, a, k, temps, chunk=4096):
    """{variant: (N, d_out) fp32 retrieved values} for the lin and soft_T variants at positions a (N, d_in)."""
    idx, ip = mem.search(a, k)
    scale = ip[:, 0].median().clamp(min=1e-3)
    out = {v: torch.empty(len(a), mem.vals.shape[1], device=a.device)
           for v in ["lin"] + [f"soft{T}" for T in temps]}
    for c in range(0, len(a), chunk):
        sl = slice(c, c + chunk)
        v = mem.vals[idx[sl].cpu()].to(a.device).float() / mem.vscale   # (c, k, d_out)
        out["lin"][sl] = torch.einsum("ck,ckd->cd", ip[sl], v)
        for T in temps:
            w = F.softmax(ip[sl] / (T * scale), -1)
            out[f"soft{T}"][sl] = torch.einsum("ck,ckd->cd", w, v)
    return out, {"median_top1_ip": float(scale)}


@torch.no_grad()
def lps_with_delta(model, mod, x, prefix, delta_fn, bs=8, dev="cuda"):
    """(n, Q-1) fp16 target log-probs with ``delta_fn(s, a) -> (B, T, d_out)`` added to mod's output."""
    cur = {}
    # fp32 output: early layers' inputs have outlier channels that overflow fp16 once scaled by G
    h = mod.register_forward_hook(lambda m, i, o: o.float() + delta_fn(cur["s"], i[0]).float())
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
        h.remove()
    return out


@torch.no_grad()
def check_dense(model, mod, mem, x, eta=1e-3, dev="cuda"):
    """Max |logit| difference between adding -eta G a at the map's output and stepping its weight."""
    xb = torch.as_tensor(x[:2], device=dev)[:, :-1]
    G = mem.G / mem.G.norm() * mod.weight.norm()
    h = mod.register_forward_hook(lambda m, i, o: o.float() - eta * (i[0].float() @ G.T))
    with _autocast(dev):
        a = model(xb).float()
    h.remove()
    w0 = mod.weight.data.clone()
    mod.weight.data -= eta * G
    with _autocast(dev):
        b = model(xb).float()
    mod.weight.data.copy_(w0)
    with _autocast(dev):
        c = model(xb).float()
    return {"hook_vs_weight_step": float((a - b).abs().max()), "step_vs_plain": float((b - c).abs().max())}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stores", nargs="+", choices=list(STORE_PATHS), default=["wiki20M"])
    p.add_argument("--evals", nargs="+", choices=list(EVAL_FILES), default=["wikipedia_val", "fineweb_val", "code_val"])
    p.add_argument("--layer", type=int, default=9)
    p.add_argument("--kind", choices=["o", "down"], default="o")
    p.add_argument("--store_tokens", type=float, default=2e7)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--temps", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    p.add_argument("--cs", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--Q", type=int, default=257)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--variants", nargs="+", default=None, help="subset of dense, bias, lin, soft_T")
    p.add_argument("--G_from", default="", help="saved *_G.pt of a built store: evaluate dense/bias only, no rebuild")
    p.add_argument("--plain_only", action="store_true", help="only the model's own log-probs (e.g. a fine-tuned run)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dev = "cuda"
    model = load_rt_model(a.run, dev)
    mod = module_of(model, a.layer, a.kind)
    evals = {e: eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), a.n, a.Q)[0] for e in a.evals}
    perm = np.random.default_rng(0).permutation(a.n)
    tune = torch.as_tensor(np.sort(perm[:a.n // 2]))
    saved, info = {}, {"config": vars(a)}
    zero = lambda s, x: torch.zeros((), device=dev)
    for e, x in evals.items():
        saved[f"{e}__plain"] = lps_with_delta(model, mod, x, a.prefix, zero, dev=dev)
        print(e, "plain", f"{-np.nanmean(saved[f'{e}__plain'].astype(np.float32)):.4f}", flush=True)
    if a.plain_only:
        np.savez(a.out, **saved)
        json.dump(info, open(a.out.replace(".npz", ".json"), "w"), indent=1)
        return
    for sname in a.stores:
        t0 = time.time()
        if a.G_from:
            import types
            st = torch.load(a.G_from)
            mem = types.SimpleNamespace(**{k: v.to(dev) for k, v in st.items()})
            a.variants = [v for v in (a.variants or ["dense", "bias"]) if v in ("dense", "bias")]
        else:
            mem = GradMemory(model, store_windows(load_corpus(os.path.join(RT, STORE_PATHS[sname])),
                                                  a.store_tokens), a.layer, a.kind, a.dim, dev=dev)
        info[sname] = {"G_from": a.G_from} if a.G_from else {
            "build_s": time.time() - t0, "store_mean_loss": mem.mean_loss, "value_energy_top_r": mem.value_energy,
            "G_over_W_fro": float(mem.G.norm() / mod.weight.norm()),
            "check": check_dense(model, mod, mem, next(iter(evals.values())), dev=dev)}
        print(sname, json.dumps(info[sname]), flush=True)
        Gt = mem.G.T.contiguous()
        if not a.G_from:
            torch.save({"G": mem.G.cpu(), "bsum": mem.bsum.cpu(), "abar": mem.abar.cpu()}, a.out.replace(".npz", "_G.pt"))
        for e, x in evals.items():
            t0 = time.time()
            ain, aout = layer_io(model, mod, x, dev=dev)
            n, T, _ = ain.shape
            agg, meta = ({}, {}) if a.G_from else aggregates(mem, ain.reshape(n * T, -1), a.k, a.temps)
            agg = {v: t.view(n, T, -1) for v, t in agg.items()}
            agg["dense"] = agg["bias"] = None
            if a.variants:
                agg = {v: t for v, t in agg.items() if v in a.variants}
            rms_out = aout[tune].float().pow(2).mean().sqrt()
            info[f"{sname}/{e}"] = dict(meta)
            plain = -np.nanmean(saved[f"{e}__plain"].astype(np.float32))
            best = {}
            for v, D in agg.items():
                if v == "bias":
                    bs_ = mem.bsum
                    r = float(bs_.pow(2).mean().sqrt() / rms_out)
                    fn_raw = lambda s, i, bs_=bs_: bs_.expand(*i.shape[:-1], -1)
                elif v == "dense":
                    # G's entries exceed the fp16 range used by autocast matmuls: fold 1 / r into it
                    d_t = ain[tune[:64]].float() @ Gt
                    r0 = float(d_t.pow(2).mean().sqrt() / rms_out)
                    Gs, r = Gt / r0, 1.0
                    fn_raw = lambda s, i, Gs=Gs: i.float() @ Gs
                else:
                    r = float(D[tune].float().pow(2).mean().sqrt() / rms_out)
                    fn_raw = lambda s, i, D=D: D[s:s + len(i)].float()
                info[f"{sname}/{e}"][f"rms_ratio/{v}"] = r
                for c in a.cs:
                    eta = c / r
                    lp = lps_with_delta(model, mod, x, a.prefix, lambda s, i: -eta * fn_raw(s, i), dev=dev)
                    saved[f"{e}__{sname}__{v}_c{c}"] = lp
                    best[f"{v}_c{c}"] = float(-np.nanmean(lp.astype(np.float32)) - plain)
            top = sorted(best.items(), key=lambda kv: kv[1])[:5]
            print(e, sname, f"plain {plain:.4f}", json.dumps({k: round(v, 4) for k, v in top}),
                  f"{time.time() - t0:.0f}s", flush=True)
            del agg, ain, aout
            torch.cuda.empty_cache()
        del mem, Gt
        torch.cuda.empty_cache()
    np.savez(a.out, **saved)
    json.dump(info, open(a.out.replace(".npz", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
