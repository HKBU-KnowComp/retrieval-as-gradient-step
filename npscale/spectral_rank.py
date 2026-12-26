"""Effective rank of stored output-gradients, without keeping the memory.

One forward-backward pass over the first ``--tokens`` of a datastore accumulates
Cb = B^T B at one linear layer. The effective rank is the exponential of the
entropy of the normalized eigenvalues (Roy and Vetterli), and the top-32 share
is the fraction of gradient energy in the leading 32 components.

    NPSCALE_TOKENIZER=qwen3 python -m npscale.spectral_rank \
        --store news2026_20M --out runs/qwen3_1.7B_base/spectral_news2026.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .grad_memory import LOSS_SCALE, module_of
from .realtext import RT, _autocast, load_corpus, load_rt_model
from .rt_evidence import STORE_PATHS, store_windows

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="qwen3_1.7B_base")
    p.add_argument("--store", required=True)
    p.add_argument("--layer", type=int, default=9)
    p.add_argument("--kind", default="o")
    p.add_argument("--tokens", type=float, default=2e7)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = "cuda"
    model = load_rt_model(a.run, dev).eval()
    mod = module_of(model, a.layer, a.kind)
    d_out = mod.out_features
    windows = store_windows(load_corpus(os.path.join(RT, STORE_PATHS[a.store])), a.tokens)
    cap = {}

    def hook(_m, inp, out):
        cap["a"] = inp[0].detach()
        o = out.detach().requires_grad_()
        cap["o"] = o
        return o

    for p_ in model.parameters():
        p_.requires_grad_(False)
    h = mod.register_forward_hook(hook)
    cb = torch.zeros(d_out, d_out, device=dev, dtype=torch.float64)
    bnorm = 0.0
    n = 0
    skipped = 0
    t0 = time.time()
    try:
        for s in range(0, len(windows), a.bs):
            xb = torch.as_tensor(windows[s:s + a.bs], device=dev)
            with _autocast(dev):
                lg = model(xb[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), reduction="sum")
            if not torch.isfinite(loss):
                skipped += xb.shape[0]
                model.zero_grad(set_to_none=True)
                del lg, loss
                continue
            (loss * LOSS_SCALE).backward()
            b = cap["o"].grad
            if b is None or not torch.isfinite(b).all():
                skipped += xb.shape[0]
                model.zero_grad(set_to_none=True)
                del lg, loss
                continue
            b = b.float().reshape(-1, d_out) / LOSS_SCALE
            cb += (b.T @ b).double()
            bnorm += float(b.pow(2).sum())
            n += b.shape[0]
            del lg, loss, cap["o"]
            if s % (a.bs * 400) == 0:
                print(f"{a.store} {n} tokens skipped {skipped} {time.time() - t0:.0f}s", flush=True)
    finally:
        h.remove()
    # cusolver refuses this Gram matrix (clustered tiny eigenvalues). CPU *evr does not.
    import scipy.linalg
    gram = cb.detach().cpu().numpy()
    np.save(a.out.replace(".json", "_gram.npy"), gram)
    ev = scipy.linalg.eigvalsh(gram, driver="evr")
    ev = np.flip(np.maximum(ev, 0.0))
    total = float(ev.sum())
    p_ev = ev / total
    entropy = float(-(p_ev * np.log(np.clip(p_ev, 1e-30, None))).sum())
    res = {
        "store": a.store, "layer": a.layer, "kind": a.kind, "n_tokens": n,
        "skipped_tokens": skipped,
        "seconds": time.time() - t0,
        "rms_grad": float(np.sqrt(bnorm / n)),
        "effective_rank": float(np.exp(entropy)),
        "spectral_entropy_nats": entropy,
        "top32_share": float(ev[:32].sum() / total),
        "top256_share": float(ev[:256].sum() / total),
        "n_components": int(d_out),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
