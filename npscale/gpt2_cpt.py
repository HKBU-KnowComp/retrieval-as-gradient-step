"""LoRA and full continued pretraining of GPT-2 Large on the GPT-2-tokenized 2026 news store.

Ids are this repo's shifted GPT-2 ids. The checkpoint's embeddings are aligned once
(see npscale.hf._align_gpt2_vocab) so those ids index the right rows.

    NPSCALE_TOKENIZER=gpt2 python -m npscale.gpt2_cpt lora --out runs/gpt2_large/cpt_lora_news.json
    NPSCALE_TOKENIZER=gpt2 python -m npscale.gpt2_cpt full --out runs/gpt2_large/cpt_full_news.json
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf import _align_gpt2_vocab
from .realtext import RT, load_corpus
from .rt_evidence import EVAL_FILES, eval_windows_q, paired_ci


class LoRAConv1D(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        for p_ in base.parameters():
            p_.requires_grad_(False)
        nx, nf = base.weight.shape
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, nx, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(nf, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        dx = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return y + dx.to(y.dtype)


def inject(hf, r, alpha):
    n = 0
    for blk in hf.transformer.h:
        for parent, names in ((blk.attn, ("c_attn", "c_proj")), (blk.mlp, ("c_fc", "c_proj"))):
            for name in names:
                setattr(parent, name, LoRAConv1D(getattr(parent, name), r, alpha))
                n += 1
    return n


def window_nll(lp, rows):
    lp = lp[rows].astype(np.float64)
    m = ~np.isnan(lp)
    return np.where(m, -lp, 0.0).sum(1) / m.sum(1)


@torch.no_grad()
def eval_lps(hf, names, dev, bs=4):
    hf.eval()
    out = {}
    for e in names:
        x = eval_windows_q(load_corpus(os.path.join(RT, EVAL_FILES[e])), 512, 257)[0]
        lps = np.full((len(x), 256), np.nan, np.float32)
        for s in range(0, len(x), bs):
            xb = torch.as_tensor(x[s:s + bs], device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = hf(input_ids=xb[:, :-1], use_cache=False).logits
            lp = F.log_softmax(lg.float(), -1).gather(2, xb[:, 1:, None]).squeeze(2).cpu().numpy()
            lp[:, :63] = np.nan
            lps[s:s + len(xb)] = lp
        out[e] = lps
    return out


def train(hf, tokens, lr, seq, global_bs, micro, dev, tag):
    # Checkpointing needs a grad-enabled input. LoRA freezes the base, so mark
    # the embedding output as requiring grad without training it.
    if any(not p_.requires_grad for p_ in hf.parameters()):
        hf.enable_input_require_grads()
    hf.gradient_checkpointing_enable()
    hf.config.use_cache = False
    n_seq = (len(tokens) - 1) // seq
    order = np.random.default_rng(0).permutation(n_seq)
    steps = n_seq // global_bs
    params = [p_ for p_ in hf.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    hf.train()
    t0 = time.time()
    for step in range(steps):
        frac = step / max(1, steps - 1)
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        idx = order[step * global_bs:(step + 1) * global_bs]
        tot = 0.0
        opt.zero_grad(set_to_none=True)
        for s in range(0, len(idx), micro):
            batch = np.stack([tokens[i * seq:(i + 1) * seq + 1] for i in idx[s:s + micro]])
            xb = torch.as_tensor(batch.astype(np.int64), device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = hf(input_ids=xb[:, :-1], use_cache=False).logits
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
            scaler.scale(loss * (len(xb) / len(idx))).backward()
            tot += float(loss.detach()) * len(xb) / len(idx)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            print(f"{tag} {step + 1}/{steps} loss {tot:.3f} {time.time() - t0:.0f}s", flush=True)
    hf.gradient_checkpointing_disable()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["lora", "full"])
    p.add_argument("--train_file", default="news2026_20M.npz")
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--global_bs", type=int, default=32)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--evals", nargs="+", default=["news2026_val", "fineweb_val", "code_val"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.lr == 0.0:
        a.lr = 1e-4 if a.mode == "lora" else 3e-5
    dev = "cuda"
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained("openai-community/gpt2-large", torch_dtype=torch.float16,
                                              attn_implementation="sdpa").to(dev)
    _align_gpt2_vocab(hf)
    base = eval_lps(hf, a.evals, dev)
    if a.mode == "lora":
        # Freeze the fp16 base first. Only the new fp32 adapters stay trainable,
        # which is what GradScaler can unscale.
        for p_ in hf.parameters():
            p_.requires_grad_(False)
        n = inject(hf, a.r, 2 * a.r)
        print(f"lora modules {n}", flush=True)
    else:
        for p_ in hf.parameters():
            p_.requires_grad_(True)
        # GradScaler refuses fp16 parameters. Full updates run in fp32; matmuls stay fp16 via autocast.
        hf.float()
    tokens = load_corpus(os.path.join(RT, a.train_file)).tokens
    train(hf, tokens, a.lr, a.seq, a.global_bs, a.micro, dev, a.mode)
    if a.mode == "full":
        hf.half()
    final = eval_lps(hf, a.evals, dev)
    perm = np.random.default_rng(0).permutation(512)
    test = np.sort(perm[256:])
    res = {"config": vars(a), "final": {}}
    for e in a.evals:
        res["final"][e] = paired_ci(window_nll(final[e], test), window_nll(base[e], test))
    if "news2026_val" in a.evals:
        ov = gpt2_overlap()
        rows = test[ov[test] == 0.0]
        res["final"]["news2026_val_clean"] = paired_ci(window_nll(final["news2026_val"], rows),
                                                       window_nll(base["news2026_val"], rows))
        res["n_clean"] = int(len(rows))
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez(a.out.replace(".json", "_lps.npz"),
             **{f"{e}__plain": base[e] for e in base}, **{f"{e}__final": final[e] for e in final})
    print("wrote", a.out, {k: round(v["diff"], 4) for k, v in res["final"].items()}, flush=True)


def gpt2_overlap():
    """Fraction of scored 13-grams in each val window that also occur in the news store."""
    cache = "/tmp/news2026_overlaps_gpt2.npy"
    if os.path.exists(cache):
        return np.load(cache)
    from .realtext import eval_windows
    val = load_corpus(os.path.join(RT, "news2026_val.npz"))
    store = load_corpus(os.path.join(RT, "news2026_20M.npz"))
    wins = eval_windows(val, 512, 0)[0][:, :257]
    B = np.uint64(1315423911)

    def hashes(arr):
        h = np.zeros(len(arr) - 12, dtype=np.uint64)
        a = arr.astype(np.uint64)
        for k in range(13):
            h = h * B + a[k:len(arr) - 12 + k]
        return h

    qh = [hashes(wins[i, 64:257]) for i in range(len(wins))]
    matched = set(np.intersect1d(np.unique(np.concatenate(qh)), hashes(store.tokens)).tolist())
    ov = np.array([sum(x in matched for x in h.tolist()) / len(h) for h in qh])
    np.save(cache, ov)
    return ov


if __name__ == "__main__":
    main()
