"""Pretrained Hugging Face causal LMs behind the GPT interface of the real-text code
(``model(idx, return_hidden=True) -> (logits, final-norm hidden states)``, ``model.cfg.d_model``).

A run directory names its weights in ``config.json`` (``{"hf": "<hub id or local dir>"}``); fine-tuned
runs save a Hugging Face directory ``hf/`` next to it. PAD positions (left-packed documents,
right-padded candidates) are masked out of attention, and positions count only real tokens, so a
left-padded row is scored as if it were unpadded.
"""
import types

import torch
import torch.nn as nn

from .tok import SP


def _align_gpt2_vocab(hf):
    """Map a GPT-2 checkpoint onto this repo's stored ids (token t lives at index t + 1)."""
    eos = int(hf.config.eos_token_id)
    old = hf.transformer.wte.weight.detach().float().clone()
    hf.resize_token_embeddings(int(old.shape[0]) + 4)
    with torch.no_grad():
        w = hf.transformer.wte.weight
        w.zero_()
        w[1:1 + old.shape[0]] = old.to(w.dtype)
        w[0] = w[1 + eos]
        for i in range(1 + old.shape[0], w.shape[0]):
            w[i] = old.to(w.dtype)[eos]
        if hf.lm_head.weight.data_ptr() != hf.transformer.wte.weight.data_ptr():
            hf.lm_head.weight.copy_(hf.transformer.wte.weight)


class HFLM(nn.Module):
    def __init__(self, hf):
        super().__init__()
        self.hf = hf
        c = hf.config
        gpt2 = getattr(c, "model_type", "") == "gpt2"
        if gpt2:
            _align_gpt2_vocab(hf)
        self.backbone = hf.transformer if gpt2 else hf.model
        d_model = getattr(c, "hidden_size", None) or c.n_embd
        n_layer = getattr(c, "num_hidden_layers", None) or c.n_layer
        vocab = int(hf.get_input_embeddings().weight.shape[0]) if gpt2 else c.vocab_size
        self.cfg = types.SimpleNamespace(d_model=d_model, vocab_size=vocab, n_layer=n_layer,
                                         cca_layers=(), chunk=64, set_mode="none", hf=True,
                                         to_dict=lambda: {"hf": c.name_or_path})
        self.wte = hf.get_input_embeddings()

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        return n - self.wte.weight.numel() if non_embedding else n

    def forward(self, idx, neighbors=None, return_hidden=False, mem=None):
        orig_dev = idx.device
        idx = idx.to(self.wte.weight.device)
        valid = idx != SP["pad"]
        kw = {}
        if not bool(valid.all()):
            kw["attention_mask"] = valid.long()
            kw["position_ids"] = (valid.long().cumsum(1) - 1).clamp(min=0)
        h = self.backbone(input_ids=idx.masked_fill(~valid, SP["eos"]), use_cache=False, **kw).last_hidden_state
        logits = self.hf.lm_head(h).to(orig_dev)
        if return_hidden:
            return logits, h.to(orig_dev)
        return logits


def _to_dev(obj, dev):
    if torch.is_tensor(obj):
        return obj if obj.device == dev else obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to_dev(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_to_dev(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    return obj


def _split2(hf):
    """Pipeline-shard a causal LM across cuda:0 and cuda:1 (for fp32 8B on 2x 32GB V100)."""
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    bb = hf.model
    split = len(bb.layers) // 2
    bb.embed_tokens.to(d0)
    if hasattr(bb, "rotary_emb"):
        bb.rotary_emb.to(d0)
    for i, layer in enumerate(bb.layers):
        layer.to(d0 if i < split else d1)
        if i >= split:
            def _hook(_mod, args, kwargs, _dev=d1):
                return _to_dev(args, _dev), _to_dev(kwargs, _dev)
            layer.register_forward_pre_hook(_hook, with_kwargs=True)
    bb.norm.to(d1)
    hf.lm_head.to(d1)
    return hf


def load_hf(path, dev="cuda", dtype=torch.float32, split2=False):
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa")
    if split2 and torch.cuda.device_count() >= 2:
        return HFLM(_split2(hf))
    return HFLM(hf).to(dev)
