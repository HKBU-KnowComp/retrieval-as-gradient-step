"""GPT-2 style decoder with optional chunked cross-attention (CCA) to a retrieved neighbor set.

Retrieval interface (shared by every retrieval arm): the input is split into blocks of `chunk` tokens.
Block b >= 1 receives k neighbors retrieved with block b-1 as the key, so retrieval is causal.
Neighbors arrive as a LongTensor (B, n_blocks, k, Lv) padded with `pad_id`.

set_mode="set": every neighbor is encoded on its own (positions restart at 0) and cross-attention
has no position information across neighbors, so the output is invariant to neighbor order.
set_mode="concat": the k neighbors of a block are concatenated and encoded jointly with positions,
which makes the model order-sensitive (RETRO/prepend-style ablation for D6).
set_mode="deep": neighbors are encoded by the decoder stack itself (shared weights, causal, positions
restart per neighbor) and the cross-attention of layer i reads the neighbors' layer-i states. With
n_blocks = 1 every query token attends to the whole set (document-level evidence, npscale/evidence.py).
set_mode="pfn2": as "deep", but at every cross layer each neighbor's states are pooled into n_latent
summary tokens by learned latent queries, the summaries of the whole set attend to each other (no
positions, so the set stays exchangeable), and the query cross-attends to the mixed summaries.
"""
import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 7
    n_layer: int = 4
    n_head: int = 4
    d_head: int = 16
    block_size: int = 512
    pos: str = "rope"
    mlp_ratio: int = 4
    cca_layers: list = field(default_factory=list)
    n_enc_layer: int = 1
    chunk: int = 32
    set_mode: str = "set"
    knn_gate: bool = False
    pad_id: int = 6
    n_latent: int = 8

    @property
    def d_model(self):
        return self.n_head * self.d_head

    def to_dict(self):
        return asdict(self)


def rope_cache(T, d_head, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    t = torch.arange(T, device=device).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    # x: (B, H, T, Dh); cos/sin: (T, Dh/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class SelfAttention(nn.Module):
    def __init__(self, cfg, causal=True):
        super().__init__()
        self.h, self.dh, self.causal = cfg.n_head, cfg.d_head, causal
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.rope = cfg.pos == "rope"

    def forward(self, x, cos=None, sin=None, key_mask=None, cache=None, key_valid=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
            S = k.shape[2]
            kpos, qpos = torch.arange(S, device=x.device)[None, :], torch.arange(S - T, S, device=x.device)[:, None]
            allowed = kpos <= qpos
            if key_valid is not None:
                # left padding: pads are never attended, but each still sees itself (no all-masked rows)
                allowed = allowed[None] & (key_valid[:, None, :] | (kpos == qpos)[None])
                allowed = allowed[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        elif key_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class CrossAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h, self.dh = cfg.n_head, cfg.d_head
        self.q = nn.Linear(cfg.d_model, cfg.d_model)
        self.kv = nn.Linear(cfg.d_model, 2 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.null_kv = nn.Parameter(torch.zeros(2, cfg.d_model))
        nn.init.normal_(self.null_kv, std=0.02)

    def memory(self, mem, mem_mask):
        """mem: (N, M, d) neighbor encodings, mem_mask: (N, M) True = real token. Adds a null slot."""
        N, M, C = mem.shape
        kv = self.kv(mem).view(N, M, 2, C)
        null = self.null_kv.to(kv.dtype)[None, None].expand(N, 1, 2, C)
        kv = torch.cat([null, kv], dim=1)
        k, v = kv.unbind(2)
        mask = torch.cat([torch.ones(N, 1, dtype=torch.bool, device=mem.device), mem_mask], dim=1)
        k = k.view(N, M + 1, self.h, self.dh).transpose(1, 2)
        v = v.view(N, M + 1, self.h, self.dh).transpose(1, 2)
        return k, v, mask

    def forward(self, x, k, v, mask):
        N, T, C = x.shape
        q = self.q(x).view(N, T, self.h, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        return self.proj(y.transpose(1, 2).reshape(N, T, C))


class Summarizer(nn.Module):
    """n_latent learned queries cross-attend to one document's states -> n_latent summary tokens."""

    def __init__(self, cfg):
        super().__init__()
        self.lat = nn.Parameter(torch.randn(cfg.n_latent, cfg.d_model) * 0.02)
        self.ln = nn.LayerNorm(cfg.d_model)
        self.att = CrossAttention(cfg)

    def forward(self, h, mask):
        k, v, m = self.att.memory(h, mask)
        lat = self.lat[None].expand(len(h), -1, -1).to(h.dtype)
        return lat + self.att(self.ln(lat), k, v, m)


class SetMix(nn.Module):
    """Non-causal attention over a set of summary tokens; cfg.pos must be "abs" (no rotary positions)."""

    def __init__(self, cfg):
        super().__init__()
        self.ln = nn.LayerNorm(cfg.d_model)
        self.attn = SelfAttention(cfg, causal=False)

    def forward(self, s):
        return s + self.attn(self.ln(s))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.mlp_ratio * cfg.d_model)
        self.proj = nn.Linear(cfg.mlp_ratio * cfg.d_model, cfg.d_model)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg, causal=True, cross=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = SelfAttention(cfg, causal=causal)
        self.cross = CrossAttention(cfg) if cross else None
        if cross:
            self.lnx = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x, cos=None, sin=None, key_mask=None, cache=None, xmem=None, chunk=None, key_valid=None):
        x = x + self.attn(self.ln1(x), cos, sin, key_mask=key_mask, cache=cache, key_valid=key_valid)
        if self.cross is not None and xmem is None:
            # no neighbors: attention over the null slot alone returns its value vector
            x = x + self.cross.proj(self.cross.null_kv[1].to(x.dtype))
        elif self.cross is not None:
            k, v, mask, n_blocks = xmem
            B, T, C = x.shape
            h = self.lnx(x)
            if cache is not None or n_blocks == 1:
                # incremental decoding: every new token belongs to the block selected by the caller
                x = x + self.cross(h, k, v, mask)
            else:
                Tp = n_blocks * chunk
                hp = F.pad(h, (0, 0, 0, Tp - T)).view(B * n_blocks, chunk, C)
                y = self.cross(hp, k, v, mask).view(B, Tp, C)[:, :T]
                x = x + y
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos == "abs":
            self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, cross=(i in cfg.cca_layers)) for i in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.wte.weight
        if cfg.cca_layers and cfg.set_mode == "pfn2":
            set_cfg = GPTConfig(**{**asdict(cfg), "pos": "abs"})
            self.summ = nn.ModuleDict({str(i): Summarizer(cfg) for i in cfg.cca_layers})
            self.setmix = nn.ModuleDict({str(i): SetMix(set_cfg) for i in cfg.cca_layers})
        if cfg.cca_layers and cfg.set_mode not in ("deep", "pfn2"):
            self.enc = nn.ModuleList([Block(cfg, causal=False) for _ in range(cfg.n_enc_layer)])
            self.enc_ln = nn.LayerNorm(cfg.d_model)
            if cfg.pos == "abs":
                self.enc_wpe = nn.Embedding(cfg.block_size, cfg.d_model)
        if cfg.knn_gate:
            self.gate = nn.Linear(cfg.d_model, 1)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self._rope = {}

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.cfg.pos == "abs":
            n -= self.wpe.weight.numel()
        return n

    def _rope_for(self, T, device, offset=0):
        key = (device, T + offset)
        if key not in self._rope:
            self._rope[key] = rope_cache(T + offset, self.cfg.d_head, device)
        cos, sin = self._rope[key]
        return cos[offset:offset + T], sin[offset:offset + T]

    # ------------------------------------------------------------------ neighbors
    def encode_neighbors(self, neigh):
        """neigh: (B, nb, k, Lv) -> per-CCA-layer (k, v, mask) over (B*nb) block memories."""
        cfg = self.cfg
        B, nb, K, Lv = neigh.shape
        pad = cfg.pad_id
        if cfg.set_mode == "deep":
            return self.encode_deep(neigh)[0]
        if cfg.set_mode == "pfn2":
            return self.encode_set(neigh)[0]
        if cfg.set_mode == "set":
            toks = neigh.reshape(B * nb * K, Lv)
        else:
            toks = neigh.reshape(B * nb, K * Lv)
        real = toks != pad
        h = self.wte(toks.clamp(max=cfg.vocab_size - 1))
        T = toks.shape[1]
        cos = sin = None
        if cfg.pos == "abs":
            h = h + self.enc_wpe(torch.arange(T, device=toks.device).clamp(max=cfg.block_size - 1))
        else:
            cos, sin = self._rope_for(T, toks.device)
        km = real.clone()
        km[:, 0] = True  # avoid fully-masked rows for empty neighbors
        for blk in self.enc:
            h = blk(h, cos, sin, key_mask=km)
        h = self.enc_ln(h)
        mem = h.reshape(B * nb, K * Lv, -1)
        mask = real.reshape(B * nb, K * Lv)
        out = {}
        for i, blk in enumerate(self.blocks):
            if blk.cross is not None:
                k, v, m = blk.cross.memory(mem, mask)
                out[i] = (k, v, m, nb)
        return out

    def encode_deep(self, neigh, ctx_logits=False):
        """Deep shared evidence encoder. Optionally return evidence next-token logits for an auxiliary
        context LM loss; the query never enters this computation, so this cannot leak query targets."""
        cfg = self.cfg
        B, nb, K, Lv = neigh.shape
        toks = neigh.reshape(B * nb * K, Lv)
        real = toks != cfg.pad_id
        h = self.wte(toks.clamp(max=cfg.vocab_size - 1))
        cos = sin = None
        if cfg.pos == "abs":
            h = h + self.wpe(torch.arange(Lv, device=toks.device).clamp(max=cfg.block_size - 1))
        else:
            cos, sin = self._rope_for(Lv, toks.device)
        mask = real.reshape(B * nb, K * Lv)
        last = max(cfg.cca_layers)
        out = {}
        for i, blk in enumerate(self.blocks):
            if blk.cross is not None:
                k, v, m = blk.cross.memory(blk.ln1(h).reshape(B * nb, K * Lv, -1), mask)
                out[i] = (k, v, m, nb)
            if i == last and not ctx_logits:
                break
            h = blk(h, cos, sin)     # right padding + causal attention: real tokens never see pads
        logits = self.head(self.ln_f(h)) if ctx_logits else None
        return out, logits

    def encode_set(self, neigh, ctx_logits=False):
        """pfn2: neigh (B, nb, K, Lv) -> per-cross-layer memories over the K x n_latent mixed summaries,
        plus the neighbors' own next-token logits (B*nb*K, Lv, V) when ctx_logits."""
        cfg = self.cfg
        B, nb, K, Lv = neigh.shape
        toks = neigh.reshape(B * nb * K, Lv)
        real = toks != cfg.pad_id
        h = self.wte(toks.clamp(max=cfg.vocab_size - 1))
        cos, sin = self._rope_for(Lv, toks.device)
        last = max(cfg.cca_layers)
        out = {}
        for i, blk in enumerate(self.blocks):
            if blk.cross is not None:
                s = self.summ[str(i)](blk.ln1(h), real)
                s = self.setmix[str(i)](s.reshape(B * nb, K * cfg.n_latent, -1))
                ones = torch.ones(s.shape[:2], dtype=torch.bool, device=s.device)
                out[i] = (*blk.cross.memory(s, ones), nb)
            if i == last and not ctx_logits:
                break
            h = blk(h, cos, sin)
        return out, (self.head(self.ln_f(h)) if ctx_logits else None)

    # ------------------------------------------------------------------ forward
    def forward(self, idx, neighbors=None, return_hidden=False, mem=None):
        cfg = self.cfg
        B, T = idx.shape
        h = self.wte(idx)
        cos = sin = None
        if cfg.pos == "abs":
            h = h + self.wpe(torch.arange(T, device=idx.device))
        else:
            cos, sin = self._rope_for(T, idx.device)
        if mem is None and neighbors is not None and cfg.cca_layers:
            mem = self.encode_neighbors(neighbors)
        for i, blk in enumerate(self.blocks):
            h = blk(h, cos, sin, xmem=None if mem is None else mem.get(i), chunk=cfg.chunk)
        h = self.ln_f(h)
        logits = self.head(h)
        return (logits, h) if return_hidden else logits

    @torch.no_grad()
    def step(self, tok, pos, cache, mem_block=None, key_valid=None):
        """Incremental decoding of tokens tok (B, t) starting at absolute position pos.
        key_valid: optional (B, pos + t) bool, False for left-padding positions (RoPE models only)."""
        cfg = self.cfg
        B, t = tok.shape
        h = self.wte(tok)
        cos = sin = None
        if cfg.pos == "abs":
            h = h + self.wpe(torch.arange(pos, pos + t, device=tok.device))
        else:
            cos, sin = self._rope_for(t, tok.device, offset=pos)
        for i, blk in enumerate(self.blocks):
            xm = None if mem_block is None else mem_block.get(i)
            h = blk(h, cos, sin, cache=cache[i], xmem=xm, chunk=cfg.chunk, key_valid=key_valid)
        h = self.ln_f(h)
        return self.head(h), h


def block_memory(mem, b, B):
    """Select the memory of block b for every sequence from encode_neighbors output (B*nb layout)."""
    out = {}
    for i, (k, v, m, nb) in mem.items():
        sel = torch.arange(B, device=k.device) * nb + b
        out[i] = (k[sel], v[sel], m[sel], nb)
    return out
