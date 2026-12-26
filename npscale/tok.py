"""Tokenizer backend of the real-text experiments, chosen by ``NPSCALE_TOKENIZER``.

    gpt2   (default) the from-scratch ladder: GPT-2 id t is stored as t + 1, 0 = BOS, 50258 = EOS,
           50259 = SEP, 50260 = PAD (cfg.special_tokens with vocab = 50257); corpora under data/rt
    qwen3  pretrained Qwen3 base models: Qwen ids are stored unchanged (uint32), BOS = EOS =
           <|endoftext|> as in Qwen pretraining, SEP and PAD are unused embedding rows; corpora under
           data/rt_qwen3, re-tokenized from the GPT-2 corpora document by document

Every text <-> stored-id conversion of the real-text code goes through ``encode_batch`` / ``decode_batch``.
"""
import os

import numpy as np

from .cfg import special_tokens

BACKEND = os.environ.get("NPSCALE_TOKENIZER", "gpt2")
QWEN_BASE = os.environ.get("NPSCALE_QWEN_BASE", "Qwen/Qwen3-1.7B-Base")

if BACKEND == "gpt2":
    VOCAB = 50257
    SP = special_tokens(VOCAB)
    TOKEN_DTYPE = np.uint16
    DATA_DIR = "rt"
elif BACKEND == "qwen3":
    VOCAB = 151643
    SP = {"bos": 151643, "eos": 151643, "sep": 151934, "pad": 151935, "n_tokens": 151936}
    TOKEN_DTYPE = np.uint32
    DATA_DIR = "rt_qwen3"
else:
    raise ValueError(f"NPSCALE_TOKENIZER={BACKEND!r}: expected gpt2 or qwen3")

_enc = None


def _tokenizer():
    global _enc
    if _enc is None:
        if BACKEND == "gpt2":
            import tiktoken
            _enc = tiktoken.get_encoding("gpt2")
        else:
            from transformers import AutoTokenizer
            _enc = AutoTokenizer.from_pretrained(QWEN_BASE)
    return _enc


def encode_batch(texts):
    """Stored ids (lists of ints, no BOS/EOS) of each text."""
    enc = _tokenizer()
    if BACKEND == "gpt2":
        return [[t + 1 for t in ids] for ids in enc.encode_ordinary_batch(list(texts), num_threads=16)]
    return enc(list(texts), add_special_tokens=False)["input_ids"]


def encode(text):
    return encode_batch([text])[0]


def decode_batch(rows):
    """Text of each row of stored ids; special and padding ids are dropped."""
    enc = _tokenizer()
    out = []
    for r in rows:
        r = np.asarray(r).astype(np.int64)
        if BACKEND == "gpt2":
            out.append((r[(r >= 1) & (r <= VOCAB)] - 1).tolist())
        else:
            out.append(r[r < VOCAB].tolist())
    if BACKEND == "gpt2":
        return enc.decode_batch(out)
    return enc.batch_decode(out)


def gpt2_to_backend(rows):
    """Re-tokenize rows of GPT-2 stored ids (data/rt layout) into this backend's stored ids."""
    if BACKEND == "gpt2":
        return [list(np.asarray(r).astype(np.int64)) for r in rows]
    import tiktoken
    g = tiktoken.get_encoding("gpt2")
    texts = g.decode_batch([(r[(r >= 1) & (r <= 50257)].astype(np.int64) - 1).tolist() for r in map(np.asarray, rows)])
    return encode_batch(texts)
