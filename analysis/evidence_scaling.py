"""Leak-free evidence scaling analysis.

Reads ``runs/ev_*/{config,results}.json``, ``runs/docretrieval*.json`` and
completed reranking JSON files.  It writes a machine-readable account of the
inputs, assumptions, formulas, points, and iso-quality matches, plus a four
panel scaling figure.

The FLOP convention intentionally matches :func:`npscale.train.flops_per_token`:
one multiply-add is two FLOPs and backward is twice forward (training is 3x
forward).  Token counts include every query and evidence token read by the
current implementation; they are not just the scored target tokens.

    python analysis/evidence_scaling.py
    python analysis/evidence_scaling.py --runs runs --out analysis/evidence_scaling.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LADDER = ("0.1M", "0.4M", "1.3M", "6M", "18M", "86M")
SIZE_RANK = {name: i for i, name in enumerate(DEFAULT_LADDER)}
DISTILLED_KEY_DIM = 128
DISTILLED_KEY_BYTES = 2


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return value


def finite(value: Any) -> Any:
    """Convert non-finite floats to JSON null and Path objects to strings."""
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def model_dims(cfg: dict[str, Any]) -> tuple[int, int, int, int]:
    model = cfg.get("model", {})
    layers = int(model.get("n_layer", 0))
    d_model = int(model.get("n_head", 0)) * int(model.get("d_head", 0))
    vocab = int(model.get("vocab_size", 0))
    n_cross = len(model.get("cca_layers", []))
    return layers, d_model, vocab, n_cross


def nonembedding_params(cfg: dict[str, Any], result: dict[str, Any]) -> int | None:
    """The stored n_params excludes absolute positions but includes tied token embeddings."""
    if cfg.get("n_nonemb") is not None:
        return int(cfg["n_nonemb"])
    total = cfg.get("n_params", result.get("n_params"))
    _, d_model, vocab, _ = model_dims(cfg)
    if total is None:
        return None
    return int(total) - vocab * d_model if d_model and vocab else int(total)


def mean_document_tokens(cfg: dict[str, Any]) -> float | None:
    tokens, docs = cfg.get("pool_tokens"), cfg.get("pool_docs")
    if tokens is None or not docs:
        return None
    return float(tokens) / float(docs)


def base_forward_flops(cfg: dict[str, Any], tokens: float, layers: int | None = None,
                       logits: bool = True) -> float | None:
    """Decoder forward FLOPs for one sequence, following npscale.train's convention."""
    n_layer, d_model, vocab, _ = model_dims(cfg)
    if not n_layer or not d_model or tokens < 0:
        return None
    L = n_layer if layers is None else layers
    # 12*d^2 parameters per transformer block; self-attention grows as T^2.
    value = 2 * L * 12 * d_model ** 2 * tokens + 2 * L * tokens ** 2 * d_model
    if logits:
        value += 2 * vocab * d_model * tokens
    return float(value)


def setx_evidence_flops(cfg: dict[str, Any], document_tokens: float,
                        context_logits: bool = False) -> float | None:
    """Uncached encoding and per-layer K/V projection for one setx document."""
    layers, d_model, _, n_cross = model_dims(cfg)
    if not layers or not d_model:
        return None
    traversed = layers if context_logits else max(layers - 1, 0)
    value = base_forward_flops(cfg, document_tokens, traversed, logits=context_logits)
    if value is None:
        return None
    # Linear d -> 2d at every cross-attention layer.
    return value + n_cross * 4 * d_model ** 2 * document_tokens


def pfn2_evidence_set_flops(cfg: dict[str, Any], evidence: float, document_tokens: float,
                            context_logits: bool = False) -> float | None:
    """Encode, summarize, and mix one pfn2 evidence set."""
    layers, d_model, _, n_cross = model_dims(cfg)
    if not layers or not d_model:
        return None
    latent = int(cfg.get("model", {}).get("n_latent", cfg.get("n_latent", 8)))
    traversed = layers if context_logits else max(layers - 1, 0)
    per_doc = base_forward_flops(cfg, document_tokens, traversed, logits=context_logits)
    if per_doc is None:
        return None
    summaries = evidence * latent
    # Per layer: document summarizer, non-causal summary self-attention, then reader K/V projection.
    summarize = evidence * (
        4 * d_model ** 2 * document_tokens
        + 4 * d_model ** 2 * latent
        + 4 * d_model * document_tokens * latent
    )
    set_mix = 8 * d_model ** 2 * summaries + 2 * summaries ** 2 * d_model
    reader_memory = 4 * d_model ** 2 * summaries
    value = evidence * per_doc + n_cross * (summarize + set_mix + reader_memory)
    return value


def reader_inference(cfg: dict[str, Any], evidence: float, query_tokens: float,
                     document_tokens: float) -> dict[str, float | None]:
    """Reader cost for one query, including all evidence tokens read."""
    arm = cfg.get("arm")
    layers, d_model, _, n_cross = model_dims(cfg)
    if arm == "prefix":
        total_tokens = query_tokens + evidence * document_tokens
        return {
            "flops_uncached": base_forward_flops(cfg, total_tokens),
            "flops_cached": None,
            "tokens_uncached": total_tokens,
            "tokens_cached": None,
            "evidence_flops_uncached_per_document": None,
            "evidence_flops_cached_per_document": None,
        }
    if arm == "setx" and layers and d_model:
        base = base_forward_flops(cfg, query_tokens)
        if base is None:
            return {}
        if evidence:
            # Query q/out projections plus attention against all evidence K/V.
            query_cross_fixed = n_cross * 8 * d_model ** 2 * query_tokens
            cross_per_doc = n_cross * 4 * d_model * document_tokens * query_tokens
            query = base + query_cross_fixed + evidence * cross_per_doc
        else:
            # With an empty set, code projects one learned null value per layer.
            cross_per_doc = 0.0
            query = base + n_cross * 2 * d_model ** 2
        encode = setx_evidence_flops(cfg, document_tokens)
        uncached = None if encode is None else query + evidence * encode
        return {
            "flops_uncached": uncached,
            "flops_cached": query,
            "tokens_uncached": query_tokens + evidence * document_tokens,
            "tokens_cached": query_tokens,
            "evidence_flops_uncached_per_document": None if encode is None else encode + cross_per_doc,
            "evidence_flops_cached_per_document": cross_per_doc,
        }
    if arm == "pfn2" and layers and d_model:
        base = base_forward_flops(cfg, query_tokens)
        if base is None:
            return {}
        if evidence:
            latent = int(cfg.get("model", {}).get("n_latent", cfg.get("n_latent", 8)))
            summaries = evidence * latent
            query = base + n_cross * (
                8 * d_model ** 2 * query_tokens + 4 * d_model * summaries * query_tokens)
            encode = pfn2_evidence_set_flops(cfg, evidence, document_tokens)
            total = None if encode is None else query + encode
        else:
            total = base + n_cross * 2 * d_model ** 2
        return {
            "flops_uncached": total,
            "flops_cached": None,
            "tokens_uncached": query_tokens + evidence * document_tokens,
            "tokens_cached": None,
            "evidence_flops_uncached_per_document": None,
            "evidence_flops_cached_per_document": None,
        }
    if evidence == 0:
        return {
            "flops_uncached": base_forward_flops(cfg, query_tokens),
            "flops_cached": None,
            "tokens_uncached": query_tokens,
            "tokens_cached": None,
            "evidence_flops_uncached_per_document": None,
            "evidence_flops_cached_per_document": None,
        }
    # pfn2's set-wide mixing cannot be represented as an independent per-document cache.
    return {
        "flops_uncached": None,
        "flops_cached": None,
        "tokens_uncached": query_tokens + evidence * document_tokens,
        "tokens_cached": None,
        "evidence_flops_uncached_per_document": None,
        "evidence_flops_cached_per_document": None,
    }


def training_resources(cfg: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    doc = mean_document_tokens(cfg)
    if doc is None:
        return {"tokens_read": None, "forward_flops": None, "flops": None}
    steps, batch = int(cfg.get("steps", 0)), int(cfg.get("bs", 0))
    emin, emax = int(cfg.get("emin", cfg.get("E", 0))), int(cfg.get("E", 0))
    evidence_values = list(range(emin, emax + 1))
    arm = cfg.get("arm")
    nq = max(1, int(cfg.get("nq", 1)))
    reads, forwards = [], []
    for evidence in evidence_values:
        if arm == "prefix":
            # Evidence documents are concatenated whole; only the final query EOS is shifted off.
            read = (evidence + 1) * doc - 1
            forward = base_forward_flops(cfg, read)
        elif arm == "setx":
            # Query is shifted; evidence encoders consume complete BOS...EOS documents.
            read = doc - 1 + evidence * doc
            q = reader_inference(cfg, evidence, doc - 1, doc)
            forward = q.get("flops_uncached")
            if evidence and cfg.get("ctx_loss", 0):
                ordinary = setx_evidence_flops(cfg, doc, context_logits=False)
                with_logits = setx_evidence_flops(cfg, doc, context_logits=True)
                if forward is not None and ordinary is not None and with_logits is not None:
                    forward += evidence * (with_logits - ordinary)
        elif arm == "pfn2":
            # One evidence set is shared by nq query documents.
            read = doc - 1 + evidence * doc / nq
            if evidence:
                q = reader_inference(cfg, evidence, doc - 1, doc)
                whole_set = pfn2_evidence_set_flops(
                    cfg, evidence, doc, context_logits=bool(cfg.get("ctx_loss", 0)))
                ordinary_set = pfn2_evidence_set_flops(cfg, evidence, doc, context_logits=False)
                if q.get("flops_uncached") is None or whole_set is None or ordinary_set is None:
                    forward = None
                else:
                    query_only = q["flops_uncached"] - ordinary_set
                    forward = query_only + whole_set / nq
            else:
                forward = reader_inference(cfg, 0, doc - 1, doc).get("flops_uncached")
        else:
            read, forward = doc - 1, base_forward_flops(cfg, doc - 1)
        reads.append(read)
        forwards.append(forward)
    mean_read = sum(reads) / len(reads)
    forward = None if any(v is None for v in forwards) else sum(forwards) / len(forwards)
    examples = steps * batch
    return {
        "tokens_read": float(examples * mean_read),
        "tokens_read_per_query": float(mean_read),
        "forward_flops": None if forward is None else float(examples * forward),
        "flops": None if forward is None else float(3 * examples * forward),
        "steps": steps,
        "batch_queries": batch,
        "mean_training_E": (emin + emax) / 2,
    }


def raw_store_bytes(n_docs: int, document_tokens: float, token_bytes: int) -> int:
    """Token array + int64 offsets + int32 grammar id for an in-memory Corpus."""
    if n_docs == 0:
        return 0
    return int(round(n_docs * document_tokens * token_bytes)) + 8 * (n_docs + 1) + 4 * n_docs


def key_dimension(method: str, cfg: dict[str, Any], args: argparse.Namespace) -> int | None:
    if method.startswith(("distilled", "keydistill")):
        return DISTILLED_KEY_DIM
    if method.startswith(("ngram", "expand", "rerank")):
        return args.ngram_dim
    if method.startswith("learned"):
        return args.learned_dim
    if method.startswith("lm"):
        return args.lm_key_dim
    if method in ("oracle", "random", "E0"):
        return 0
    return None


def store_resources(n_docs: int, document_tokens: float, token_bytes: int, method: str,
                    reader_cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    raw = raw_store_bytes(n_docs, document_tokens, token_bytes)
    dim = key_dimension(method, reader_cfg, args)
    key_bytes = DISTILLED_KEY_BYTES if method.startswith(
        ("distilled", "keydistill")) else args.key_bytes
    index = None if dim is None else n_docs * dim * key_bytes
    cached = None
    if reader_cfg.get("arm") == "setx":
        layers, d_model, _, n_cross = model_dims(reader_cfg)
        if layers and d_model:
            cached = int(round(n_docs * document_tokens * n_cross * 2 * d_model * args.cache_bytes))
    return {
        "documents": n_docs,
        "raw_bytes": raw,
        "index_bytes": index,
        "bytes": None if index is None else raw + index,
        "setx_kv_cache_bytes": cached,
        "bytes_with_setx_cache": None if index is None or cached is None else raw + index + cached,
    }


def collect_runs(runs_dir: Path, root: Path) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    runs: dict[str, dict[str, Any]] = {}
    inputs, warnings = [], []
    for cfg_name in sorted(glob.glob(str(runs_dir / "ev_*" / "config.json"))):
        cfg_path = Path(cfg_name)
        result_path = cfg_path.with_name("results.json")
        inputs.append(rel(cfg_path, root))
        if not result_path.exists():
            warnings.append(f"{cfg_path.parent.name}: results.json unavailable")
            continue
        try:
            cfg, result = load_json(cfg_path), load_json(result_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            warnings.append(f"{cfg_path.parent.name}: {exc}")
            continue
        inputs.append(rel(result_path, root))
        name = str(cfg.get("name", cfg_path.parent.name))
        postprefix = {}
        for pp in sorted(cfg_path.parent.glob("postprefix_P*.json")):
            try:
                row = load_json(pp)
                postprefix[str(int(row["P"]))] = row
                inputs.append(rel(pp, root))
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                warnings.append(f"{pp.name}: {exc}")
        runs[name] = {
            "name": name,
            "config": cfg,
            "result": result,
            "nonembedding_params": nonembedding_params(cfg, result),
            "mean_document_tokens": mean_document_tokens(cfg),
            "training": training_resources(cfg, result),
            "postprefix": postprefix,
        }
    return runs, inputs, warnings


def collect_keydistill(runs_dir: Path, root: Path) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Load the optional distilled-key result without making it an analysis prerequisite."""
    path = runs_dir / "keydistill.json"
    if not path.exists():
        return None, [], []
    try:
        result = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, [rel(path, root)], [f"{path.name}: {exc}"]
    return {
        "source_file": rel(path, root),
        "gates": result.get("gates"),
        "result": result,
    }, [rel(path, root)], []


def oracle_points(runs: dict[str, dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    points = []
    for name, run in sorted(runs.items()):
        cfg, result = run["config"], run["result"]
        doc = run["mean_document_tokens"]
        if doc is None:
            continue
        token_bytes = 1 if int(cfg.get("model", {}).get("vocab_size", 256)) <= 256 else 2
        for e_key, nll in result.get("unseen_nll", {}).items():
            try:
                evidence, quality = int(e_key), float(nll)
            except (TypeError, ValueError):
                continue
            inf = reader_inference(cfg, evidence, doc - 1, doc)
            n_store = 0 if evidence == 0 else int(args.unseen_grammars * cfg.get("M", 32))
            store = store_resources(n_store, doc, token_bytes, "oracle", cfg, args)
            pp = run.get("postprefix", {}).get("64") if evidence == 0 else None
            points.append({
                "source": "oracle_run",
                "source_file": f"runs/{name}/results.json",
                "model": name,
                "arm": cfg.get("arm"),
                "size": cfg.get("size"),
                "trained_E": cfg.get("E"),
                "test_E": evidence,
                "condition": f"oracle_E{evidence}",
                "quality_metric": "nll_after_prefix_64" if pp else "unseen_nll",
                "quality_scope": ("unseen query targets after fixed prefix P=64; no retrieval"
                                  if pp else "full unseen query; oracle evidence never contains the query"),
                "unseen_leak_free_nll": float(pp["nll_after_prefix"]) if pp else quality,
                "nonembedding_params": run["nonembedding_params"],
                "training_tokens_read": run["training"]["tokens_read"],
                "training_flops": run["training"]["flops"],
                "inference_tokens_read": inf.get("tokens_uncached"),
                "inference_tokens_read_cached": inf.get("tokens_cached"),
                "inference_flops": inf.get("flops_uncached"),
                "inference_flops_cached": inf.get("flops_cached"),
                "setx_evidence_flops_uncached_per_document":
                    inf.get("evidence_flops_uncached_per_document"),
                "setx_evidence_flops_cached_per_document":
                    inf.get("evidence_flops_cached_per_document"),
                "datastore": store,
            })
    return points


DOCRET_KEY = re.compile(r"^(?P<method>.+)_d(?P<docs>\d+)_E(?P<E>\d+)$")


def retrieval_online_flops(method: str, n_store: int, P: int, reader_cfg: dict[str, Any],
                           args: argparse.Namespace) -> float | None:
    dim = key_dimension(method, reader_cfg, args)
    if dim is None:
        return None
    searches = 2 if method.startswith("expand") else (0 if dim == 0 else 1)
    value = float(searches * 2 * dim * n_store)
    if method.startswith(("lm", "learned")):
        key_cfg = {"model": {
            "n_layer": args.key_layers, "n_head": 1, "d_head": args.lm_key_dim,
            "vocab_size": int(reader_cfg.get("model", {}).get("vocab_size", 7)),
        }}
        key_cost = base_forward_flops(key_cfg, P)
        if key_cost is not None:
            value += key_cost
    if method.startswith("learned"):
        # q MLP: (lm + ngram) -> hidden -> learned key.
        value += 2 * (args.lm_key_dim + args.ngram_dim) * args.learned_hidden
        value += 2 * args.learned_hidden * args.learned_dim
    return value


def docretrieval_points(path: Path, data: dict[str, Any], runs: dict[str, dict[str, Any]],
                        args: argparse.Namespace, root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    points, warnings = [], []
    P = int(data.get("P", 0))
    n_unseen = int(data.get("n_unseen_grammars", args.unseen_grammars))
    for model_name, rows in data.get("models", {}).items():
        run = runs.get(model_name)
        if run is None:
            warnings.append(f"{path.name}: config unavailable for reader {model_name}")
            continue
        cfg, doc = run["config"], run["mean_document_tokens"]
        if doc is None:
            continue
        token_bytes = 1 if int(cfg.get("model", {}).get("vocab_size", 256)) <= 256 else 2
        for key, metrics in rows.items():
            if key == "E0" and isinstance(metrics, dict):
                inf = reader_inference(cfg, 0, doc - 1, doc)
                points.append({
                    "source": "docretrieval",
                    "source_file": rel(path, root),
                    "model": model_name,
                    "arm": cfg.get("arm"),
                    "size": cfg.get("size"),
                    "trained_E": cfg.get("E"),
                    "test_E": 0,
                    "retrieval_method": "E0",
                    "distractor_documents": 0,
                    "condition": "E0",
                    "quality_metric": f"nll_after_prefix_{P}",
                    "quality_scope": f"unseen query targets after fixed prefix P={P}; no retrieval",
                    "unseen_leak_free_nll": metrics.get("nll_after_prefix"),
                    "quality_queries": int(data.get("n_queries", 0)),
                    "nonembedding_params": run["nonembedding_params"],
                    "training_tokens_read": run["training"]["tokens_read"],
                    "training_flops": run["training"]["flops"],
                    "inference_tokens_read": inf.get("tokens_uncached"),
                    "inference_tokens_read_cached": inf.get("tokens_cached"),
                    "reader_inference_flops": inf.get("flops_uncached"),
                    "retrieval_inference_flops": 0.0,
                    "inference_flops": inf.get("flops_uncached"),
                    "inference_flops_cached": inf.get("flops_cached"),
                    "setx_evidence_flops_uncached_per_document": None,
                    "setx_evidence_flops_cached_per_document": None,
                    "datastore": store_resources(0, doc, token_bytes, "E0", cfg, args),
                })
                continue
            match = DOCRET_KEY.match(key)
            if not match or not isinstance(metrics, dict):
                continue
            method, distract, evidence = match.group("method"), int(match.group("docs")), int(match.group("E"))
            if method in ("oracle", "random"):
                continue
            n_store = n_unseen * int(cfg.get("M", 32)) + distract
            inf = reader_inference(cfg, evidence, doc - 1, doc)
            retrieval = retrieval_online_flops(method, n_store, P, cfg, args)
            model_flops = inf.get("flops_uncached")
            total = None if model_flops is None or retrieval is None else model_flops + retrieval
            store = store_resources(n_store, doc, token_bytes, method, cfg, args)
            points.append({
                "source": "docretrieval",
                "source_file": rel(path, root),
                "model": model_name,
                "arm": cfg.get("arm"),
                "size": cfg.get("size"),
                "trained_E": cfg.get("E"),
                "test_E": evidence,
                "retrieval_method": method,
                "distractor_documents": distract,
                "condition": key,
                "quality_metric": f"nll_after_prefix_{P}",
                "quality_scope": f"unseen query targets after fixed retrieval prefix P={P}",
                "unseen_leak_free_nll": metrics.get("nll_after_prefix"),
                "quality_queries": int(data.get("n_queries", 0)),
                "nonembedding_params": run["nonembedding_params"],
                "training_tokens_read": run["training"]["tokens_read"],
                "training_flops": run["training"]["flops"],
                "inference_tokens_read": None if inf.get("tokens_uncached") is None
                    else inf["tokens_uncached"] + P,
                "inference_tokens_read_cached": None if inf.get("tokens_cached") is None
                    else inf["tokens_cached"] + P,
                "reader_inference_flops": model_flops,
                "retrieval_inference_flops": retrieval,
                "inference_flops": total,
                "inference_flops_cached": None if inf.get("flops_cached") is None or retrieval is None
                    else inf["flops_cached"] + retrieval,
                "setx_evidence_flops_uncached_per_document":
                    inf.get("evidence_flops_uncached_per_document"),
                "setx_evidence_flops_cached_per_document":
                    inf.get("evidence_flops_cached_per_document"),
                "datastore": store,
            })
    return points, warnings


def rerank_points(path: Path, data: dict[str, Any], runs: dict[str, dict[str, Any]],
                  args: argparse.Namespace, root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    points, warnings = [], []
    config = data.get("config", {})
    evidence = int(config.get("E", 0))
    reranker_name = config.get("reranker")
    reranker = runs.get(reranker_name)
    total_queries = max(1, int(data.get("n_queries", config.get("n_queries", 1))))
    for distract_key, drow in data.get("stores", {}).items():
        try:
            distract = int(distract_key)
        except ValueError:
            continue
        prefixes = drow.get("prefixes", {})
        for method, models in drow.get("refreshed", {}).items():
            for model_name, metrics in models.items():
                run = runs.get(model_name)
                if run is None:
                    warnings.append(f"{path.name}: config unavailable for reader {model_name}")
                    continue
                cfg, doc = run["config"], run["mean_document_tokens"]
                if doc is None:
                    continue
                token_bytes = 1 if int(cfg.get("model", {}).get("vocab_size", 256)) <= 256 else 2
                n_unseen = args.unseen_grammars
                n_store = n_unseen * int(cfg.get("M", 32)) + distract
                final = reader_inference(cfg, evidence, doc - 1, doc)
                total_flops, total_reads = 0.0, 0.0
                possible = True
                for p_key, prow in prefixes.items():
                    if method not in prow.get("methods", {}):
                        continue
                    active = int(prow.get("n_queries", total_queries))
                    weight = active / total_queries
                    P = int(p_key)
                    search = retrieval_online_flops(method, n_store, P, cfg, args)
                    final_flops = final.get("flops_uncached")
                    if search is None or final_flops is None:
                        possible = False
                    else:
                        cost = search + final_flops
                        rerank_match = re.match(r"rerank_R(\d+)$", method)
                        if rerank_match:
                            if reranker is None:
                                possible = False
                            else:
                                R = int(rerank_match.group(1))
                                rr_cfg = reranker["config"]
                                rr_doc = reranker["mean_document_tokens"] or doc
                                rr = reader_inference(rr_cfg, 1, doc - 1, rr_doc)
                                if rr.get("flops_uncached") is None:
                                    possible = False
                                else:
                                    cost += R * rr["flops_uncached"]
                                    total_reads += weight * R * float(rr.get("tokens_uncached") or 0)
                        total_flops += weight * cost
                    total_reads += weight * (float(final.get("tokens_uncached") or 0) + P)
                store = store_resources(n_store, doc, token_bytes, method, cfg, args)
                points.append({
                    "source": "rerank",
                    "source_file": rel(path, root),
                    "model": model_name,
                    "arm": cfg.get("arm"),
                    "size": cfg.get("size"),
                    "trained_E": cfg.get("E"),
                    "test_E": evidence,
                    "retrieval_method": method,
                    "distractor_documents": distract,
                    "condition": f"{method}_d{distract}_refreshed",
                    "quality_metric": f"nll_after_prefix_{min(map(int, prefixes))}",
                    "quality_scope": (f"unseen query targets after P={min(map(int, prefixes))}; "
                                      "retrieval refreshed at each later prefix"),
                    "unseen_leak_free_nll": metrics.get("nll"),
                    "quality_tokens": metrics.get("n_tokens"),
                    "quality_queries": total_queries,
                    "nonembedding_params": run["nonembedding_params"],
                    "training_tokens_read": run["training"]["tokens_read"],
                    "training_flops": run["training"]["flops"],
                    "inference_tokens_read": total_reads,
                    "inference_flops": total_flops if possible else None,
                    "inference_flops_cached": None,
                    "setx_evidence_flops_uncached_per_document":
                        final.get("evidence_flops_uncached_per_document"),
                    "setx_evidence_flops_cached_per_document":
                        final.get("evidence_flops_cached_per_document"),
                    "datastore": store,
                })
    return points, warnings


def iso_quality(points: list[dict[str, Any]], ladder_sizes: list[str],
                min_distractors: int = 524_288, min_queries: int = 512) -> list[dict[str, Any]]:
    """Match each E=0 rung to the smallest retrieved reader at a realistic store size."""
    baselines: dict[str, dict[str, Any]] = {}
    # Prefer the post-prefix baseline because it has exactly the same scoring
    # scope as document-retrieval candidates. Fall back to full-query NLL.
    for point in points:
        if point.get("source") != "docretrieval" or point.get("condition") != "E0":
            continue
        if point.get("trained_E") != 0 or point.get("arm") != "prefix":
            continue
        size = point.get("size")
        old = baselines.get(size)
        if old is None or (point.get("nonembedding_params") or math.inf) < (
                old.get("nonembedding_params") or math.inf):
            baselines[size] = point
    for point in points:
        if point.get("source") != "oracle_run" or point.get("test_E") != 0:
            continue
        if point.get("trained_E") != 0 or point.get("arm") != "prefix":
            continue
        size = point.get("size")
        baselines.setdefault(size, point)
    candidates = [
        p for p in points
        if p.get("source") in ("docretrieval", "rerank")
        and p.get("retrieval_method") != "E0"
        and (p.get("trained_E") or 0) > 0
        and p.get("unseen_leak_free_nll") is not None
        and p.get("nonembedding_params") is not None
        and int(p.get("distractor_documents", 0)) >= min_distractors
        and int(p.get("quality_queries", 512)) >= min_queries
    ]
    rows = []
    for size in ladder_sizes:
        base = baselines.get(size)
        if base is None:
            rows.append({
                "ladder_size": size, "status": "unavailable",
                "reason": "completed prefix E=0 result unavailable",
                "target_nll": None, "reader": None,
            })
            continue
        target = float(base["unseen_leak_free_nll"])
        target_flops = base.get("inference_flops")
        same_scope = [p for p in candidates if p.get("quality_metric") == base.get("quality_metric")]
        eligible = same_scope or candidates
        reached = [p for p in eligible if float(p["unseen_leak_free_nll"]) <= target]
        reached.sort(key=lambda p: (
            p["nonembedding_params"],
            p.get("inference_flops") if p.get("inference_flops") is not None else math.inf,
            p.get("datastore", {}).get("bytes")
            if p.get("datastore", {}).get("bytes") is not None else math.inf,
        ))
        if not reached:
            rows.append({
                "ladder_size": size, "status": "not_reached", "reason": None,
                "baseline": base["model"], "target_nll": target, "reader": None,
                "target_inference_flops": target_flops,
            })
            continue
        equal_flops = [p for p in reached if target_flops is not None
                       and p.get("inference_flops") is not None
                       and p["inference_flops"] <= target_flops]
        best = (equal_flops or reached)[0]
        rows.append({
            "ladder_size": size,
            "status": "matched" if equal_flops else "matched_more_flops",
            "baseline": base["model"],
            "target_nll": target,
            "target_inference_flops": target_flops,
            "target_scope": base["quality_scope"],
            "reader": best["model"],
            "reader_nll": best["unseen_leak_free_nll"],
            "reader_scope": best["quality_scope"],
            "scope_match": best.get("quality_metric") == base.get("quality_metric"),
            "source": best["source"],
            "condition": best["condition"],
            "reader_nonembedding_params": best["nonembedding_params"],
            "reader_inference_flops": best.get("inference_flops"),
            "equal_or_lower_inference_flops": bool(equal_flops),
            "reader_datastore_bytes": best.get("datastore", {}).get("bytes"),
        })
    return rows


def make_figure(points: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        ("nonembedding_params", "non-embedding parameters", "log"),
        ("training_flops", "training FLOPs", "log"),
        ("inference_flops", "inference FLOPs / query", "log"),
        ("datastore.bytes", "datastore bytes (raw + retrieval index)", "symlog"),
    ]
    styles = {
        "oracle_run": ("o", "#377eb8", "oracle / E=0 runs"),
        "docretrieval": ("^", "#e41a1c", "document retrieval"),
        "rerank": ("D", "#984ea3", "refreshed / reranked"),
    }
    for ax, (field, xlabel, scale) in zip(axes.flat, panels):
        for source, (marker, color, label) in styles.items():
            xs, ys = [], []
            for point in points:
                if point.get("source") != source:
                    continue
                value: Any = point
                for part in field.split("."):
                    value = value.get(part) if isinstance(value, dict) else None
                quality = point.get("unseen_leak_free_nll")
                if value is not None and quality is not None and value >= 0:
                    xs.append(value)
                    ys.append(quality)
            if xs:
                ax.scatter(xs, ys, marker=marker, color=color, s=28, alpha=0.7,
                           edgecolors="none", label=label)
        ax.set_xscale(scale)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("unseen leak-free NLL (nats/token)")
        ax.grid(True, which="both", alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
                   ncol=len(handles), frameon=False)
    fig.suptitle("Evidence scaling (all reader and evidence tokens counted)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def print_iso(rows: list[dict[str, Any]]) -> None:
    print("iso-quality: smallest retrieved reader at or below each E0 rung")
    print(f"{'rung':>6}  {'target':>9}  {'status':<12}  {'reader / condition'}")
    for row in rows:
        target = "NA" if row.get("target_nll") is None else f"{row['target_nll']:.4f}"
        detail = row.get("reason") or (
            f"{row.get('reader')} / {row.get('condition')}" if row.get("reader") else "NA")
        print(f"{row['ladder_size']:>6}  {target:>9}  {row['status']:<12}  {detail}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--runs", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--figure", type=Path, default=None)
    p.add_argument("--docretrieval-glob", default="docretrieval*.json")
    p.add_argument("--rerank-glob", default="*rerank*.json")
    p.add_argument("--ladder-sizes", nargs="+", default=list(DEFAULT_LADDER))
    p.add_argument("--unseen-grammars", type=int, default=128)
    p.add_argument("--ngram-dim", type=int, default=512)
    p.add_argument("--learned-dim", type=int, default=128)
    p.add_argument("--learned-hidden", type=int, default=512)
    p.add_argument("--lm-key-dim", type=int, default=128)
    p.add_argument("--key-layers", type=int, default=6)
    p.add_argument("--key-bytes", type=int, default=2, help="bytes per retrieval-key component")
    p.add_argument("--cache-bytes", type=int, default=2, help="bytes per cached setx K/V component")
    p.add_argument("--iso-min-distractors", type=int, default=524_288,
                   help="minimum distractor documents for an iso-quality candidate")
    p.add_argument("--iso-min-queries", type=int, default=512,
                   help="minimum evaluation queries for an iso-quality candidate")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    root = args.root.resolve()
    runs_dir = (args.runs or root / "runs").resolve()
    out_path = (args.out or root / "analysis" / "evidence_scaling.json").resolve()
    fig_path = (args.figure or root / "analysis" / "figs" / "evidence_scaling.png").resolve()

    runs, inputs, warnings = collect_runs(runs_dir, root)
    keydistill, keydistill_inputs, keydistill_warnings = collect_keydistill(runs_dir, root)
    inputs.extend(keydistill_inputs)
    warnings.extend(keydistill_warnings)
    points = oracle_points(runs, args)
    doc_files = sorted(Path(p) for p in glob.glob(str(runs_dir / args.docretrieval_glob)))
    rerank_files = sorted(Path(p) for p in glob.glob(str(runs_dir / args.rerank_glob)))
    # A broad rerank glob may overlap a user-named docretrieval file.
    rerank_files = [p for p in rerank_files if p not in doc_files]
    for path in doc_files:
        try:
            data = load_json(path)
            new, extra = docretrieval_points(path, data, runs, args, root)
            points.extend(new)
            warnings.extend(extra)
            inputs.append(rel(path, root))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            warnings.append(f"{path.name}: {exc}")
    for path in rerank_files:
        try:
            data = load_json(path)
            if "stores" not in data:
                continue
            new, extra = rerank_points(path, data, runs, args, root)
            points.extend(new)
            warnings.extend(extra)
            inputs.append(rel(path, root))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            warnings.append(f"{path.name}: {exc}")

    points.sort(key=lambda p: (
        p.get("source", ""), SIZE_RANK.get(p.get("size"), 999), p.get("model", ""),
        p.get("condition", ""),
    ))
    iso = iso_quality(points, args.ladder_sizes, args.iso_min_distractors, args.iso_min_queries)
    formulas = {
        "flop_convention": "multiply-add=2 FLOPs; training FLOPs=3*forward FLOPs",
        "base_forward": "2*L*12*d^2*T + 2*L*T^2*d + 2*V*d*T",
        "training_tokens_prefix": "steps*batch*mean_E[((E+1)*mean_full_doc_tokens)-1]",
        "training_tokens_setx": "steps*batch*mean_E[(mean_full_doc_tokens-1)+E*mean_full_doc_tokens]",
        "setx_uncached_evidence_document":
            "base forward through L-1 layers + per-layer K/V projection + query cross-attention increment",
        "setx_cached_evidence_document":
            "query cross-attention increment only; cached K/V storage=2*L*d*T*cache_bytes",
        "pfn2_evidence_set":
            "evidence decoder + per-document latent summarization + set self-attention + reader K/V projection",
        "raw_datastore":
            "document_tokens*token_bytes + int64 offsets + int32 grammar ids",
        "retrieval_index": "store_documents*key_dimension*key_bytes",
        "retrieval_search": "2*store_documents*key_dimension per exact dot-product search",
        "distilled_key_index": "store_documents*128*2 bytes",
        "distilled_key_search": "2*store_documents*128 FLOPs per query or refresh",
    }
    output = finite({
        "schema_version": 1,
        "inputs": sorted(set(inputs)),
        "warnings": sorted(set(warnings)),
        "assumptions": {
            "ladder_sizes": args.ladder_sizes,
            "unseen_grammars": args.unseen_grammars,
            "ngram_key_dimension": args.ngram_dim,
            "learned_key_dimension": args.learned_dim,
            "lm_key_dimension": args.lm_key_dim,
            "distilled_key_dimension": DISTILLED_KEY_DIM,
            "distilled_key_component_bytes": DISTILLED_KEY_BYTES,
            "key_component_bytes": args.key_bytes,
            "setx_cache_component_bytes": args.cache_bytes,
            "iso_min_distractor_documents": args.iso_min_distractors,
            "iso_min_evaluation_queries": args.iso_min_queries,
            "document_length": "pool_tokens/pool_docs; query input excludes final target, evidence includes full document",
            "iso_quality_note":
                "Only candidates at or above iso_min_distractor_documents count. "
                "Post-prefix E0 targets and candidates are preferred so scored tokens match. "
                "Full-query E0 and other leak-free scopes are fallbacks; scope_match records this.",
        },
        "formulas": formulas,
        "runs": [{
            "name": run["name"],
            "arm": run["config"].get("arm"),
            "size": run["config"].get("size"),
            "trained_E": run["config"].get("E"),
            "trained_E_min": run["config"].get("emin"),
            "nonembedding_params": run["nonembedding_params"],
            "mean_document_tokens": run["mean_document_tokens"],
            "training": run["training"],
        } for run in sorted(runs.values(), key=lambda r: r["name"])],
        "keydistill": keydistill,
        "points": points,
        "iso_quality": iso,
        "outputs": {
            "json": rel(out_path, root),
            "figure": rel(fig_path, root),
        },
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(output, f, indent=1, allow_nan=False)
        f.write("\n")
    make_figure(points, fig_path)
    print(f"read {len(runs)} completed evidence runs, {len(doc_files)} docretrieval files, "
          f"{len(rerank_files)} rerank files")
    print(f"wrote {out_path} ({len(points)} points)")
    print(f"wrote {fig_path}")
    print_iso(iso)
    if warnings:
        print(f"{len(set(warnings))} unavailable/invalid inputs recorded in JSON")
    return output


if __name__ == "__main__":
    main()
