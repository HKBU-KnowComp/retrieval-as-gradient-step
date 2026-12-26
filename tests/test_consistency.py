import numpy as np
import pytest
import torch

from npscale.cfg import Grammar
from npscale.datastore import Corpus, ChunkIndex, retrieve_for_batch
from npscale.data import make_batch
from npscale.model import GPT, GPTConfig, block_memory


def _corpus(n=200):
    g = Grammar.from_physics_json("cfg3b")
    return Corpus.build([g], np.zeros(n, dtype=int), np.random.default_rng(0))


def test_incremental_matches_full():
    torch.manual_seed(0)
    c = _corpus()
    sp = c.sp
    idx = ChunkIndex(c, key_len=32, stride=16, value_len=64)
    for pos, cca in [("rope", []), ("abs", []), ("rope", [1, 3]), ("abs", [1, 3])]:
        for set_mode in ["set", "concat"]:
            cfg = GPTConfig(vocab_size=sp["n_tokens"], n_layer=4, n_head=2, d_head=16, pos=pos, cca_layers=cca,
                            pad_id=sp["pad"], set_mode=set_mode)
            m = GPT(cfg).cuda().eval()
            x, off, gid = make_batch(c, np.arange(4), "cuda")
            x = x[:, :129]
            neigh, _ = retrieve_for_batch(idx, x, 3, "L2", 32, q_doc=torch.arange(4).cuda(), q_off=off)
            with torch.no_grad():
                full = m(x, neighbors=neigh if cca else None).float()
                mem = m.encode_neighbors(neigh) if cca else None
                cache = [dict() for _ in range(cfg.n_layer)]
                outs = []
                for b in range(4):  # first two blocks prefilled block-wise, then token by token
                    if b < 2:
                        lg, _ = m.step(x[:, b * 32:(b + 1) * 32], b * 32, cache, block_memory(mem, b, 4) if cca else None)
                        outs.append(lg)
                    else:
                        for t in range(b * 32, (b + 1) * 32):
                            lg, _ = m.step(x[:, t:t + 1], t, cache, block_memory(mem, b, 4) if cca else None)
                            outs.append(lg)
                inc = torch.cat(outs, 1).float()
            err = (inc - full[:, :128]).abs().max().item()
            assert err < 1e-3, (pos, cca, set_mode, err)


def test_set_mode_is_permutation_invariant():
    torch.manual_seed(0)
    c = _corpus()
    sp = c.sp
    idx = ChunkIndex(c, key_len=32, stride=16, value_len=64)
    cfg = GPTConfig(vocab_size=sp["n_tokens"], n_layer=4, n_head=2, d_head=16, cca_layers=[1, 3], pad_id=sp["pad"])
    m = GPT(cfg).cuda().eval()
    x, off, _ = make_batch(c, np.arange(4), "cuda")
    neigh, _ = retrieve_for_batch(idx, x[:, :-1], 3, "L2", 32, q_doc=torch.arange(4).cuda(), q_off=off)
    with torch.no_grad():
        a = m(x[:, :-1], neighbors=neigh)
        b = m(x[:, :-1], neighbors=neigh[:, :, [2, 0, 1]])
    assert (a - b).abs().max().item() < 1e-4


@pytest.mark.parametrize("arm", ["setx", "pfn2"])
def test_deep_set_evidence(arm):
    """setx / pfn2 arms: invariant to evidence order, independent of evidence padding, incremental == full."""
    from npscale.evidence import build_model, build_inputs, Evidence, choose_evidence
    torch.manual_seed(0)
    c = _corpus(60)
    m = build_model(arm, "0.1M", c.sp["n_tokens"], c.sp["pad"]).cuda().eval()
    src = Evidence(c)
    ids = np.arange(4)
    ev = choose_evidence(c, ids, src, 3, 0, exclude_self=True)
    x, tm, neigh = build_inputs(arm, c, ids, ev, c, "cuda")
    with torch.no_grad():
        a = m(x[:, :-1], neighbors=neigh)
        b = m(x[:, :-1], neighbors=neigh[:, :, [2, 0, 1]])
        wide = torch.nn.functional.pad(neigh, (0, 17), value=c.sp["pad"])
        w = m(x[:, :-1], neighbors=wide)
        mem = m.encode_neighbors(neigh)
        cache = [dict() for _ in range(m.cfg.n_layer)]
        lg0, _ = m.step(x[:, :40], 0, cache, mem)
        lg1, _ = m.step(x[:, 40:41], 40, cache, mem)
    assert (a - b).abs().max().item() < 1e-4
    assert (a - w).abs().max().item() < 1e-4
    assert (torch.cat([lg0, lg1], 1) - a[:, :41]).abs().max().item() < 1e-3
    assert not tm[:, x.shape[1] - 1:].any()


def test_pfn2_shared_sets():
    """pfn2 training: one context encoding shared by nq queries == each query encoding the context itself."""
    from npscale.evidence import build_model, build_inputs, Evidence, sample_sets, set_parts, set_loss
    torch.manual_seed(0)
    c = _corpus(60)
    m = build_model("pfn2", "0.1M", c.sp["n_tokens"], c.sp["pad"]).cuda().eval()
    src = Evidence(c)
    ctx, qry = sample_sets(src, 3, 4, 2, np.random.default_rng(0))
    for q, e in zip(qry, ctx):
        assert not set(q) & set(e)
    (x, tm, neigh), = set_parts(c, ctx, qry, 4, 2, 10 ** 9, "cuda")
    with torch.no_grad():
        lp, nll = set_loss(m, x, tm, neigh, 2, True)
        qi = np.concatenate(qry)
        x2, tm2, n2 = build_inputs("pfn2", c, qi, [e for e in ctx for _ in range(2)], c, "cuda")
        ref = -torch.nn.functional.cross_entropy(m(x2[:, :-1], neighbors=n2).float().transpose(1, 2),
                                                 x2[:, 1:], reduction="none") * tm2
    assert (lp - ref).abs().max().item() < 2e-2
    assert nll.shape == (12, neigh.shape[-1] - 1) and torch.isfinite(nll).all()


def test_setx_context_loss_and_mixed_evidence():
    """setx can reuse one deep evidence encoding for query and context losses; mixed evidence has
    distinct query ids, the requested size, and a variable number of correct documents."""
    from npscale.evidence import Evidence, build_inputs, build_model, forward_lp_ctx, mixed_evidence
    torch.manual_seed(0)
    c = _corpus(60)
    # Give the corpus three artificial groups so the mixed-evidence invariants can be exercised.
    c.gid = np.repeat(np.arange(3), 20)
    c.grammars = [c.grammars[0]] * 3
    src = Evidence(c)
    nn = np.stack([np.roll(np.arange(c.n_docs), -i)[1:17] for i in range(c.n_docs)])
    ids = np.array([0, 20, 40])
    ev = mixed_evidence(c, ids, src, 4, np.random.default_rng(0), nn)
    assert all(len(e) == 4 and i not in e for i, e in zip(ids, ev))
    m = build_model("setx", "0.1M", c.sp["n_tokens"], c.sp["pad"]).cuda().eval()
    x, tm, neigh = build_inputs("setx", c, ids, ev, c, "cuda")
    with torch.no_grad():
        lp, nll = forward_lp_ctx(m, x, tm, neigh, True)
        ref = forward_lp_ctx(m, x, tm, neigh, False)[0]
    assert (lp - ref).abs().max().item() < 2e-2
    assert nll.shape == (len(ids) * 4, neigh.shape[-1] - 1)
    assert torch.isfinite(nll).all()


def test_left_padded_step():
    """Batched generation with left padding (key_valid) matches unpadded decoding (RoPE)."""
    torch.manual_seed(0)
    c = _corpus(10)
    cfg = GPTConfig(vocab_size=c.sp["n_tokens"], n_layer=3, n_head=2, d_head=16, pad_id=c.sp["pad"])
    m = GPT(cfg).cuda().eval()
    seqs = [torch.as_tensor(c.doc(i)[:n].astype(np.int64)).cuda() for i, n in [(0, 50), (1, 37)]]
    L = 50
    x = torch.full((2, L), c.sp["pad"], dtype=torch.long, device="cuda")
    valid = torch.zeros(2, L, dtype=torch.bool, device="cuda")
    for b, s in enumerate(seqs):
        x[b, L - len(s):] = s
        valid[b, L - len(s):] = True
    with torch.no_grad():
        cache = [dict() for _ in range(3)]
        lg, _ = m.step(x, 0, cache, key_valid=valid)
        nxt = torch.tensor([[1], [2]], device="cuda")
        lg2, _ = m.step(nxt, L, cache, key_valid=torch.cat([valid, torch.ones(2, 1, dtype=torch.bool, device="cuda")], 1))
        for b, s in enumerate(seqs):
            ref = m(torch.cat([s, nxt[b]])[None])
            assert (ref[0, -2] - lg[b, -1]).abs().max().item() < 1e-3
            assert (ref[0, -1] - lg2[b, -1]).abs().max().item() < 1e-3


def test_leakage_levels():
    c = _corpus()
    idx = ChunkIndex(c, key_len=32, stride=16, value_len=64)
    x, off, _ = make_batch(c, np.arange(8), "cuda")
    q_doc = torch.arange(8).cuda()
    _, cid0 = retrieve_for_batch(idx, x[:, :-1], 4, "L0", 32, q_doc=q_doc, q_off=off)
    _, cid2 = retrieve_for_batch(idx, x[:, :-1], 4, "L2", 32, q_doc=q_doc, q_off=off)
    _, cid1 = retrieve_for_batch(idx, x[:, :-1], 4, "L1", 32, q_doc=q_doc, q_off=off)
    live0, live2 = cid0 >= 0, cid2 >= 0
    same0 = (idx.cdoc[cid0.clamp(min=0)] == q_doc[:, None, None]) & live0
    same2 = (idx.cdoc[cid2.clamp(min=0)] == q_doc[:, None, None]) & live2
    assert same0.float().mean() > 0.2      # L0 retrieves the query's own document (exact key match)
    assert same2.sum() == 0                 # L2 never does
    # L1: same-document chunks never overlap the target block
    B, nb, k = cid1.shape
    for b in range(B):
        for j in range(1, nb):
            for c_ in cid1[b, j].tolist():
                if c_ >= 0 and idx.cdoc[c_].item() == b:
                    vs = idx.start[c_].item()
                    t0 = off[b].item() + j * 32
                    assert not (vs < t0 + 32 and vs + 64 > t0)
