"""Experiment groups (run name -> train argv). All runs: 20k steps x 96 documents, 100k-document corpus."""

STEPS = 20000
N_DOCS = 100000
TRAIN = ["python", "-m", "npscale.train"]
PFN = ["--arm", "cca", "--set_mode", "set", "--leak", "L2", "--k", "4", "--kmin", "1", "--ndrop", "0.1", "--noise", "0.1"]
RETRO = ["--arm", "cca", "--set_mode", "concat", "--leak", "L0", "--k", "4"]
LADDER = ["0.1M", "0.4M", "1.3M", "6M", "18M", "86M"]
META_K = [4, 16, 64, 256, 1024, 4096]


def run(name, *args, spec="single:cfg3f", n_docs=N_DOCS, steps=STEPS, size="1.3M"):
    return name, TRAIN + ["--name", name, "--spec", spec, "--n_docs", str(n_docs), "--steps", str(steps),
                          "--size", size] + list(args)


def ladder():
    for g in ["cfg3b", "cfg3f"]:
        for pos in ["rope", "abs"]:
            for s in LADDER:
                yield run(f"ladder_{g}_{pos}_{s}", "--arm", "param", "--pos", pos, "--probe", spec=f"single:{g}", size=s)


def pfn_single():
    for s in LADDER[:5]:
        yield run(f"pfn_cfg3f_{s}", *PFN, "--probe", size=s)
    for s in ["0.4M", "1.3M", "6M"]:
        yield run(f"retro_cfg3f_{s}", *RETRO, size=s)
    yield run("pfn_cfg3b_1.3M", *PFN, spec="single:cfg3b")


def d4_leak():
    for lv in ["L0", "L1", "L2", "L3"]:
        yield run(f"d4_{lv}_cfg3f_1.3M", "--arm", "cca", "--set_mode", "set", "--leak", lv, "--k", "4")


def ablate():
    yield run("abl_concat_cfg3f_1.3M", "--arm", "cca", "--set_mode", "concat", "--leak", "L2", "--k", "4",
              "--kmin", "1", "--ndrop", "0.1", "--noise", "0.1")
    yield run("abl_L0_cfg3f_1.3M", "--arm", "cca", "--set_mode", "set", "--leak", "L0", "--k", "4",
              "--kmin", "1", "--ndrop", "0.1", "--noise", "0.1")
    yield run("abl_randomret_cfg3f_1.3M", *PFN, "--mode", "random")


def d5_meta():
    for K in META_K:
        spec = f"meta:{K}:{N_DOCS // K}:0"
        yield run(f"meta{K}_param_1.3M", "--arm", "param", spec=spec)
        yield run(f"meta{K}_pfn_1.3M", *PFN, spec=spec)
    yield run("meta256_pfnoracle_1.3M", *PFN, "--mode", "oracle", spec="meta:256:390:0")
    yield run("meta256_retro_1.3M", *RETRO, spec="meta:256:390:0")


def e3_mix():
    for K in [16, 256]:
        for s in ["0.4M", "1.3M", "6M"]:
            spec = f"mix:{K}:1.0:0"
            yield run(f"mix{K}_param_{s}", "--arm", "param", spec=spec, size=s)
            yield run(f"mix{K}_pfn_{s}", *PFN, spec=spec, size=s)


def dstore():
    for n in [10000, 30000, 300000]:
        yield run(f"mix256_param_1.3M_n{n}", "--arm", "param", spec="mix:256:1.0:0", n_docs=n)
        yield run(f"mix256_pfn_1.3M_n{n}", *PFN, spec="mix:256:1.0:0", n_docs=n)


def pfn_ctx():
    """PFN-LM v1: contextual LM-state keys from a frozen same-size GPT (the D1 fix for n-gram keys)."""
    for s in ["0.4M", "1.3M", "6M"]:
        km = f"ladder_cfg3f_rope_{s}"
        n, argv = run(f"pfnctx_cfg3f_{s}", *PFN, "--key_model", km, size=s)
        yield n, argv, f"runs/{n}/results.json", f"runs/{km}/results.json"
    n, argv = run("pfnctx_noaug_cfg3f_1.3M", "--arm", "cca", "--set_mode", "set", "--leak", "L2", "--k", "4",
                  "--key_model", "ladder_cfg3f_rope_1.3M")
    yield n, argv, f"runs/{n}/results.json", "runs/ladder_cfg3f_rope_1.3M/results.json"
    for spec, base, km in [("meta:256:390:0", "meta256", "meta256_param_1.3M"), ("mix:256:1.0:0", "mix256", "mix256_param_1.3M")]:
        n, argv = run(f"{base}_pfnctx_1.3M", *PFN, "--key_model", km, spec=spec)
        yield n, argv, f"runs/{n}/results.json", f"runs/{km}/results.json"


def evidence():
    """Oracle evidence (same-grammar documents, never the query) on a 16384-grammar pool: does the model
    infer the grammar from E evidence documents? prefix = in-context, setx = deep set cross-attention."""
    EV = ["python", "-m", "npscale.evidence"]
    for size, Es in [("1.3M", [0, 1, 4, 16]), ("6M", [0, 4])]:
        for arm in ["prefix", "setx"]:
            for E in Es:
                if arm == "prefix" or E or size == "1.3M":
                    n = f"ev_{arm}_E{E}_{size}"
                    yield n, EV + ["--name", n, "--arm", arm, "--E", str(E), "--size", size]
    n = "ev_setx_E1-16_1.3M"
    yield n, EV + ["--name", n, "--arm", "setx", "--E", "16", "--emin", "1", "--size", "1.3M"]
    # pfn2: per-document summaries + set attention, nq=4 queries per evidence set
    for E, emin, ctx in [(0, 0, 0), (4, 4, 0), (16, 16, 0), (16, 16, 1), (16, 1, 1)]:
        n = f"ev_pfn2_E{E if emin == E else f'{emin}-{E}'}{'_ctx' if ctx else ''}_1.3M"
        yield n, EV + ["--name", n, "--arm", "pfn2", "--E", str(E), "--emin", str(emin),
                       "--ctx_loss", str(ctx), "--size", "1.3M"]


def evidence_ret():
    """setx trained on n-gram document-retrieved evidence instead of oracle evidence (realistic PFN-LM v2),
    then all evidence models evaluated with real retrieval against a datastore with distractors."""
    EV = ["python", "-m", "npscale.evidence", "--arm", "setx", "--size", "1.3M", "--retrieved"]
    names = []
    for E, emin in [(4, 4), (8, 0)]:
        n = f"ev_setx_ret_E{E if emin == E else f'{emin}-{E}'}_1.3M"
        names.append(n)
        yield n, EV + ["--name", n, "--E", str(E), "--emin", str(emin)]
    models = names + ["ev_setx_E4_1.3M", "ev_setx_E1-16_1.3M", "ev_setx_E1_1.3M"]
    yield "docretrieval_ret", ["python", "-u", "-m", "npscale.docretrieval", "--models"] + models + \
        ["--E", "1", "4", "8", "16", "--out", "runs/docretrieval_ret.json"], "runs/docretrieval_ret.json", \
        [f"runs/{m}/results.json" for m in models]


def evidence_gap():
    """Readers designed to retain oracle-evidence gains while tolerating wrong retrieved documents."""
    EV = ["python", "-m", "npscale.evidence", "--arm", "setx", "--size", "1.3M"]
    specs = [
        ("ev_setx_ctx_E4_1.3M", ["--E", "4", "--ctx_loss", "1"]),
        ("ev_setx_mix_E4_1.3M", ["--E", "4", "--evidence_mix"]),
        ("ev_setx_mix_E1-8_ctx_1.3M",
         ["--E", "8", "--emin", "1", "--evidence_mix", "--ctx_loss", "1"]),
        # The winning evaluator refreshes and reranks longer prefixes; P=128 n-gram retrieval is the
        # affordable training-time approximation (0.49 precision@4 at the full 524k-distractor store).
        ("ev_setx_retP128_E4_1.3M",
         ["--E", "4", "--retrieved", "--retrieval_prefix", "128"]),
    ]
    for n, extra in specs:
        yield n, EV + ["--name", n] + extra


def evidence_ladder():
    """Fair evidence comparison: fill the E=0 parametric ladder and a retrieved-prefix baseline."""
    EV = ["python", "-m", "npscale.evidence"]
    for size in ["0.4M", "18M"]:
        n = f"ev_prefix_E0_{size}"
        yield n, EV + ["--name", n, "--arm", "prefix", "--E", "0", "--size", size]
    n = "ev_prefix_ret_E4_1.3M"
    yield n, EV + ["--name", n, "--arm", "prefix", "--E", "4", "--size", "1.3M", "--retrieved"]
    for size in ["1.3M", "6M"]:
        run = f"ev_prefix_E0_{size}"
        yield f"knn_{run}", ["python", "-m", "npscale.evidence_knn", "--run", run], \
            f"runs/{run}/knn_evidence.json", f"runs/{run}/results.json"


def retrieval_gap():
    """Evaluation-only retrieval improvements on 128 queries before the full reader sweep."""
    yield "rerank", ["python", "-u", "-m", "npscale.rerank", "--n_queries", "128",
                     "--out", "runs/rerank.json"], "runs/rerank.json", \
        ["runs/ev_setx_E4_1.3M/results.json", "runs/ev_setx_ret_E4_1.3M/results.json"]


def evidence_diag():
    """Missing D2/D3 and memorization diagnostics with fixed oracle evidence."""
    yield "evidence_diag", ["python", "-u", "-m", "npscale.evidence_diag",
                            "--out", "runs/evidence_diag.json"], "runs/evidence_diag.json", \
        ["runs/ev_setx_E4_1.3M/results.json", "runs/ev_prefix_E0_1.3M/results.json"]


def evidence_followup():
    """Evaluate the gap-closing readers on graded wrong evidence and the winning retriever."""
    models = ["ev_setx_ctx_E4_1.3M", "ev_setx_mix_E4_1.3M",
              "ev_setx_mix_E1-8_ctx_1.3M", "ev_setx_retP128_E4_1.3M"]
    req = [f"runs/{m}/results.json" for m in models]
    yield "theory_gap_mix", ["python", "-u", "-m", "npscale.theory", "mix", "--models"] + models + \
        ["--out", "runs/theory_gap_mix.json"], "runs/theory_gap_mix.json", req
    yield "rerank_gapreaders", ["python", "-u", "-m", "npscale.rerank", "--n_queries", "512",
                                "--models"] + models + ["--out", "runs/rerank_gapreaders.json"], \
        "runs/rerank_gapreaders.json", req


def diagnose():
    """kNN-LM / RAG / key-space diagnostics on parametric runs, set-scaling (D6) on PFN runs.
    Entries: (job name, argv, done marker, prerequisite) relative to the repo root."""
    DG = ["python", "-m", "npscale.diagnose", "--run"]
    param_runs = [f"ladder_cfg3f_rope_{s}" for s in LADDER[:5]] + ["ladder_cfg3b_rope_1.3M"] + \
                 [f"meta{K}_param_1.3M" for K in META_K] + [f"mix{K}_param_1.3M" for K in [16, 256]]
    for r in param_runs:
        yield f"diag_{r}", DG + [r, "--what", "knn", "rag", "d1"], f"runs/{r}/diagnose.json", f"runs/{r}/results.json"
    for r in [f"pfn_cfg3f_{s}" for s in LADDER[:5]] + ["meta256_pfn_1.3M", "mix256_pfn_1.3M"]:
        yield f"diag_{r}", DG + [r, "--what", "d6"], f"runs/{r}/diagnose.json", f"runs/{r}/results.json"


def real():
    RTT = ["python", "-m", "npscale.realtext", "train"]
    ready = "data/rt/train_8gram_bits.npy"
    for s in ["r20M", "r40M", "r85M"]:
        n = f"rt_param_{s}"
        yield n, RTT + ["--name", n, "--arm", "param", "--size", s], f"runs/{n}/results.json", ready
    for s in ["r20M", "r40M"]:
        n = f"rt_pfn_{s}"
        yield n, RTT + ["--name", n, "--arm", "cca", "--size", s], f"runs/{n}/results.json", ready
    n = "rt_setx_r20M"
    yield n, RTT + ["--name", n, "--arm", "setx", "--size", "r20M", "--E", "4",
                    "--evidence_len", "256", "--retrieval_prefix", "64", "--expansion", "4"], \
        f"runs/{n}/results.json", ready
    n = "rt_retro_r20M"
    yield n, RTT + ["--name", n, "--arm", "cca", "--size", "r20M", "--set_mode", "concat", "--leak", "L0",
                    "--kmin", "4", "--ndrop", "0", "--noise", "0"], f"runs/{n}/results.json", ready
    for s in ["r20M", "r40M"]:
        r = f"rt_param_{s}"
        yield f"knn_{r}", ["python", "-m", "npscale.realtext", "knn", "--run", r], f"runs/{r}/knn_rt.json", \
            f"runs/{r}/results.json"


def mechanism_followup():
    """Gated mechanism, student-retriever, and real-text feasibility checks."""
    diag = ["python", "-u", "-m", "npscale.evidence_diag"]
    yield "boundary_counterfactual", diag + [
        "--what", "counterfactual", "--out", "runs/boundary_counterfactual.json",
    ], "runs/boundary_counterfactual.json", "runs/ev_prefix_E0_1.3M/results.json"
    yield "hybrid_evaluation", diag + [
        "--setx-run", "ev_setx_mix_E1-8_ctx_1.3M",
        "--what", "hybrid", "--out", "runs/hybrid_evaluation.json",
    ], "runs/hybrid_evaluation.json", [
        "runs/ev_setx_mix_E1-8_ctx_1.3M/results.json",
        "runs/ev_prefix_E0_1.3M/results.json",
    ]
    yield "keydistill_v2", [
        "python", "-u", "-m", "npscale.keydistill", "--out", "runs/keydistill_v2.json",
        "--cache", "runs/keydistill_v2_teacher.npz", "--checkpoint", "runs/keydistill_v2_latest.pt",
    ], "runs/keydistill_v2.json", [
        "runs/ev_setx_E1_1.3M/results.json",
        "runs/ev_setx_E4_1.3M/results.json",
        "runs/ev_setx_ret_E4_1.3M/results.json",
    ]
    yield "clusterbma", [
        "python", "-u", "-m", "npscale.clusterbma", "--out", "runs/clusterbma.json",
    ], "runs/clusterbma.json", [
        "runs/rerank_full.json",
        "runs/ev_setx_E1_1.3M/results.json",
        "runs/ev_setx_ctx_E4_1.3M/results.json",
        "runs/ev_setx_mix_E1-8_ctx_1.3M/results.json",
    ]
    yield "clusterbma_cost", [
        "python", "-u", "-m", "npscale.clusterbma_cost", "--out", "runs/clusterbma_cost.json",
    ], "runs/clusterbma_cost.json", [
        "runs/rerank_full.json",
        "runs/ev_setx_ctx_E4_1.3M/results.json",
        "runs/ev_prefix_E0_1.3M/results.json",
        "runs/ev_prefix_E0_6M/results.json",
        "runs/ev_prefix_E0_18M/results.json",
    ]
    yield "rt_setx_oracle", [
        "python", "-u", "-m", "npscale.rt_evidence", "oracle", "--run", "rt_setx_r20M",
        "--out", "runs/rt_setx_r20M/oracle.json",
    ], "runs/rt_setx_r20M/oracle.json", "runs/rt_setx_r20M/results.json"
    yield "rt_setx_r20M_mixev", [
        "python", "-u", "-m", "npscale.rt_evidence", "finetune", "--name", "rt_setx_r20M_mixev",
        "--tokens", "5e7",
    ], "runs/rt_setx_r20M_mixev/results.json", "runs/rt_setx_r20M/results.json"
    yield "rt_param_ceiling", [
        "python", "-u", "-m", "npscale.rt_evidence", "ceiling", "--run", "rt_param_r20M",
        "--out", "runs/rt_param_r20M/ceiling.json",
    ], "runs/rt_param_r20M/ceiling.json", "runs/rt_param_r20M/results.json"
    yield "rt_param_gpt_bma", [
        "python", "-u", "-m", "npscale.rt_evidence", "gpt_bma", "--run", "rt_param_r20M", "--K", "16",
        "--out", "runs/rt_param_r20M/gpt_bma.json",
    ], "runs/rt_param_r20M/gpt_bma.json", "runs/rt_param_r20M/results.json"
    yield "rt_param_knn_bma", [
        "python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--run", "rt_param_r20M",
        "--out", "runs/rt_param_r20M/knn_bma.json", "--save_lps", "runs/rt_param_r20M/knn_bma_lps.npz",
    ], "runs/rt_param_r20M/knn_bma_lps.npz", "runs/rt_param_r20M/results.json"
    yield "rt_param_mix_variants", [
        "python", "-u", "-m", "npscale.rt_evidence", "mix_variants",
        "--lps", "runs/rt_param_r20M/knn_bma_lps.npz", "--out", "runs/rt_param_r20M/mix_variants.json",
    ], "runs/rt_param_r20M/mix_variants.json", "runs/rt_param_r20M/knn_bma_lps.npz"
    yield "clusterbma_knn", [
        "python", "-u", "-m", "npscale.clusterbma_knn", "--out", "runs/clusterbma_knn.json",
        "--save_lps", "runs/clusterbma_knn_lps.npz",
    ], "runs/clusterbma_knn.json", [
        "runs/rerank_full.json",
        "runs/ev_setx_ctx_E4_1.3M/results.json",
        "runs/ev_prefix_E0_1.3M/results.json",
    ]
    yield "clusterbma_knn_temps", [
        "python", "-u", "-m", "npscale.clusterbma_knn", "--out", "runs/clusterbma_knn_temps.json",
        "--knn_temps", "0.03", "0.1", "0.3", "1.0", "--lams", "0.1", "0.25", "0.5", "0.9", "0.99", "0.999",
    ], "runs/clusterbma_knn_temps.json", [
        "runs/rerank_full.json",
        "runs/ev_setx_ctx_E4_1.3M/results.json",
        "runs/ev_prefix_E0_1.3M/results.json",
    ]
    yield "clusterbma_knn_ivf", [
        "python", "-u", "-m", "npscale.clusterbma_knn", "--out", "runs/clusterbma_knn_ivf.json",
        "--knn_temps", "0.03", "0.1", "0.3", "1.0", "--lams", "0.1", "0.25", "0.5", "0.9", "0.99", "0.999",
        "--ivf_lists", "4096", "--nprobe", "8", "32", "128", "--skip_exact",
    ], "runs/clusterbma_knn_ivf.json", [
        "runs/rerank_full.json",
        "runs/ev_setx_ctx_E4_1.3M/results.json",
        "runs/ev_prefix_E0_1.3M/results.json",
    ]
    yield "rt_retrieval", [
        "python", "-u", "-m", "npscale.rt_retrieval", "--out", "runs/rt_param_r20M/retrieval.json",
    ], "runs/rt_param_r20M/retrieval.json", "runs/rt_param_r20M/results.json"
    yield from realtext_dense_knn()
    yield "realtext_teacher_gate", [
        "python", "-u", "-m", "npscale.realtext", "teacher-gate",
        "--run", "rt_setx_r20M", "--out", "runs/rt_setx_r20M/teacher_gate.json",
    ], "runs/rt_setx_r20M/teacher_gate.json", "runs/rt_setx_r20M/results.json"


def realtext_dense_knn():
    """Dense document retrieval inside the documents + kNN-LM average on real text: store swap, IVF
    search, the GPT ladder as readers (equal-FLOP table) and a FineWeb kNN store-size sweep."""
    knn_bma = ["python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--retriever", "dense"]
    for size in ("r20M", "r40M", "r85M"):
        d = f"runs/rt_param_{size}"
        name = "rt_param_knn_bma_dense" if size == "r20M" else f"rt_param_{size}_knn_bma_dense"
        yield name, knn_bma + [
            "--run", f"rt_param_{size}", "--out", f"{d}/knn_bma_dense.json",
            "--save_lps", f"{d}/knn_bma_dense_lps.npz",
        ], f"{d}/knn_bma_dense_lps.npz", f"{d}/results.json"
    yield "rt_param_knn_bma_dense_ivf", knn_bma + [
        "--run", "rt_param_r20M", "--ivf_lists", "4096", "--nprobe", "8",
        "--out", "runs/rt_param_r20M/knn_bma_dense_ivf.json",
        "--save_lps", "runs/rt_param_r20M/knn_bma_dense_ivf_lps.npz",
    ], "runs/rt_param_r20M/knn_bma_dense_ivf_lps.npz", "runs/rt_param_r20M/results.json"
    for tokens, tag in (("1e8", "100M"), ("4e8", "400M")):
        yield f"rt_param_knn_bma_dense_s{tag}", knn_bma + [
            "--run", "rt_param_r20M", "--stores", "fineweb", "--knn_store_tokens", tokens, "--host_store",
            "--out", f"runs/rt_param_r20M/knn_bma_dense_s{tag}.json",
            "--save_lps", f"runs/rt_param_r20M/knn_bma_dense_s{tag}_lps.npz",
        ], f"runs/rt_param_r20M/knn_bma_dense_s{tag}_lps.npz", "runs/rt_param_r20M/results.json"
    yield "rt_param_dense_mix_variants", [
        "python", "-u", "-m", "npscale.rt_evidence", "mix_variants",
        "--lps", "runs/rt_param_r20M/knn_bma_dense_lps.npz",
        "--out", "runs/rt_param_r20M/mix_variants_dense.json",
    ], "runs/rt_param_r20M/mix_variants_dense.json", "runs/rt_param_r20M/knn_bma_dense_lps.npz"
    yield "rt_overlap", [
        "python", "-u", "-m", "npscale.rt_evidence", "overlap", "--out", "runs/rt_overlap.json",
    ], "runs/rt_overlap.json"
    for tag, tokens, stores in (("", "2e7", ["fineweb", "wikipedia"]), ("_s100M", "1e8", ["fineweb"]),
                                ("_s400M", "4e8", ["fineweb"])):
        lps = f"runs/rt_param_r20M/knn_bma_dense{tag}_lps.npz"
        yield f"rt_novel{tag or '_s20M'}", [
            "python", "-u", "-m", "npscale.rt_evidence", "overlap", "--orders", "13",
            "--store_tokens", tokens, "--stores", *stores, "--lps", lps,
            "--out", f"runs/rt_param_r20M/novel_knn_bma_dense{tag}.json",
        ], f"runs/rt_param_r20M/novel_knn_bma_dense{tag}.json", lps
    lps = [f"runs/rt_param_{s}/knn_bma_dense_lps.npz" for s in ("r20M", "r40M", "r85M")]
    # larger stores keep the 20M store's mean IVF list size (4,096 lists per 20M keys)
    sweep = [f"rt_param_r20M:runs/rt_param_r20M/knn_bma_dense_s{tag}_lps.npz:{keys}:{lists}"
             for tag, keys, lists in (("100M", "1e8", 20480), ("400M", "4e8", 81920))]
    yield "rt_cost", [
        "python", "-u", "-m", "npscale.rt_cost", "--out", "runs/rt_cost.json",
        "--runs", *[f"rt_param_{s}:{p}" for s, p in zip(("r20M", "r40M", "r85M"), lps)], *sweep,
    ], "runs/rt_cost.json", lps + [s.split(":")[1] for s in sweep]


def paper_baselines():
    """kNN sweeps (exact and IVF-PQ search, several temperatures, target-free features) on the
    knn_bma windows, then tuned kNN-LM / adaptive kNN-LM / RALM baselines against the averaging."""
    specs = [("r20M", "s20M", "2e7", ["fineweb", "wikipedia"], 4096, ["8", "32", "128"]),
             ("r40M", "s20M", "2e7", ["fineweb", "wikipedia"], 4096, ["8", "32", "128"]),
             ("r85M", "s20M", "2e7", ["fineweb", "wikipedia"], 4096, ["8", "32", "128"]),
             ("r20M", "s100M", "1e8", ["fineweb"], 16384, ["16", "64", "256"]),
             ("r20M", "s400M", "4e8", ["fineweb"], 65536, ["16", "64", "256"])]
    yield "rt_dedup", ["cpu", "python", "-u", "-m", "npscale.dedup", "--stores", "fineweb", "wikipedia",
                       "--save", "runs/dedup.npz", "--out", "runs/dedup.json"], "runs/dedup.npz"
    for size, tag, tokens, stores, lists, nprobes in specs:
        d = f"runs/rt_param_{size}"
        lps = f"{d}/knn_bma_dense_lps.npz" if tag == "s20M" else f"{d}/knn_bma_dense_{tag}_lps.npz"
        yield f"rt_sweep_{size}_{tag}", [
            "python", "-u", "-m", "npscale.rt_sweep", "--run", f"rt_param_{size}", "--stores", *stores,
            "--knn_store_tokens", tokens, *(["--host_store"] if tag != "s20M" else []),
            "--ivfpq_lists", str(lists), "--nprobes", *nprobes,
            "--save", f"{d}/sweep_{tag}.npz", "--out", f"{d}/sweep_{tag}.json",
        ], f"{d}/sweep_{tag}.npz", f"{d}/results.json"
        yield f"rt_baselines_{size}_{tag}", [
            "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{d}/sweep_{tag}.npz", "--lps", lps,
            "--dedup", "runs/dedup.npz", "--check_knn", "--freq", "fineweb_train.npz",
            "--out", f"{d}/baselines_{tag}.json",
        ], f"{d}/baselines_{tag}.json", [f"{d}/sweep_{tag}.npz", lps, "runs/dedup.npz"]
    # third domain: Python files as a store and validation set, with a FineWeb -> code store swap
    yield "rt_prepare_code", ["cpu", "python", "-u", "-m", "npscale.realtext", "prepare_code"], "data/rt/code_val.npz"
    d = "runs/rt_param_r20M"
    code = ["--stores", "fineweb", "code", "--evals", "fineweb_val", "code_val"]
    yield "rt_param_knn_bma_dense_code", [
        "python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--retriever", "dense", "--run", "rt_param_r20M",
        *code, "--out", f"{d}/knn_bma_dense_code.json", "--save_lps", f"{d}/knn_bma_dense_code_lps.npz",
    ], f"{d}/knn_bma_dense_code_lps.npz", "data/rt/code_val.npz"
    yield "rt_sweep_r20M_code", [
        "python", "-u", "-m", "npscale.rt_sweep", "--run", "rt_param_r20M", *code, "--ivfpq_lists", "4096",
        "--nprobes", "8", "32", "128", "--save", f"{d}/sweep_code.npz", "--out", f"{d}/sweep_code.json",
    ], f"{d}/sweep_code.npz", "data/rt/code_val.npz"
    yield "rt_dedup_code", ["cpu", "python", "-u", "-m", "npscale.dedup", "--stores", "fineweb", "code",
                            "--evals", "fineweb_val", "code_val", "--save", "runs/dedup_code.npz",
                            "--out", "runs/dedup_code.json"], "runs/dedup_code.npz", "data/rt/code_val.npz"
    yield "rt_baselines_r20M_code", [
        "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{d}/sweep_code.npz",
        "--lps", f"{d}/knn_bma_dense_code_lps.npz", "--dedup", "runs/dedup_code.npz", "--check_knn",
        "--out", f"{d}/baselines_code.json",
    ], f"{d}/baselines_code.json", [f"{d}/sweep_code.npz", f"{d}/knn_bma_dense_code_lps.npz", "runs/dedup_code.npz"]
    # the streaming store (no raw keys, needed above 400M tokens) at 400M: 32-byte codes should match
    # the in-memory IVF-PQ index of sweep_s400M; 16-byte codes halve the memory of the largest stores
    for m in ("32", "16"):
        d = "runs/rt_param_r20M"
        yield f"rt_sweep_r20M_s400M_stream{m}", [
            "python", "-u", "-m", "npscale.rt_sweep", "--run", "rt_param_r20M", "--stores", "fineweb",
            "--knn_store_tokens", "4e8", "--streaming", "--ivfpq_lists", "65536", "--pq_m", m,
            "--nprobes", "16", "64", "256",
            "--save", f"{d}/sweep_s400M_stream{m}.npz", "--out", f"{d}/sweep_s400M_stream{m}.json",
        ], f"{d}/sweep_s400M_stream{m}.npz", f"{d}/results.json"
        lps = f"{d}/knn_bma_dense_s400M_lps.npz"
        yield f"rt_baselines_r20M_s400M_stream{m}", [
            "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{d}/sweep_s400M_stream{m}.npz",
            "--lps", lps, "--dedup", "runs/dedup.npz", "--out", f"{d}/baselines_s400M_stream{m}.json",
        ], f"{d}/baselines_s400M_stream{m}.json", [f"{d}/sweep_s400M_stream{m}.npz", lps, "runs/dedup.npz"]
    # PopQA fact cloze with the kNN-LM tuned on FineWeb frozen; Wikipedia against FineWeb store
    for size in ("r20M", "r40M", "r85M"):
        d = f"runs/rt_param_{size}"
        yield f"rt_facts_{size}", [
            "python", "-u", "-m", "npscale.rt_facts", "--run", f"rt_param_{size}",
            "--baselines", f"{d}/baselines_s20M.json", "--out", f"{d}/facts.json",
        ], f"{d}/facts.json", f"{d}/baselines_s20M.json"


SCALE_LADDER = {  # size: (seeds, lr, GPUs, per-GPU micro-batch)
    "r20M": (3, 6e-4, 1, 32), "r40M": (3, 6e-4, 1, 32), "r85M": (3, 6e-4, 1, 32),
    "r150M": (2, 4e-4, 4, 32), "r300M": (2, 3e-4, 4, 16),
}


def scale_grid():
    """Two-dimensional scaling grid, training side: a 2B-token FineWeb-Edu corpus (the 400M corpus is
    its prefix) plus a disjoint 2B-token shard no model trains on, and the GPT ladder trained on it
    with several seeds (global batch 128 x 512 tokens, 30.5k steps)."""
    yield "rt_prepare_2B", ["cpu", "python", "-u", "-m", "npscale.realtext", "prepare_scale",
                            "--train_tokens", "2e9", "--extra_tokens", "2e9", "--tag", "2B"], \
        "data/rt/train_2B_8gram_bits.npy"
    yield "rt_ddp_smoke", ["gpu4", "python", "-m", "npscale.realtext", "train", "--name", "rt_ddp_smoke",
                           "--size", "r20M", "--tokens", "4e6", "--bs", "128", "--micro_bs", "16"]
    for size, (seeds, lr, gpus, micro) in SCALE_LADDER.items():
        for seed in range(seeds):
            name = f"rt2B_{size}_s{seed}"
            yield name, (["gpu4"] if gpus == 4 else []) + [
                "python", "-u", "-m", "npscale.realtext", "train", "--name", name, "--arm", "param",
                "--size", size, "--tokens", "2e9", "--bs", "128", "--micro_bs", str(micro), "--lr", str(lr),
                "--seed", str(seed), "--train_file", "fineweb_train_2B.npz",
            ], f"runs/{name}/results.json", ["data/rt/train_2B_8gram_bits.npy", "runs/rt_ddp_smoke/results.json"]
    # evaluation of every trained model: documents + 20M-token kNN averaging (saves the document
    # hypotheses), kNN sweeps at 20M / 100M / 400M store tokens, tuned baselines on each sweep
    stores = {"s20M": ("2e7", ["fineweb", "wikipedia"], [], 4096, ["8", "32", "128"]),
              "s100M": ("1e8", ["fineweb"], ["--host_store"], 16384, ["16", "64", "256"]),
              "s400M": ("4e8", ["fineweb"], ["--host_store"], 65536, ["16", "64", "256"])}
    for size, (seeds, *_) in SCALE_LADDER.items():
        for seed in range(seeds):
            run = f"rt2B_{size}_s{seed}"
            d = f"runs/{run}"
            lps = f"{d}/knn_bma_dense_lps.npz"
            yield f"{run}_knn_bma", [
                "python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--retriever", "dense", "--run", run,
                "--out", f"{d}/knn_bma_dense.json", "--save_lps", lps,
            ], lps, f"{d}/results.json"
            for tag, (tokens, st, host, lists, nprobes) in stores.items():
                if tag == "s100M" and seed:
                    continue
                if tag == "s400M" and run != "rt2B_r40M_s0":
                    # the host store needs ~186G (one job per node); the 32-byte streaming store needs
                    # ~43G and matches its IVF-PQ NLL (rt_param_r20M: 3.4881 vs 3.4880 at 256 probes).
                    # rt2B_r40M_s0 keeps the host store for an exact-search reference at 400M
                    host = ["--streaming", "--pq_m", "32"]
                yield f"{run}_sweep_{tag}", [
                    "python", "-u", "-m", "npscale.rt_sweep", "--run", run, "--stores", *st,
                    "--knn_store_tokens", tokens, *host, "--ivfpq_lists", str(lists), "--nprobes", *nprobes,
                    "--save", f"{d}/sweep_{tag}.npz", "--out", f"{d}/sweep_{tag}.json",
                ], f"{d}/sweep_{tag}.npz", f"{d}/results.json"
                yield f"{run}_baselines_{tag}", [
                    "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{d}/sweep_{tag}.npz", "--lps", lps,
                    "--dedup", "runs/dedup.npz", "--freq", "fineweb_train_2B.npz",
                    "--out", f"{d}/baselines_{tag}.json",
                ], f"{d}/baselines_{tag}.json", [f"{d}/sweep_{tag}.npz", lps, "runs/dedup.npz"]
            # stores beyond memory, streaming IVF-PQ with 32-byte codes (16-byte codes cost ~0.02 nats
            # held out and far more on memorized text at 400M): the 2B training corpus, training +
            # disjoint shard (4B), and the disjoint shard alone (text no model trained on)
            if seed:
                continue
            # code domain as rt_param_r20M (paper_baselines); small stores, so 32G fits next to a 4B sweep
            code = ["--stores", "fineweb", "code", "--evals", "fineweb_val", "code_val"]
            yield f"{run}_knn_bma_code", [
                "mem=32G", "python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--retriever", "dense",
                "--run", run, *code, "--out", f"{d}/knn_bma_dense_code.json", "--save_lps", f"{d}/knn_bma_dense_code_lps.npz",
            ], f"{d}/knn_bma_dense_code_lps.npz", [f"{d}/results.json", "data/rt/code_val.npz"]
            yield f"{run}_sweep_code", [
                "mem=32G", "python", "-u", "-m", "npscale.rt_sweep", "--run", run, *code, "--ivfpq_lists", "4096",
                "--nprobes", "8", "32", "128", "--save", f"{d}/sweep_code.npz", "--out", f"{d}/sweep_code.json",
            ], f"{d}/sweep_code.npz", [f"{d}/results.json", "data/rt/code_val.npz"]
            yield f"{run}_baselines_code", [
                "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{d}/sweep_code.npz",
                "--lps", f"{d}/knn_bma_dense_code_lps.npz", "--dedup", "runs/dedup_code.npz",
                "--out", f"{d}/baselines_code.json",
            ], f"{d}/baselines_code.json", [f"{d}/sweep_code.npz", f"{d}/knn_bma_dense_code_lps.npz", "runs/dedup_code.npz"]
            big = {"s2B": ("fineweb2B", "2e9"), "s4B": ("fineweb4B", "4e9")}
            if size in ("r20M", "r85M"):
                big["sx2B"] = ("fineweb_extra2B", "2e9")
            for tag, (st, tokens) in big.items():
                yield f"{run}_sweep_{tag}", [
                    "python", "-u", "-m", "npscale.rt_sweep", "--run", run, "--stores", st, "--streaming",
                    "--knn_store_tokens", tokens, "--ivfpq_lists", "131072", "--pq_m", "32",
                    "--nprobes", "16", "64", "256", "--save", f"{d}/sweep_{tag}.npz", "--out", f"{d}/sweep_{tag}.json",
                ], f"{d}/sweep_{tag}.npz", f"{d}/results.json"
                # documents still come from the dense retriever over the FineWeb store of the --lps file
                if tag == "s2B":
                    yield f"{run}_facts", [
                        "python", "-u", "-m", "npscale.rt_facts", "--run", run,
                        "--baselines", f"{d}/baselines_s20M.json", "--out", f"{d}/facts.json",
                    ], f"{d}/facts.json", f"{d}/baselines_s20M.json"
                yield f"{run}_baselines_{tag}", [
                    "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{d}/sweep_{tag}.npz", "--lps", lps,
                    "--tune_slice", f"fineweb_val__{st}", "--lps_store", "fineweb",
                    "--dedup", "runs/dedup.npz", "--freq", "fineweb_train_2B.npz",
                    "--out", f"{d}/baselines_{tag}.json",
                ], f"{d}/baselines_{tag}.json", [f"{d}/sweep_{tag}.npz", lps, "runs/dedup.npz"]
                if tag in ("s2B", "s4B"):
                    yield f"{run}_skip_{tag}", [
                        "cpu", "python", "-u", "-m", "npscale.rt_skip", "--sweep", f"{d}/sweep_{tag}.npz", "--lps", lps,
                        "--baselines", f"{d}/baselines_{tag}.json", "--out", f"{d}/skip_{tag}.json",
                    ], f"{d}/skip_{tag}.json", [f"{d}/baselines_{tag}.json"]


def latency():
    """IVF-PQ search and GPT forward latency on dedicated hardware: rebuild the r40M 2B-token index
    of ``scale_grid`` and save it, then time it on all cores and sharded over a whole node's GPUs."""
    d = "runs/latency"
    yield "latency_build_s2B", [
        "python", "-u", "-m", "npscale.rt_latency", "build", "--run", "rt2B_r40M_s0", "--stores", "fineweb2B",
        "--knn_store_tokens", "2e9", "--streaming", "--ivfpq_lists", "131072", "--pq_m", "32",
        "--lm_runs", *[f"rt2B_{s}_s0" for s in ("r20M", "r40M", "r85M", "r150M", "r300M")], "--out_dir", d,
    ], f"{d}/r40M_s2B_build.json", "runs/rt2B_r40M_s0/results.json"
    yield "latency_bench_s2B", [
        "node", "python", "-u", "-m", "npscale.rt_latency", "bench", "--index", f"{d}/r40M_s2B.faissindex",
        "--queries", f"{d}/r40M_s2B_queries.npy", "--out", f"{d}/bench_s2B.json",
    ], f"{d}/bench_s2B.json", f"{d}/r40M_s2B_build.json"


def reader():
    """PFN-style trained in-context reader (rt_reader): fine-tune the 2B-token GPT on a prior over
    evidence quality, probe its evidence sensitivity, and swap its document hypotheses into the
    average while keeping the base model's kNN hypotheses."""
    for size in ("r20M",):
        base, name = f"rt2B_{size}_s0", f"rd_{size}"
        d, bd = f"runs/{name}", f"runs/rt2B_{size}_s0"
        lps = f"{d}/knn_bma_dense_lps.npz"
        yield name, ["python", "-u", "-m", "npscale.rt_reader", "train", "--name", name, "--init", base,
                     "--tokens", "1e8"], f"{d}/results.json", f"{bd}/results.json"
        yield f"{name}_probe", ["python", "-u", "-m", "npscale.rt_reader", "probe", "--runs", base, name,
                                "--out", f"{d}/probe.json"], f"{d}/probe.json", f"{d}/results.json"
        yield f"{name}_docs", ["python", "-u", "-m", "npscale.rt_reader", "docs", "--run", name,
                               "--lps", f"{bd}/knn_bma_dense_lps.npz", "--out", lps], lps, f"{d}/results.json"
        for tag, extra in (("s20M", []), ("s2B", ["--tune_slice", "fineweb_val__fineweb2B", "--lps_store", "fineweb"]),
                           ("s4B", ["--tune_slice", "fineweb_val__fineweb4B", "--lps_store", "fineweb"])):
            yield f"{name}_baselines_{tag}", [
                "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{bd}/sweep_{tag}.npz", "--lps", lps,
                *extra, "--dedup", "runs/dedup.npz", "--freq", "fineweb_train_2B.npz", "--out", f"{d}/baselines_{tag}.json",
            ], f"{d}/baselines_{tag}.json", [lps, "runs/dedup.npz"]


def nsr():
    """Neighbor-set reader (rt_nsr) on the frozen 2B-token GPT: trained on a 20M-token store disjoint
    from every evaluation store, then scored as an arm and as a hypothesis of the average."""
    variants = {"": [], "_nomatch": ["--ablate", "match"], "_nogen": ["--ablate", "gen"],
                "_knnweights": ["--ablate", "weights"], "_noprior": ["--keep_rates", "1", "--p_corrupt", "0"],
                "_fixedgate": ["--ablate", "gate"], "_subsampleonly": ["--p_corrupt", "0"],
                "_corruptonly": ["--keep_rates", "1"],
                "_topic": ["--topic_stores", "4", "--p_corrupt", "0"]}
    # stores more redundant with the text than the training store: more, shifted and mutated in-store queries
    redund = ["--p_in_store", "0", "0.15", "0.5", "--p_shift", "0.5", "--mutate_max", "0.2"]
    variants["_redund"] = ["--keep_rates", "1", "--p_corrupt", "0", *redund]
    variants["_topicredund"] = variants["_topic"] + redund
    variants["_noretrieval"] = ["--ablate", "retrieval"]
    for seed in (1, 2, 3):
        variants[f"_seed{seed}"] = ["--seed", str(seed)]
    # the memorized-versus-novel part of the prior: no queries from the store itself
    variants["_noinstore"] = ["--keep_rates", "1", "--p_corrupt", "0", "--p_in_store", "0"]
    variants["_noinstore1"] = variants["_noinstore"] + ["--seed", "1"]
    variants["_noprior1"] = variants["_noprior"] + ["--seed", "1"]
    variants["_shift"] = ["--keep_rates", "1", "--p_corrupt", "0", *redund[:6]]
    # in-context store reliability: useful only if the training stores vary in reliability
    variants["_hist"] = ["--hist"]
    variants["_histnoprior"] = ["--hist", *variants["_noprior"]]
    variants["_histshift"] = ["--hist", *variants["_shift"]]
    variants["_histtopic"] = ["--hist", *variants["_topic"]]
    for size, (tag_v, extra_v) in [("r20M", v) for v in variants.items()]:
        base, name = f"rt2B_{size}_s0", f"nsr_{size}{tag_v}"
        d, bd = f"runs/{name}", f"runs/rt2B_{size}_s0"
        yield name, ["python", "-u", "-m", "npscale.rt_nsr", "train", "--name", name, "--run", base, *extra_v],\
            f"{d}/results.json", f"{bd}/results.json"
        for tag, lps, dedup in (("s20M", "knn_bma_dense_lps", "dedup"), ("code", "knn_bma_dense_code_lps", "dedup_code")):
            out = f"{d}/nsr_{tag}.npz"
            yield f"{name}_eval_{tag}", ["python", "-u", "-m", "npscale.rt_nsr", "eval", "--name", name,
                                         "--lps", f"{bd}/{lps}.npz", "--out", out], out, f"{d}/results.json"
            yield f"{name}_baselines_{tag}", [
                "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{bd}/sweep_{tag}.npz",
                "--lps", f"{bd}/{lps}.npz", "--nsr", out, "--dedup", f"runs/{dedup}.npz",
                "--save_windows", f"{d}/windows_{tag}.npz", "--out", f"{d}/baselines_{tag}.json",
            ], f"{d}/windows_{tag}.npz", [out]
        # a 5x larger store than the reader was trained with
        out = f"{d}/nsr_s100M.npz"
        yield f"{name}_eval_s100M", ["python", "-u", "-m", "npscale.rt_nsr", "eval", "--name", name,
                                     "--lps", f"{bd}/knn_bma_dense_lps.npz", "--stores", "fineweb", "--host_store",
                                     "--knn_store_tokens", "1e8", "--out", out], out, f"{d}/results.json"
        yield f"{name}_baselines_s100M", [
            "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{bd}/sweep_s100M.npz",
            "--lps", f"{bd}/knn_bma_dense_lps.npz", "--nsr", out, "--dedup", "runs/dedup.npz",
            "--save_windows", f"{d}/windows_s100M.npz", "--out", f"{d}/baselines_s100M.json",
        ], f"{d}/windows_s100M.npz", [out]
    # readers trained under different store priors, averaged together; and with the no-retrieval control
    bd = "runs/rt2B_r20M_s0"
    for multi, extra in (("priors", ("noprior", "topic", "shift", "topicredund")), ("cal", ("noretrieval",)),
                         ("priorsclean", ("noprior", "topic", "shift")), ("seeds", ("seed1", "seed2", "seed3")),
                         ("priorscal", ("noprior", "topic", "shift", "topicredund", "noretrieval"))):
        d = f"runs/nsr_r20M_multi{multi}"
        for tag, sweep, lps, dedup in (("s20M", "s20M", "knn_bma_dense_lps", "dedup"),
                                       ("code", "code", "knn_bma_dense_code_lps", "dedup_code"),
                                       ("s100M", "s100M", "knn_bma_dense_lps", "dedup")):
            files = [f"runs/nsr_r20M_{e}/nsr_{tag}.npz" for e in extra]
            yield f"nsr_r20M_multi{multi}_{tag}", [
                "cpu", "python", "-u", "-m", "npscale.rt_baselines", "--sweep", f"{bd}/sweep_{sweep}.npz",
                "--lps", f"{bd}/{lps}.npz", "--nsr", f"runs/nsr_r20M/nsr_{tag}.npz",
                "--nsr_extra", *[f"{e}={f}" for e, f in zip(extra, files)], "--dedup", f"runs/{dedup}.npz",
                "--save_windows", f"{d}/windows_{tag}.npz", "--out", f"{d}/baselines_{tag}.json",
            ], f"{d}/windows_{tag}.npz", [f"runs/nsr_r20M/nsr_{tag}.npz", *files]


def tasks():
    """Zero-shot tasks (rt_tasks) for every 2B-trained model with the 20M-token FineWeb and Wikipedia
    stores, tuning frozen from FineWeb, with the model's neighbour-set reader."""
    for size in ("r40M", "r150M", "r300M", "r85M", "r20M"):
        run, d = f"rt2B_{size}_s0", f"runs/rt2B_{size}_s0"
        if size != "r20M":
            yield f"nsr_{size}", ["python", "-u", "-m", "npscale.rt_nsr", "train", "--name", f"nsr_{size}",
                                  "--run", run], f"runs/nsr_{size}/results.json", f"{d}/results.json"
        yield f"{run}_tasks_nsr", ["python", "-u", "-m", "npscale.rt_tasks", "--run", run,
                                   "--baselines", f"{d}/baselines_s20M.json", "--reader", f"nsr_{size}",
                                   "--stores", "fineweb", "wikipedia",
                                   "--out", f"{d}/tasks_nsr.json"],\
            f"{d}/tasks_nsr.json", f"runs/nsr_{size}/results.json"


def tasks2B():
    """Zero-shot tasks with the 2B-token FineWeb kNN store (IVF-PQ, 64 probes; no reader, which needs
    full-precision keys): does a small model with a large store match a larger plain model on tasks?"""
    for size in ("r20M", "r40M", "r85M", "r150M", "r300M"):
        run, d = f"rt2B_{size}_s0", f"runs/rt2B_{size}_s0"
        yield f"{run}_tasks_s2B", ["python", "-u", "-m", "npscale.rt_tasks", "--run", run,
                                   "--baselines", f"{d}/baselines_s20M.json", "--stores", "fineweb2B", "--streaming",
                                   "--knn_store_tokens", "2e9", "--ivfpq_lists", "131072", "--pq_m", "32",
                                   "--nprobe", "64", "--out", f"{d}/tasks_s2B.json"],\
            f"{d}/tasks_s2B.json", f"{d}/baselines_s20M.json"


def generation():
    """Open-ended generation (rt_generate) from FineWeb and Wikipedia prompts with every method,
    then the judge, MAUVE, repetition and copying scores (rt_genmetrics)."""
    bs = {"r20M": 32, "r40M": 32, "r85M": 16, "r150M": 8, "r300M": 8}
    for size in ("r20M", "r85M", "r300M", "r40M", "r150M"):
        run, d = f"rt2B_{size}_s0", f"runs/rt2B_{size}_s0"
        yield f"{run}_gen", ["python", "-u", "-m", "npscale.rt_generate", "--run", run,
                             "--baselines", f"{d}/baselines_s20M.json", "--reader", f"nsr_{size}",
                             "--bs", str(bs[size]), "--out", f"{d}/gen.npz"],\
            f"{d}/gen.npz", f"runs/nsr_{size}/results.json"
        yield f"{run}_genmetrics", ["python", "-u", "-m", "npscale.rt_genmetrics", "--gen", f"{d}/gen.npz",
                                    "--out", f"{d}/gen_metrics.json"], f"{d}/gen_metrics.json", f"{d}/gen.npz"


def sft():
    """Multi-task fine-tuning (rt_sft) on the tasks' training splits, without documents and with a
    retrieved document in half the items, then the task suite with the fine-tuned model as reader
    (the base model still embeds the store and the kNN queries)."""
    for size in ("r20M", "r40M", "r85M", "r150M", "r300M"):
        run, d = f"rt2B_{size}_s0", f"runs/rt2B_{size}_s0"
        micro = {"r150M": 4, "r300M": 4}.get(size, 8)
        for tag, doc_prob in (("sft", "0"), ("sftdoc", "0.5")):
            name = f"{run}_{tag}"
            yield name, ["python", "-u", "-m", "npscale.rt_sft", "--run", run, "--name", name,
                         "--doc_prob", doc_prob, "--micro", str(micro)],\
                f"runs/{name}/results.json", f"{d}/results.json"
            yield f"{name}_tasks", ["python", "-u", "-m", "npscale.rt_tasks", "--run", run, "--lm_run", name,
                                    "--baselines", f"{d}/baselines_s20M.json", "--stores", "fineweb", "wikipedia",
                                    "--fit_dev", "300", "--out", f"{d}/tasks_{tag}.json"],\
                f"{d}/tasks_{tag}.json", f"runs/{name}/results.json"


def docscale():
    """Document strategies with more documents (top 64 instead of 16) and with shorter documents (the
    first 64 or 128 tokens of each retrieved window instead of 256; retrieval is unchanged), 20M-token
    FineWeb and Wikipedia stores. 256 is the longest document that fits beside the 257-token test text
    in the models' 512-token context."""
    for size in ("r20M", "r85M", "r300M"):
        run, d = f"rt2B_{size}_s0", f"runs/rt2B_{size}_s0"
        for tag, extra in (("K64", ["--K", "64"]), ("L128", ["--L", "128"]), ("L64", ["--L", "64"])):
            lps = f"{d}/docs_{tag}_lps.npz"
            yield f"{run}_docs_{tag}", ["python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--retriever",
                                        "dense", "--run", run, "--out", f"{d}/docs_{tag}.json",
                                        "--save_lps", lps] + extra, lps, f"{d}/knn_bma_dense_lps.npz"


def longctx():
    """Longer documents: continue training r20M / r85M / r300M on 2048-token sequences (200M tokens,
    a tenth of pretraining, at a quarter of the peak learning rate), then the document strategies with
    the first 256-1536 tokens from each retrieved window's start to the end of its source document."""
    for size, lr, micro in (("r20M", "1.5e-4", "8"), ("r85M", "1.5e-4", "8"), ("r300M", "7.5e-5", "4")):
        base, run = f"rt2B_{size}_s0", f"rt2B_{size}_s0_ctx2k"
        yield run, ["python", "-u", "-m", "npscale.realtext", "train", "--name", run, "--arm", "param",
                    "--size", size, "--init", base, "--seq", "2048", "--tokens", "2e8", "--bs", "32",
                    "--micro_bs", micro, "--lr", lr, "--train_file", "fineweb_train_2B.npz"],\
            f"runs/{run}/results.json", f"runs/{base}/results.json"
        for L in ("256", "512", "1024", "1536"):
            d, lps = f"runs/{run}", f"runs/{run}/docs_L{L}_lps.npz"
            yield f"{run}_docs_L{L}", ["python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--retriever",
                                       "dense", "--run", run, "--out", f"{d}/docs_L{L}.json", "--save_lps", lps,
                                       "--L", L], lps, f"runs/{run}/results.json"


def doctasks():
    """Knowledge and commonsense tasks with more documents (top 64, the 512-token models) and with
    longer ones (256 and 1024 tokens, the 2048-token continued models), 20M-token stores, every
    retrieval hyperparameter frozen from the base model's FineWeb tuning."""
    six = ["hellaswag", "piqa", "winogrande", "arc_easy", "openbookqa", "sciq"]
    for size in ("r20M", "r85M", "r300M"):
        base, ctx = f"rt2B_{size}_s0", f"rt2B_{size}_s0_ctx2k"
        bl = f"runs/{base}/baselines_s20M.json"
        common = ["python", "-u", "-m", "npscale.rt_tasks", "--baselines", bl, "--stores", "fineweb", "wikipedia",
                  "--tasks"] + six
        out = f"runs/{base}/tasks_K64.json"
        yield f"{base}_tasks_K64", common + ["--run", base, "--K", "64", "--out", out], out, f"runs/{base}/results.json"
        for L in ("256", "1024"):
            out = f"runs/{ctx}/tasks_L{L}.json"
            yield f"{ctx}_tasks_L{L}", common + ["--run", ctx, "--L", L, "--doc_bs", "8", "--out", out],\
                out, f"runs/{ctx}/results.json"


def docstore():
    """Does the document strategy saturate with store size, as prepended passages do in Singh et al.
    (2026)? Documents only from the first 20M / 100M / 400M / 2B tokens of the 2B training corpus, and
    from the disjoint 2B-token shard no model trained on; test NLL (no kNN) and the six tasks."""
    six = ["hellaswag", "piqa", "winogrande", "arc_easy", "openbookqa", "sciq"]
    settings = [("t20M", "fineweb_train_2B.npz", "2e7"), ("t100M", "fineweb_train_2B.npz", "1e8"),
                ("t400M", "fineweb_train_2B.npz", "4e8"), ("t2B", "fineweb_train_2B.npz", "0"),
                ("x2B", "fineweb_extra_2B.npz", "0")]
    keys = {f: f"data/rt/dense_minilm_{f.replace('.npz', '')}.npy" for _, f, _ in settings}
    for size in ("r20M", "r85M", "r300M", "r40M", "r150M"):
        run, d = f"rt2B_{size}_s0", f"runs/rt2B_{size}_s0"
        for tag, f, tokens in settings:
            doc = ["--doc_file", f, "--doc_store_tokens", tokens]
            first = size == "r20M" and tag in ("t20M", "x2B")
            lps = f"{d}/docstore_{tag}_lps.npz"
            yield f"{run}_docstore_{tag}", [
                "python", "-u", "-m", "npscale.rt_evidence", "knn_bma", "--retriever", "dense", "--run", run,
                "--stores", "fineweb", "--skip_knn", *doc, "--out", f"{d}/docstore_{tag}.json", "--save_lps", lps,
            ], lps, [f"{d}/results.json"] + ([] if first else [keys[f]])
            if size in ("r40M", "r150M"):
                continue
            out = f"{d}/tasks_docstore_{tag}.json"
            yield f"{run}_tasks_docstore_{tag}", [
                "python", "-u", "-m", "npscale.rt_tasks", "--run", run, "--baselines", f"{d}/baselines_s20M.json",
                "--stores", "fineweb", "--tasks", *six, *doc, "--out", out,
            ], out, [f"{d}/baselines_s20M.json", keys[f]]


def ladder1B():
    """A 1B-parameter model (36 layers, width 1536) on the same 2B tokens, one seed, with the grid's
    evaluations up to the 2B-token store (the 4B-token sweep would take about four days on one GPU)."""
    SCALE_LADDER["r1B"] = (1, 2e-4, 4, 4)
    try:
        for job in scale_grid():
            if job[0].startswith("rt2B_r1B_") or job[0] == "rt2B_r1B_s0":
                if not any(job[0].endswith(s) for s in ("_s4B", "_sx2B")):
                    yield job
    finally:
        del SCALE_LADDER["r1B"]


GROUPS = {k: v for k, v in globals().items() if callable(v) and k in
          ["ladder", "pfn_single", "d4_leak", "ablate", "d5_meta", "e3_mix", "dstore", "pfn_ctx", "diagnose", "real",
           "evidence", "evidence_ret", "evidence_gap", "evidence_ladder", "retrieval_gap", "evidence_diag",
           "evidence_followup", "mechanism_followup", "realtext_dense_knn", "paper_baselines", "scale_grid",
           "latency", "reader", "nsr", "tasks", "tasks2B", "generation", "sft", "docscale", "longctx", "doctasks",
           "docstore", "ladder1B"]}
