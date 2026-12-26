# npscale: PFN-LM, learning to infer from retrieved text

Research code for studying **non-parametric scaling of language models**. The long-term goal is a
*PFN-LM*: a language model trained, like TabPFN, to do inference over a retrieved set of raw-text
neighbors. It should keep kNN-LM's strengths (memorization, a datastore you can edit or swap) and fix
its main weakness, poor generalization.

The route:

1. On synthetic context-free grammars (CFGs) from *Physics of Language Models, Part 1*, measure exactly
   why kNN-LM fails and what makes in-context, non-parametric inference work (diagnosis experiments D1-D6).
2. Design PFN-LM from those findings.
3. Compare it with a plain GPT-2 size ladder, kNN-LM, RAG and RETRO-style baselines on the CFG data.
4. Validate on real text (FineWeb-Edu, with Wikipedia as an unseen domain).

Design principles:
- The datastore is the pretraining text itself, split into overlapping chunks and searched by similarity
  only. There are no human-defined units such as entities or facts.
- Weights should hold shared computation (for example the parsing procedure). The datastore should hold
  distribution-specific information (for example one grammar's rules, or a rare document's content).

Background reading and how each paper enters the design: [`docs/literature.md`](docs/literature.md).

For definitions of the experimental setting, architecture diagrams, metric explanations, and a
step-by-step interpretation of the final results, see the
**[illustrated PFN-LM results guide](docs/results-guide.md)**.

## Status (2026-11-13)

Latest result: cluster-likelihood retrieval with online Bayesian averaging over evidence sets
(`npscale/clusterbma.py`) beats the 256-candidate likelihood reranker by 0.019 nats/token at 6.4x
fewer inference FLOPs on the full synthetic store. Without any evidence cache, the 1.3M reader with
this retrieval also beats the 18M GPT (0.984 vs 0.9925 NLL) at 36% of its inference FLOPs. See
[Cluster-likelihood retrieval with Bayesian averaging](#cluster-likelihood-retrieval-with-bayesian-averaging).
On real text, the `setx` reader turns out to ignore evidence content. A plain GPT reading retrieved
documents in context, with the same Bayesian averaging, gives the first real-text Wikipedia
store-swap gain (0.021 nats/token). See
[Real-text evidence sensitivity](#real-text-evidence-sensitivity).
Adding kNN-LM interpolations as extra hypotheses in the average keeps kNN-LM's exact memorization
(synthetic memorized NLL 0.0033, held-out 0.0032 better than documents alone) and passes the
real-text store-swap gate (0.421). Dense retrieval recovers 3-5x more of the real-text same-document
ceiling than n-grams. See
[kNN-LM hypotheses inside the average](#knn-lm-hypotheses-inside-the-average-memorization-without-regression).
On real text, the kNN gain grows with store size (0.022 / 0.075 / 0.145 nats at 20M / 100M / 400M
tokens). With its full 400M-token training set as the store, GPT r20M beats GPT r40M by 0.033 nats on
FineWeb, at an estimated 31 vs 37 GFLOPs per query if approximate search holds at that scale. See
[Dense retrieval, the GPT ladder and kNN store size](#dense-retrieval-the-gpt-ladder-and-knn-store-size-on-real-text).

All 84 training runs of the experiment matrix are finished (CFG ladder, PFN-LM, RETRO-style,
leakage, ablations, task-diversity, mixture and datastore-size sweeps, real text). So are the 21
CFG diagnosis jobs (kNN-LM, RAG at inference, D1 key spaces, D6 set scaling), after a fix for a GPU
out-of-memory bug in the brute-force kNN search (tiled exact search in `npscale/knnlm.py`). The
oracle-evidence sweep, real-text kNN-LM, retrieval reranking, missing D2/D3/memorization diagnostics,
fair evidence ladder, robust-reader runs, and real-text `setx` run are also finished.

**Milestone verdict: no-go for PFN-LM v1 as built.** The diagnosis points at retrieval, and the first
oracle-evidence runs show that the model can use evidence once retrieval is good. The findings:

- **PFN-LM v1 ignores its neighbors.** From 1.3M parameters up, held-out KL with retrieval equals KL
  with retrieval switched off (difference < 0.0001 nats/token; 0.003 at 0.1M). It is also close to a
  plain GPT2-rope of similar size. Replacing the neighbors with random chunks gives the same loss.
- **More neighbors do not help (D6).** Held-out KL is flat as the number of neighbors at test time
  goes from 1 to 16, at every size. Only at 0.1M does any neighbor help (0.0777 with none, 0.0750
  with one). Reversing the neighbor order or adding noise to the neighbor keys changes the loss by
  less than 0.0002 nats/token.
- **kNN-LM barely helps, and RAG at inference hurts.** Tuning the kNN-LM interpolation weight and
  temperature on cfg3f gives 0.0731 → 0.0703 KL at 0.1M and at most 0.0004 from 0.4M up (18M: 0.0171
  → 0.0167). Adding retrieved chunks to a parametric model's context at inference only makes it
  worse: at 1.3M, NLL after the first 64 tokens rises from 0.769 to 1.021.
- **The neighbors carry no parse-state information (D1).** With hashed n-gram keys, the fraction of
  neighbors whose continuation starts in the query's parse state is about 1/3 at every tree level.
  That is chance, since each level has 3 nonterminals. For the full ancestor chain it is under 1%.
  Contextual LM-state keys (`pfnctx_*`) raise level-1 precision only to about 0.41.
  The first full D1 run (0.1M checkpoint) gives the same picture. N-gram keys score the same as random
  retrieval, with full-state precision of 0.009 for both. Window LM-state keys score 0.010, and
  contextual LM-state keys 0.033.
- **Unseen grammars are never found.** When grammars unseen in training are added only to the
  datastore, ≤ 1.5% of the retrieved neighbors come from the query's grammar. Even oracle retrieval
  (4 neighbors of 64 tokens from the correct grammar) does not help a 1.3M model: unseen KL is 0.289,
  against 0.286 without oracle retrieval. That is probably too little evidence to infer a grammar.
- **Copying destroys generalization (D4).** Training with the target's own document retrievable
  (L0, and RETRO-style) gives negative memorization KL, meaning the model copies the stored document.
  But held-out KL is 1.1-2.3, against 0.024 for L1-L3. Real text shows the same: RETRO-style r20M has
  train NLL 0.84 with L0 retrieval and 4.89 with L2, and held-out NLL 4.82 against 3.69 for the
  parametric model.
- **The task-diversity threshold (D5) is in the weights, not the datastore.** Unseen-grammar KL falls
  from 1.6 (K=4 grammars) to 0.23 (K=4096) for both the parametric model and PFN-LM, so the generalization comes
  from the weights.
- **The iso-quality curve does not mean what it seems to.** `analysis/scaling.py` reports that a 7.3M
  PFN-LM matches the 18M GPT2-rope. But the PFN-LM gains vanish with retrieval off as well, so they come
  from the extra encoder and cross-attention parameters or from run-to-run noise, not from the datastore.
  The same applies to the L(N, D_store) fit, where the parametric arm shows the same
  datastore-size trend.
- **Real text tells the same story.** See the real-text section below. PFN-LM v1 is within 0.01
  nats/token of the parametric model, with or without retrieval, and adding Wikipedia to its datastore
  changes nothing. Token-level kNN-LM shows its usual profile: it memorizes, adapts to a swapped
  datastore, and barely improves generalization.
- **Capacity wall.** It is only partly reproduced at this budget: 20k steps on a 100k-document
  corpus, against the paper's 100k steps of fresh samples.
  - cfg3b: GPT2-rope reaches 98% completion accuracy at 0.4M parameters; GPT2-abs needs 6M.
  - cfg3f: no size learns it. Accuracy peaks at 17% (18M), and KL saturates around 0.017 from 6M
    up to 86M. The bottleneck is data or steps, not parameters.

### Oracle evidence: testing inference separately from retrieval

To find out whether the failure is in retrieval or in how the model uses evidence, `npscale/evidence.py`
runs an oracle-evidence experiment, group `evidence`:
- **Evidence:** each query document comes with E whole documents of the same grammar, never the
  query itself. This is the PFN setting with retrieval assumed perfect.
- **Training data:** a pool of 16,384 random grammars × 32 documents each, so the grammars cannot simply
  be stored in the weights. There is no augmentation.
- **Evaluation:** on 128 unseen grammars, sweeping the test-time E from 0 to 32.
- **Arms:**
  - `prefix`: evidence concatenated in front of the query (in-context);
  - `setx`: evidence encoded by the decoder's own layers, and every query layer cross-attends to the
    same layer of the evidence set (exchangeable, TabPFN-style);
  - `pfn2` (PFN-LM v2): as `setx`, plus three changes aimed at v1's structural failures. At every
    layer, each evidence document is pooled into 8 summary tokens by learned latent queries. The
    summaries of the whole set attend to each other, with no positions, so the documents can pool what
    they say about the shared grammar. The query cross-attends to the mixed summaries, which costs
    E × 8 tokens instead of E × 300. Training is TabPFN-style: a batch is 24 grammars, each with E
    context documents and 4 query documents. One encoding of the context serves all 4 queries, and
    `--ctx_loss` adds the context documents' own LM loss. The queries never feed into the context, so
    nothing leaks.

  Each arm is compared with its own E=0 baseline. `setx` E=0 has the same parameter count as the
  other `setx` runs, so it controls for the extra parameters that confounded the earlier iso-quality
  comparison.
- **Controls:** evidence from a wrong grammar, and the evidence order reversed (`prefix` only).

**Result: with perfect retrieval, the model infers from evidence.** Unseen-grammar KL (nats/token,
128 unseen grammars) after 20k steps at 1.3M, by the number of evidence documents E at test time:

| Run (training E) | E=0 | E=1 | E=4 | E=16 | E=32 | Wrong-grammar evidence |
|---|---|---|---|---|---|---|
| `prefix` E=0 | 0.226 | 0.217 | 0.480 | 4.855 | 7.058 | - |
| `prefix` E=1 | 0.231 | **0.156** | 0.157 | 0.294 | 0.410 | 0.339 |
| `prefix` E=4 | 0.288 | 0.184 | **0.131** | 0.287 | 0.324 | 0.492 |
| `setx` E=0 | 0.223 | 0.223 | 0.223 | 0.223 | 0.223 | - |
| `setx` E=1 | 0.240 | **0.155** | 0.134 | 0.129 | 0.128 | 0.341 |
| `setx` E=4 | 0.419 | 0.211 | **0.124** | 0.113 | **0.111** | 0.525 |
| `prefix` E=16 | 0.594 | 0.333 | 0.240 | **0.122** | 0.221 | 0.676 |
| `setx` E=16 | 0.337 | 0.869 | 0.188 | **0.108** | 0.102 | 1.055 |
| `setx` E~U[1,16] | 0.326 | 0.174 | 0.131 | 0.111 | 0.106 | 0.697 |
| `prefix` E=4, 6M | 0.301 | 0.155 | **0.108** | 0.211 | 0.310 | 0.485 |
| `setx` E=4, 6M | 0.341 | 0.181 | **0.109** | 0.103 | 0.102 | 0.554 |
| `pfn2` E=0 | 0.222 | 0.223 | 0.223 | 0.223 | 0.223 | - |
| `pfn2` E=4 | 0.666 | 0.211 | **0.179** | 0.176 | 0.178 | 0.515 |
| `pfn2` E=16 | 0.332 | 0.273 | 0.179 | **0.160** | 0.158 | 0.652 |
| `pfn2` E=16, context loss | 0.227 | 0.254 | 0.161 | **0.135** | 0.131 | 0.658 |
| `pfn2` E~U[1,16], context loss | 0.227 | 0.181 | 0.151 | 0.138 | 0.136 | 0.614 |

Bold marks the training E (for `setx` E=4, also its best). The 6M models are about 5× larger; the
6M E=0 baseline (`prefix`) is 0.217. Findings:
- **Evidence halves the error.** `setx` trained with E=4 goes from 0.223 (the E=0 model) to 0.111 at
  E=32, and the same pattern holds on pool grammars (`seen_kl`). The E=0 baselines of every arm
  match closely (0.222-0.226), so the gain is not from extra parameters.
- **The set architecture extrapolates in E, the prefix does not.** `setx` keeps improving past its
  training E (E=1 → 0.128 at E=32). `prefix` is best at its training length and degrades sharply
  beyond it (E=4 → 0.324 at E=32), as concatenation runs into unseen positions and context lengths.
  This is the TabPFN property the design asked for: an exchangeable set that scales with test-time
  evidence. Trained only at E=16, `setx` fails at small E (0.869 at E=1); training with E ~ U[1, 16]
  keeps nearly the same best (0.106) and works at every E.
- **Evidence beats parameters here.** With 32 documents, `setx` E=4 at 1.3M (0.111) is far better than
  the 6M model without evidence (0.217). Growing the evidence model from 1.3M to 6M adds only 0.009.
- **Models trained with evidence depend on it.** At E=0 they are worse than the baselines, up to 0.42
  for `setx` E=4. Evidence from a wrong grammar is worse still (0.34-0.66). Robustness to bad
  neighbors therefore has to be trained explicitly: mixed E including 0, and distractors.
- **`pfn2` does not beat plain `setx`.** Its best is 0.131 at E=32 (E=16 with context loss), against
  0.111 for `setx`. Pooling each document into 8 summaries loses information the query needs. The
  context-document loss is the useful part of v2: with it, E=16 improves from 0.160 to 0.135 and the
  E=0 fallback from 0.332 to 0.227.
- **Completion accuracy stays near 0** (≤ 1.6%) for every arm. cfg3f strings are about 250 tokens,
  and one wrong token fails the whole completion, so KL is the informative metric here.

Since oracle evidence works and similarity retrieval does not, **the bottleneck is retrieval, not
in-context inference**.

### Real document-level retrieval in place of the oracle

`npscale/docretrieval.py` evaluates the finished evidence models with real retrieval and no retraining.
- **Datastore:** the 4,096 evidence documents of the 128 unseen grammars, plus 0, 65k or 524k
  distractor documents from the training pool.
- **Query:** only the query's first 64 tokens. Besides whole-document KL, it reports NLL on the tokens
  after position 64, which is leak-free; NLL differences there equal KL differences.
- **Retrieval:** documents rather than chunks, by cosine similarity, with three key spaces:
  - a hashed n-gram bag of the whole document;
  - mean-pooled hidden states of the frozen `ev_prefix_E0_1.3M` model;
  - a small MLP over both, trained with InfoNCE on pool grammars (positive pair: a 64-token prefix and
    another document of the same grammar). It is tested on unseen grammars.

Same-grammar precision of the top-E documents (chance is under 1%):

| Key space | No distractors, E=1 / 4 / 16 | +65k distractors | +524k distractors |
|---|---|---|---|
| n-gram bag | 0.77 / 0.75 / 0.64 | 0.37 / 0.34 / 0.26 | 0.18 / 0.16 / 0.12 |
| learned (InfoNCE) | 0.78 / 0.76 / 0.70 | 0.34 / 0.33 / 0.29 | 0.15 / 0.15 / 0.13 |
| mean-pooled LM state | 0.03 / 0.02 / 0.02 | 0.00 | 0.00 |

**Use the leak-free metric.** Whole-document KL is inflated whenever evidence is retrieved. The
documents are chosen by n-gram similarity to the query's first 64 tokens, so they partly contain those
tokens, and the reader predicts them better. Models trained on retrieved evidence learn to exploit
this. Their whole-document KL even improves as distractors are added: 0.158 → 0.133 at E=16, because
more distractors bring closer look-alikes of the prefix. On tokens after position 64 the effect
disappears. All numbers below are therefore NLL on query tokens after position 64 (nats/token; the
true entropy is the same for every row, so differences equal KL differences). Oracle-evidence results
are unaffected, since oracle documents are chosen by grammar label.

NLL after position 64 with E=16 evidence documents, n-gram keys (learned keys are within ±0.01).
The parameter-matched no-evidence baseline (`setx` E=0) is **1.0035**:

| Reader | Its E=0 | Oracle | Retrieved, no distractors | +65k | +524k | Random docs |
|---|---|---|---|---|---|---|
| `setx` E=4, trained on oracle evidence | 1.191 | 0.911 | 0.961 | 1.012 | 1.037 | 1.104 |
| `setx` E=4, 6M, trained on oracle evidence | 1.039 | 0.902 | 0.954 | - | 1.036 | - |
| `setx` E=4, trained on retrieved evidence | 1.020 | 0.968 | 0.984 | 1.002 | 1.007 | 1.015 |
| `setx` E~U[0,8], trained on retrieved evidence | 1.026 | 0.995 | 1.003 | 1.015 | 1.020 | 1.028 |

- **Document-level retrieval finds the grammar where chunk-level retrieval could not.** Precision is
  0.75 with no distractors, against ≤ 1.5% for 64-token chunks. A whole document carries enough
  n-gram statistics to identify its grammar. A pooled hidden state of a model trained on many grammars
  does not, so kNN-LM-style keys are the wrong space for this task.
- **But at realistic datastore sizes, retrieved evidence gives no gain.** Against the 1.0035 baseline,
  oracle evidence gains 0.09. Retrieval gains 0.04 with no distractors and nothing with 524k, where
  84-88% of the retrieved documents are from other grammars. The oracle-trained reader is even hurt by
  them (1.037).
- **Training on retrieved evidence makes the reader robust, but cautious.** It is never worse than the
  baseline (1.007 at 524k), but it also uses good evidence less: 0.968 with oracle documents, against
  0.911 for the oracle-trained reader.
- **The learned key encoder does not beat n-grams.** Its contrastive loss plateaus near 2.5 nats (of
  ln 512 = 6.2).
### Closing the retrieval and reader gaps

`npscale/rerank.py` retrieves again as the query grows and reranks the top n-gram documents by the
frozen E=1 reader's likelihood of the observed query prefix. Every reported token is after the prefix
used for that retrieval. On the full 512-query evaluation with 524k distractors:

| Observed query tokens | n-gram precision@4 | Likelihood-reranked precision@4 |
|---|---|---|
| 64 | 0.155 | 0.457 |
| 128 | 0.461 | 0.824 |
| 256 | 0.785 | 0.989 |

The exact CFG posterior confirms that retrieval, not information, is the bottleneck. It identifies the
true grammar among 16,512 candidates with 99.2% top-1 accuracy from 64 tokens and 100% from 128.
Refreshing and reranking reduces leak-free NLL from the parameter-matched E=0 baseline of 1.0035 to
**0.9604** for the oracle-trained E=4 reader (0.9771 for the retrieval-trained reader). This closes the
quality gap at a realistic store size, but not the compute gap: scoring 256 candidates with a reader is
far more expensive than the GPT ladder. The iso-quality analysis in `analysis/evidence_scaling.py`
therefore marks every match through the 18M rung as `matched_more_flops`, not an equal-FLOP success.

Reader robustness experiments separate three changes:

| `setx` reader | KL E=0 | KL E=4 | KL E=32 | Wrong-grammar KL |
|---|---|---|---|---|
| Oracle E=4 | 0.419 | 0.124 | 0.111 | 0.525 |
| Oracle E=4 + context-document loss | **0.216** | **0.119** | **0.109** | 0.511 |
| Mixed correct/wrong E=4 | 0.248 | 0.132 | 0.120 | **0.367** |
| Mixed E=1-8 + context-document loss | 0.217 | 0.131 | 0.116 | 0.378 |
| Trained on P=128 n-gram retrieval | 0.314 | 0.177 | 0.153 | 0.514 |

The context-document loss restores a useful no-evidence fallback without sacrificing inference from
correct evidence. Mixed evidence makes the reader robust to bad retrieval, at a small cost on perfect
evidence. The combined reader is the practical choice: baseline-level E=0 behavior, 0.116 KL with 32
correct documents, and much less damage from a wrong set. With 4 correct plus 12 random wrong
documents, its NLL is 0.961, against 1.035 for the oracle-only context-loss reader. Training directly
on P=128 n-gram retrieval underperforms the graded mixture. Under full-store likelihood reranking, the
best robust reader reaches 0.959 NLL, essentially tied with the original oracle reader's 0.960.

The previously missing D2/D3 and memorization diagnostics are now in `npscale/evidence_diag.py`:

| Fixed oracle evidence (same documents for both methods) | Baseline | kNN-LM | `setx` |
|---|---|---|---|
| Overall NLL | 1.020 | 0.991 | **0.917** |
| Seen ending-8-gram NLL | 0.939 | 0.886 | **0.790** |
| Novel ending-8-gram NLL | 1.086 | 1.078 | **1.027** |
| Memorization NLL (query itself stored) | 1.020 | **0.174** | 0.876 |

So learned aggregation beats kNN-LM even when the neighbors are held fixed and improves genuinely new
compositions, answering D2 and D3. It does **not** retain kNN-LM's exact memorization strength; a copy
head or kNN gate remains necessary for that part of the original goal.

### kNN-LM mechanism and hybrid closeout

An exact-posterior 2×2 counterfactual separates the two possible kNN-LM failures. Candidate positions
and evaluation queries are fixed; only the retrieval distance and neighbor aggregation change.
`Hidden L2` is the conventional frozen-LM key space. `Posterior Hellinger` is an oracle distance
between exact CFG next-token distributions. `Hard vote` uses each neighbor's observed next token,
whereas `posterior mixture` averages its full exact next-token distribution.

| Held-out exact predictive KL | Hard vote | Posterior mixture |
|---|---:|---:|
| Hidden-state L2 retrieval | 2.0417 | 0.5698 |
| Exact-posterior Hellinger retrieval | 0.1716 | **0.0675** |

This is more precise than saying that kNN-LM merely draws a bad decision boundary. **Its hidden-state
distance puts predictively different prefixes in the same neighborhoods**, which is the larger error.
Even after fixing retrieval, one sampled continuation per neighbor is a noisy, overconfident estimate
of that neighbor's full predictive distribution, so fixed hard-label aggregation is independently
harmful.

A validation-calibrated logistic gate then mixed a robust `setx` reader with kNN-LM. The hard bypass
was restricted to an exact key match with validation-selected kNN vote consensus; key equality alone
is unsafe because the same CFG context can have several valid next tokens.

| Held-out slice | Robust `setx` | Gated hybrid + exact bypass | Gate |
|---|---:|---:|---|
| Same-grammar evidence, overall | **0.9246** | 0.9422 | ≤0.93: fail |
| Same-grammar evidence, novel 8-gram | **1.0316** | 1.0450 | ≤1.04: fail |
| Query stored, overall | 0.8896 | **0.1353** | ≤0.25: pass |
| Wrong-grammar evidence, overall | **1.0792** | 1.0886 | supported regression |

The hybrid restores exact recall, but its 0.0181-NLL oracle regression is statistically supported
(paired 95% CI [0.0162, 0.0201]); it also regresses under wrong evidence. It therefore fails the
joint go gate and is not expanded.

**Withdrawn:** the first 128-dimensional distillation run is invalid and does not test the method. It
reported same-candidate top-4 overlap 0.111 (gate 0.80), precision@4 0.000 at P=64/128/256 (gates
0.40/0.74/0.89), and refreshed NLL 1.0055 (gate 0.970); its precision@4 is at chance even without
distractors (0.014 versus 0.75 for raw n-gram cosine). The student scored candidates by a cosine of
unit vectors divided by temperature 2, so its logits spanned only ±0.5 while teacher scores separate the
best candidate from the median by 8-25 nats. Re-fitting on the same cached labels with a learnable
logit scale raises no-distractor precision@4 to 0.25/0.47/0.64, and 0.47/0.71/0.83 with an n-gram
residual; both remain below raw n-grams because only 256 labelled queries were used.

The corrected run (`runs/keydistill_v2.json`: learnable scale, n-gram residual, grammar InfoNCE weight
0.5, 4,096 labelled queries, 4,000 steps) trains properly but still trails raw n-gram cosine at every
store size, so it fails on merit rather than by bug:

| Store | Student precision@4, P=64 / 128 / 256 | Raw n-gram precision@4 | Refreshed NLL, `ev_setx_E4` / `ev_setx_ret_E4` |
|---|---|---|---|
| No distractors | 0.701 / 0.934 / 0.977 | 0.770 / 0.961 / 0.988 | 0.929 / 0.963 |
| 65k distractors | 0.299 / 0.631 / 0.832 | 0.361 / 0.727 / 0.896 | 0.966 / 0.976 |
| 524k distractors | 0.117 / 0.375 / 0.656 | 0.152 / 0.514 / 0.795 | 1.001 / 0.986 |

Same-candidate top-4 overlap with the teacher is 0.30-0.33 (gate 0.80). The search cost passes the
gate: 0.68B FLOPs per query for the 640-d index (128 learned plus 512 n-gram dimensions). The student
learns which grammar a document comes from, but cannot reproduce the likelihood ranking from 512-d
hashed n-gram counts. The input representation, not the loss, is now the limit.

Finally, the expensive real-text teacher itself fails the prerequisite store-swap test. Replacing the
FineWeb store with Wikipedia improves Wikipedia NLL by only **0.00043** (paired 95% CI
[-0.00037, 0.00120]), versus the required 0.05. Per the pre-registered stop rule, no real-text
hybrid/distillation sweep was launched.

### Cluster-likelihood retrieval with Bayesian averaging

A loss budget on the 512 `rerank_full` queries (same readers, leak-free NLL after P=64, only the
evidence changes) locates the remaining failure in the reader, not just the retriever. Splitting
queries by the number of correct documents among four retrieved ones, four correct documents improve
the context-loss reader by 0.08-0.10 nats/token, while zero correct documents cost 0.14-0.25. Wrong
evidence costs more than right evidence helps, so plain retrieval only pays above roughly 60-70%
precision, and raising precision with a better top-1 retriever does not lower NLL.

`npscale/clusterbma.py` addresses both sides:

- **Retrieval unit and score.** The store is clustered with spherical k-means on hashed n-gram
  features. Each cluster gets an add-0.5 terminal n-gram LM (orders 2/4/6/8, equal-weight mixture),
  and clusters are ranked by the likelihood of the observed query prefix. Each of the top K clusters
  supplies one evidence set: its E=4 documents nearest the prefix.
- **Online Bayesian averaging.** The reader runs once with no evidence and once per cluster set. At
  each position, every hypothesis is weighted by its likelihood of all earlier query tokens, so the
  mixture uses only observed text. Retrieval is refreshed at P=64, 128 and 256, exactly as in
  `rerank.py`.

Results on the full store (524k distractors; `runs/clusterbma.json`). Differences are against the
256-candidate likelihood reranker, recomputed per query on identical tokens, with paired 95%
query-bootstrap intervals. FLOPs are uncached inference per query in the
`analysis/evidence_scaling.py` convention:

| Context-loss reader `ev_setx_ctx_E4_1.3M` | NLL | Minus reranker [95% CI] | GFLOPs/query |
|---|---|---|---|
| No evidence | 0.9941 | +0.0355 [0.0308, 0.0399] | 0.7 |
| Likelihood reranker, R=256 | 0.9586 | - | 1,224 |
| Top cluster only, no averaging (16,512 clusters) | 1.0196 | +0.0610 [0.0536, 0.0687] | - |
| Averaging, 65,536 clusters, top 1 | 0.9599 | +0.0013 [-0.0027, 0.0053] | 13.8 |
| Averaging, 65,536 clusters, top 3 | 0.9528 | -0.0058 [-0.0097, -0.0017] | 37.4 |
| Averaging, 65,536 clusters, top 8 | 0.9444 | -0.0142 [-0.0179, -0.0104] | 96.4 |
| Averaging, 65,536 clusters, top 16 | **0.9393** | **-0.0193 [-0.0231, -0.0155]** | 190.8 |
| Oracle evidence, E=4 | 0.9169 | - | - |

Averaging over 16 clusters beats the reranker by 0.019 nats/token at 6.4x fewer FLOPs and closes 71%
of the no-evidence-to-oracle gap, against 46% for the reranker. With one cluster it ties the reranker
at 1/89 of its cost. The robust mixed reader `ev_setx_mix_E1-8_ctx_1.3M` follows the same pattern
(reranker 0.9623; top 16 at 65,536 clusters 0.9464, -0.0159 [-0.0189, -0.0128]), but the sharper
context-loss reader is better once averaging handles wrong evidence.

The number of clusters does not need to match the true number of grammars (16,512); over-clustering
is best. Context-loss reader NLL with averaging over the top 16:

| Clusters | Mean size | Top-16 recall at P=64 / 128 / 256 | NLL | Minus reranker [95% CI] |
|---|---|---|---|---|
| 4,096 | 129 | 0.67 / 0.92 / 1.00 | 0.9601 | +0.0015 [-0.0024, 0.0055] |
| 16,512 | 32 | 0.75 / 0.91 / 1.00 | 0.9446 | -0.0140 [-0.0180, -0.0102] |
| 65,536 | 8 | 0.72 / 0.92 / 1.00 | 0.9393 | -0.0193 [-0.0231, -0.0155] |

Most of the remaining gap is early in the query. With 65,536 clusters and averaging over 16, segment
NLL is 0.952 / 0.930 / 0.944 for tokens 64-128 / 128-256 / 256+, against 0.903 / 0.919 / 0.942 with
oracle evidence.

**Against the GPT ladder at equal inference FLOPs.** `npscale/clusterbma_cost.py` sweeps the
documents per hypothesis (E = 1, 2, 4), the number of averaged clusters (1-4), and whether retrieval
is refreshed at P=64/128/256 or done once at P=64 ("fixed"). Retrieval for the fixed mode happens
once per query, so the reader runs once over the query per hypothesis.
- **Scope:** it uses the context-loss reader with 65,536 clusters, on the same 512 queries and the
  same 99,540 tokens after P=64 as the E=0 GPT runs.
- **Statistics:** differences are paired, with 95% query-bootstrap intervals.
- **FLOPs:** uncached, with no evidence key/value cache. Every reader pass runs over the full
  evidence and query, and cluster scoring plus document selection are included
  (`runs/clusterbma_cost.json`).

| Configuration | Reader params | NLL | Minus GPT 18M [95% CI] | GFLOPs/query |
|---|---|---|---|---|
| GPT 1.3M (E=0) | 1.3M | 1.0084 | +0.0160 | 0.74 |
| GPT 6M (E=0) | 6M | 0.9964 | +0.0039 | 3.67 |
| GPT 18M (E=0) | 18M | 0.9925 | - | 10.05 |
| Fixed, E=1, top 1 | 1.3M | 0.9926 | +0.0002 [-0.0027, 0.0031] | 2.68 |
| Fixed, E=2, top 1 | 1.3M | 0.9840 | -0.0085 [-0.0118, -0.0052] | 3.63 |
| Fixed, E=4, top 1 | 1.3M | 0.9802 | -0.0122 [-0.0158, -0.0089] | 5.53 |
| Refreshed, E=2, top 1 | 1.3M | **0.9680** | **-0.0245 [-0.0280, -0.0209]** | 9.10 |
| Refreshed, E=4, top 1 | 1.3M | 0.9599 | -0.0325 [-0.0363, -0.0289] | 13.81 |
| Refreshed, E=4, top 4 | 1.3M | 0.9507 | -0.0418 [-0.0458, -0.0379] | 49.22 |

**Without any evidence cache, the 1.3M reader beats GPT 18M at lower inference cost.**
- **Fixed E=2:** at the FLOPs of GPT 6M (3.6 GFLOPs), it beats GPT 18M by 0.0085 nats/token, using
  36% of GPT 18M's FLOPs.
- **Refreshed E=2:** below GPT 18M's FLOPs, it beats GPT 18M by 0.0245.
- **Fixed E=1:** it ties GPT 18M at 27% of the FLOPs.
- **Where the extra compute should go:** at a fixed budget, more documents per hypothesis beat more
  averaged clusters. For example, at about 9 GFLOPs, refreshed E=2 top 1 reaches 0.968, while
  fixed E=1 top 4 reaches 0.991 and fixed E=2 top 3 reaches 0.977. Refreshing retrieval as the
  query grows is worth more than a second hypothesis.
- **Memory:** the store needs the raw tokens (about 141M) and dense per-cluster count tables
  (about 1.9 GB float32 at 65,536 clusters). Precomputed evidence key/value states, about 436 GB,
  are no longer needed for the FLOP claim.
- **Training cost:** the reader also uses about half of GPT 18M's training FLOPs (3.0e16 vs
  5.8e16).

### kNN-LM hypotheses inside the average: memorization without regression

`npscale/clusterbma_knn.py` adds token-level kNN-LM to the cluster average as extra hypotheses
rather than through a learned gate:
- **Hypotheses:** the reader without evidence, the reader with each of the top 16 cluster evidence
  sets (as above), and `(1 - lam) p_reader + lam p_kNN` for kNN temperatures 0.03 / 0.1 / 0.3 / 1.0
  times lam = 0.1 / 0.25 / 0.5 / 0.9 / 0.99 / 0.999 (24 kNN hypotheses).
- **kNN store:** final hidden states of the frozen E=0 GPT `ev_prefix_E0_1.3M` (128-d, k = 32) over
  30M tokens: the unseen-grammar evidence, the evaluation queries and pool text.
- **Conditions:** `heldout` excludes each query's own document from the kNN search; `memorized` does
  not, so the query is retrievable token by token. The document store is identical in both.
- **Weighting** (`npscale/mixvariants.py`): flat Bayesian averaging; a grouped prior that gives 1/3
  each to {no evidence}, {document sets} and {kNN}; and fixed-share switching (Herbster-Warmuth),
  which mixes a fraction alpha of the prior back in after every token so the weights can move
  within a query.

Context-loss reader `ev_setx_ctx_E4_1.3M`, same 512 queries and 99,540 tokens as above, exact kNN
search (`runs/clusterbma_knn_temps.json`). Differences are against document-only averaging, with
paired 95% query-bootstrap intervals:

| Hypotheses averaged | Held-out NLL | Minus documents only [95% CI] | Memorized NLL |
|---|---|---|---|
| No evidence | 0.9941 | +0.0548 | 0.9941 |
| Documents only (top 16 clusters) | 0.9393 | - | 0.9393 |
| kNN only (no evidence + 24 kNN) | 0.9965 | +0.0572 | 0.0024 |
| Documents + kNN, flat prior | 0.9383 | -0.0010 [-0.0012, -0.0007] | 0.0024 |
| Documents + kNN, grouped prior | 0.9375 | -0.0017 [-0.0021, -0.0014] | 0.0024 |
| Grouped prior, fixed share alpha = 0.001 | **0.9361** | **-0.0032 [-0.0040, -0.0024]** | 0.0033 |
| Grouped prior, fixed share alpha = 0.01 | 0.9410 | +0.0018 [0.0004, 0.0030] | 0.0118 |
| Best single fixed interpolation for held-out (T = 1.0, lam = 0.1) | 0.9935 | - | 0.8684 |
| Best single hypothesis per query (oracle) | 0.9212 | -0.0181 | 0.0006 |

**This closes the memorization gap without a quality cost.** The calibrated gate of the previous
section reached 0.135 memorized NLL at a 0.018 regression on held-out text. Averaging reaches
0.0024-0.0033 memorized NLL, against 0.94 without kNN, and is slightly *better* on held-out text than
document-only averaging. No fixed interpolation does both: the setting that is safe on held-out text
(T = 1.0, lam = 0.1) leaves memorized NLL at 0.87, and the one that memorizes (T = 0.03, lam = 0.999,
0.0006) gives 4.23 on held-out text.
- **Sharp kNN hypotheses are needed.** With only T = 1.0 (`runs/clusterbma_knn.json`), memorized NLL
  stops at 0.306, because even lam = 0.9 keeps the reader's mass on other tokens.
- **Switching helps only a little.** alpha = 0.001 adds 0.0015 on held-out text; alpha >= 0.01 is
  worse than no switching.
- **Approximate search is enough.** A faiss IVF-Flat index with 4,096 lists gives the same NLL as
  exact search to four decimals at 8, 32 and 128 probes in both conditions
  (`runs/clusterbma_knn_ivf.json`). Search cost falls from 7.68 GFLOPs per scored token (exact, 30M
  keys) to 0.016 GFLOPs at 8 probes, about 480x less. The kNN hypotheses reuse the reader's
  no-evidence pass, so they add only the key-model pass and the search.

### Real-text results

FineWeb-Edu, 400M training tokens (= the datastore), one pass, GPT-2 tokenizer. Held-out NLL is in
nats/token on 1000 × 512-token windows from unseen documents. `seen8` is the 4.5% of tokens whose
8-gram also occurs in the training corpus.

| Model | Non-emb. params | Held-out NLL | seen8 | novel8 | No retrieval | Wiki NLL | Wiki NLL, Wikipedia added to store | LAMBADA acc | HellaSwag acc_norm | ARC-Easy acc |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT r20M | 18.9M | 3.693 | 2.983 | 3.706 | - | 4.299 | - | 0.129 | 0.272 | 0.415 |
| GPT r40M | 39.4M | 3.582 | 2.849 | 3.594 | - | 4.186 | - | 0.132 | 0.275 | 0.426 |
| GPT r85M | 85.1M | 3.490 | 2.745 | 3.504 | - | 4.082 | - | 0.151 | 0.280 | 0.439 |
| `setx` r20M, document retrieval | 25.2M | 3.684 | 3.077 | 3.711 | 3.880 | 4.240 | 4.239 | 0.114 | 0.269 | 0.390 |
| PFN-LM v1 r20M | 24.2M | 3.682 | 2.969 | 3.694 | 3.685 | 4.292 | 4.292 | 0.123 | 0.271 | 0.418 |
| PFN-LM v1 r40M | 47.6M | 3.582 | 2.853 | 3.595 | 3.586 | 4.193 | 4.193 | 0.138 | 0.273 | 0.433 |
| RETRO-style r20M (L0) | 24.2M | 4.819 | 3.721 | 4.860 | 4.807 | 5.730 | 5.714 | 0.016 | 0.266 | 0.346 |

Token-level kNN-LM on the GPT models: a 20M-token store (the first 20M training tokens), keys projected
to 128 dimensions, k = 32, best temperature and interpolation weight for each column. The seen8 / novel8
split here is relative to the 20M-token store.

| Base model | Held-out: LM → kNN-LM | seen8 | novel8 | Text in the store | Wiki | Wiki, Wikipedia added to store |
|---|---|---|---|---|---|---|
| r20M | 3.732 → 3.712 | 1.770 → 1.535 | 3.724 → 3.706 | 3.799 → 0.531 | 4.331 → 4.302 | 4.331 → 3.885 |
| r40M | 3.621 → 3.608 | 1.643 → 1.446 | 3.612 → 3.601 | 3.678 → 0.522 | 4.216 → 4.197 | 4.216 → 3.788 |

- PFN-LM v1 gets 0.003-0.004 nats/token from retrieval and nothing from the Wikipedia datastore. Its
  gains over the GPT ladder are no larger than its extra parameters would give.
- The new document-level `setx` reader genuinely uses retrieval (3.880 without it, 3.684 with it),
  unlike v1. However, its 25.2M non-embedding parameters do not beat the parameter/FLOP frontier:
  GPT r20M is essentially tied at 3.693 and GPT r40M reaches 3.582. Swapping FineWeb evidence for
  Wikipedia also changes Wikipedia NLL only from 4.240 to 4.239, so it has not inherited kNN-LM's
  editable-memory advantage on real text.
- kNN-LM helps where the exact text is in the store (3.8 → 0.53) and on repeated 8-grams, barely on
  novel text (−0.01 to −0.02). Adding Wikipedia to the store gives a large gain on Wikipedia (−0.43 to −0.45),
  more than doubling the model size does (r20M → r85M: −0.22). That gain is the editable, swappable
  memory that PFN-LM is meant to keep.
- RETRO-style training with L0 leakage learns to copy (train NLL 0.84 with its own document
  retrievable, 4.89 without) and generalizes far worse than every other model.
- The benchmarks are near chance at this scale: HellaSwag 0.27-0.28, ARC-Easy 0.42-0.44. They separate
  only RETRO-style from the rest. For PFN-LM, retrieval reaches 98% of LAMBADA items but only 69% of
  HellaSwag and 4% of ARC-Easy items, because block 0 (the first 64 tokens) never retrieves.

### Real-text evidence sensitivity

`npscale/rt_evidence.py` asks whether the real-text readers use what their evidence says. It scores
512 held-out windows from documents long enough to have text after the 513-token window, with NLL
after the 64-token retrieval prefix. "Same document" means chunks taken from after the window in
the query's own document: they share its topic but not the scored tokens.

**The `setx` reader is blind to evidence content.** Its 0.2-nat retrieval gain comes from having
some evidence present, not from what the evidence says (`runs/rt_setx_r20M/oracle.json`):

| `setx` r20M evidence (E=4) | FineWeb NLL | Wikipedia NLL |
|---|---|---|
| None | 3.889 | 4.458 |
| 4 random store documents | 3.693 | 4.212 |
| 4 n-gram-retrieved documents | 3.693 | 4.212 |
| 1 same-document chunk + 3 retrieved | 3.694 | 4.212 |
| 4 same-document chunks | 3.699 | 4.218 |

This is why reranking (+0.0016) and the store swap (+0.0004) did nothing: no choice of documents
can move this reader. Fine-tuning it for 50M tokens, with half of the evidence slots filled by
same-document chunks and 15% by random documents (`rt_evidence finetune`, `runs/rt_setx_r20M_mixev`),
changes little. Four same-document chunks then beat random ones by 0.003 nats on FineWeb and by
nothing on Wikipedia.

**The information is there, and in-context reading gets it.** Prepending one 256-token
same-document chunk to the context of the plain GPT r20M, which was never trained for this,
improves NLL against a chunk from another document by 0.047 [0.043, 0.052] on FineWeb and by
0.080 [0.072, 0.088] on Wikipedia (`runs/rt_param_r20M/ceiling.json`). The failure is in the
exchangeable cross-attention path, not in the data.

**GPT reader with Bayesian averaging: the first real-text store-swap gain.** For each window, the
setup is:
1. Retrieve the top 16 store documents from the 64-token prefix (n-gram index).
2. Run GPT r20M once with each document in its context, plus once with no evidence.
3. Average the runs online, weighting each by its likelihood of the tokens seen so far, exactly as
   in the synthetic method (`runs/rt_param_r20M/gpt_bma.json`).

| Held-out text | Store | No evidence | Top-1 document only | Average, top 4 | Average, top 16 | Top 16 minus none [95% CI] |
|---|---|---|---|---|---|---|
| FineWeb | FineWeb | 3.6395 | 3.6480 | 3.6388 | 3.6378 | -0.0018 [-0.0032, -0.0006] |
| Wikipedia | FineWeb | 4.2501 | 4.2615 | 4.2450 | 4.2436 | -0.0065 [-0.0124, -0.0021] |
| Wikipedia | Wikipedia | 4.2501 | 4.2502 | 4.2320 | **4.2227** | **-0.0275 [-0.0325, -0.0232]** |

- **Store swap:** replacing the FineWeb store by Wikipedia improves Wikipedia NLL by 0.021
  [0.014, 0.028]. The `setx` reader got 0.0004. This is the first real-text store-swap gain, but it
  is still below the 0.05 gate.
- **Averaging is required:** a single retrieved document in context hurts.
- **Still growing:** the gain keeps increasing from 4 to 16 documents.
- **No help on general text:** on FineWeb the gain is negligible.
- **Not compute-competitive:** averaging over 16 documents costs about 33 r20M passes, so it does
  not compete with GPT r40M at equal FLOPs.
- **Retrieval is the bottleneck:** the same-document ceiling (0.05-0.08 from one chunk) shows how
  far the hashed n-gram first stage is from relevant evidence.

**kNN-LM hypotheses in the real-text average.** `rt_evidence knn_bma` adds `(1 - lam) p_GPT + lam p_kNN`
hypotheses (lam = 0.1 / 0.25 / 0.5 / 0.9) to the GPT r20M average above:
- **kNN store:** 20M tokens of the same store as the documents, FineWeb or Wikipedia. Keys are the
  model's final hidden states, k = 32, temperature 0.3 times the median top-1 distance.
- **Memorization slice:** "FineWeb in store" is 512 windows taken from the kNN store itself.
- **Weighting:** `rt_evidence mix_variants` re-scores the saved log-probs with the weighting schemes
  of the synthetic section (`runs/rt_param_r20M/knn_bma.json`, `runs/rt_param_r20M/mix_variants.json`).

| GPT r20M, 512 windows | FineWeb val, FineWeb store | Wikipedia val, FineWeb store | Wikipedia val, Wikipedia store | FineWeb in store |
|---|---|---|---|---|
| No evidence | 3.6395 | 4.2501 | 4.2501 | 3.7861 |
| Documents only (top 16) | 3.6378 | 4.2436 | 4.2227 | 3.3702 |
| kNN only | 3.6179 | 4.2251 | 3.7964 | **0.0904** |
| Documents + kNN, grouped prior | 3.6166 | 4.2195 | 3.8009 | 0.0949 |
| Grouped prior, fixed share alpha = 0.01 | **3.6134** | **4.2168** | **3.7955** | 0.1040 |
| Best fixed interpolation (lam = 0.1) | 3.6163 | 4.2225 | 3.8378 | 1.5729 |
| Best single hypothesis per window (oracle) | 3.6049 | 4.2070 | 3.7884 | 0.0821 |

- **Store swap passes the 0.05 gate.** Replacing the FineWeb store with Wikipedia improves Wikipedia
  NLL by 0.421 [0.392, 0.454] with documents + kNN (fixed share 0.01), against 0.021 with documents
  only. The kNN hypotheses carry almost all of it (0.429 alone).
- **Memorization is kept:** text in the store drops from 3.79 to 0.09-0.10. The best fixed
  interpolation reaches only 1.57.
- **Documents add little on top of kNN.** Against kNN-only averaging, documents with fixed share 0.01
  gain 0.0045 [0.0034, 0.0059] on FineWeb and 0.0083 [0.0042, 0.0141] on Wikipedia with the FineWeb
  store, and nothing significant with the Wikipedia store (-0.0009 [-0.0023, 0.0006]).
- **Swapping out FineWeb costs FineWeb text** 0.013 [0.006, 0.025] with kNN, against 0.0015 for
  documents only.

**Dense first-stage retrieval** (`npscale/rt_retrieval.py`, `runs/rt_param_r20M/retrieval.json`).
- **Question:** how much of the same-document ceiling each retriever recovers, using the
  document-only GPT r20M average over the top 16 store windows.
- **Windows:** 512 windows from documents with four 256-token chunks after the query window, so
  absolute NLL differs from the tables above. The ceiling averages over those four chunks.
- **Retrievers:** dense means all-MiniLM-L6-v2 embeddings of the decoded text. Union takes the top 8
  of n-gram and of dense. "Refresh" retrieves again from the first 128 tokens.
- **Statistics:** differences are against no evidence, with paired 95% intervals. Each corpus uses
  its own store.

| Retrieval (average over top 16) | FineWeb minus none [95% CI] | Share of ceiling | Wikipedia minus none [95% CI] | Share of ceiling |
|---|---|---|---|---|
| Same-document chunks (ceiling) | -0.0497 [-0.0555, -0.0442] | 1.00 | -0.1101 [-0.1191, -0.1011] | 1.00 |
| n-gram, fixed | -0.0041 [-0.0077, -0.0015] | 0.08 | -0.0255 [-0.0304, -0.0216] | 0.23 |
| n-gram, refresh | -0.0048 [-0.0085, -0.0021] | 0.10 | -0.0274 [-0.0334, -0.0226] | 0.25 |
| Dense, top 1 only | -0.0049 [-0.0079, -0.0019] | 0.10 | -0.0288 [-0.0371, -0.0215] | 0.26 |
| Dense, fixed | -0.0228 [-0.0272, -0.0188] | 0.46 | **-0.0767 [-0.0864, -0.0675]** | **0.70** |
| Dense, refresh | **-0.0259 [-0.0306, -0.0216]** | **0.52** | -0.0765 [-0.0861, -0.0673] | 0.70 |
| Union, refresh | -0.0237 [-0.0291, -0.0190] | 0.48 | -0.0699 [-0.0797, -0.0609] | 0.64 |

Dense retrieval recovers about 5x more of the ceiling than hashed n-grams on FineWeb and 3x more on
Wikipedia. Adding n-gram candidates (union) hurts, and refreshing barely helps.

### Dense retrieval, the GPT ladder and kNN store size on real text

`rt_evidence knn_bma --retriever dense` reruns the documents + kNN average above with the top 16
MiniLM-retrieved windows instead of n-gram ones; all other settings are unchanged. The
`docs + kNN` rows use the grouped prior with fixed share 0.01, the best real-text rule found with
n-gram retrieval (`runs/rt_param_r20M/knn_bma_dense.json`, `runs/rt_param_r20M/mix_variants_dense.json`).

| GPT r20M, 512 windows | FineWeb val, FineWeb store | Wikipedia val, FineWeb store | Wikipedia val, Wikipedia store | FineWeb in store |
|---|---|---|---|---|
| No evidence | 3.6395 | 4.2501 | 4.2501 | 3.7861 |
| n-gram documents | 3.6378 | 4.2436 | 4.2227 | 3.3702 |
| Dense documents | 3.6165 | 4.2158 | 4.1811 | 3.2734 |
| kNN only | 3.6179 | 4.2251 | 3.7964 | 0.0904 |
| n-gram documents + kNN | 3.6134 | 4.2168 | 3.7955 | 0.1040 |
| Dense documents + kNN | **3.5981** | **4.1957** | **3.7924** | 0.1040 |

- **The documents now add to kNN-LM.** On top of kNN-only averaging, dense documents gain 0.020
  [0.015, 0.026] on FineWeb and 0.029 [0.023, 0.037] on Wikipedia with the FineWeb store, against
  0.0045 and 0.0083 with n-gram documents.
- **Document store swap:** with documents alone, swapping to the Wikipedia store gains 0.035
  [0.023, 0.047] (n-gram: 0.021). The gain grows with the reader: 0.040 [0.029, 0.052] for r40M
  and **0.057 [0.045, 0.069] for r85M, the first documents-only swap gain past the 0.05 gate**. With
  kNN the swap gain stays at 0.38-0.40 for all three sizes.
- **No leakage behind the kNN swap gain** (`rt_evidence overlap`, `runs/rt_overlap.json`). Only 1.4%
  of scored Wikipedia targets have their 8-gram in the Wikipedia kNN store (0.28% for 13-grams,
  0.03% for 32-grams), so the 0.43 gain is domain adaptation, not copying.
- **IVF on real text costs a little.** IVF-Flat with 4,096 lists and 8 probes (11 MFLOPs per token,
  against 5.1 GFLOPs exact) loses 0.001-0.009 on the kNN rows; the documents + kNN (flat) swap
  gain is 0.392 instead of 0.399 (`runs/rt_param_r20M/knn_bma_dense_ivf.json`). On synthetic data it matched exact search.

**Equal inference FLOPs against the GPT ladder** (`npscale/rt_cost.py`, `runs/rt_cost.json`).
- **Readers:** every GPT size is run as the reader, with the FineWeb store and the same 512 windows.
- **FLOPs:** uncached per query. Each document hypothesis is a pass over [document; query] (512
  tokens). The query is MiniLM-encoded and searched against 0.9M windows. kNN search is the IVF
  index above; exact search would add about 1.3 TFLOPs per query.

| Reader + retrieval | GFLOPs/query | FineWeb NLL | Minus GPT r40M [95% CI] | Wikipedia NLL |
|---|---|---|---|---|
| GPT r20M | 23 | 3.6395 | +0.1125 [0.1068, 0.1184] | 4.2501 |
| r20M + kNN | 26 | 3.6179 | +0.0908 [0.0786, 0.1004] | 4.2251 |
| r20M + 4 documents + kNN | 218 | 3.6013 | +0.0743 [0.0615, 0.0853] | 4.2009 |
| r20M + 16 documents + kNN | 785 | 3.5981 | +0.0711 [0.0581, 0.0820] | 4.1957 |
| GPT r40M | 37 | 3.5270 | - | 4.1409 |
| r40M + kNN | 40 | 3.5111 | -0.0159 [-0.0266, -0.0094] | 4.1235 |
| r40M + 16 documents + kNN | 1,257 | 3.4926 | -0.0345 [-0.0462, -0.0257] | 4.0934 |
| GPT r85M | 65 | 3.4405 | -0.0866 [-0.0921, -0.0810] | 4.0452 |
| r85M + kNN | 67 | 3.4266 | -0.1004 [-0.1120, -0.0912] | 4.0302 |
| r85M + 16 documents + kNN | 2,171 | 3.4058 | -0.1213 [-0.1348, -0.1099] | 3.9968 |

- **Real text: no equal-FLOP win with a 20M-token kNN store.** The gain from retrieval is 0.035-0.041
  at every reader size and does not shrink as the reader grows. But one model doubling is worth
  0.09-0.11, so every retrieval row loses to the next GPT size at equal FLOPs.
- **kNN is almost free; documents are not.** With IVF, kNN adds 3 GFLOPs to a query and gains
  0.014-0.022 nats. Each document hypothesis costs about two reader passes.

**kNN store size** (FineWeb store, GPT r20M, dense documents; `--host_store` keeps the keys in CPU
memory; `runs/rt_param_r20M/knn_bma_dense_s*.json`):

| kNN store tokens | FineWeb val: kNN minus none [95% CI] | Wikipedia val: kNN minus none | Documents + kNN (flat), FineWeb |
|---|---|---|---|
| 20M | -0.0216 [-0.0326, -0.0146] | -0.0250 [-0.0291, -0.0210] | 3.6029 |
| 100M | -0.0747 [-0.0923, -0.0612] | -0.0899 [-0.1036, -0.0787] | 3.5630 |
| 400M (all training tokens) | **-0.1451 [-0.1712, -0.1229]** | **-0.1774 [-0.1988, -0.1572]** | 3.5001 |

The kNN gain grows steadily with store size: 0.022, 0.075 and 0.145 nats on FineWeb at 20M, 100M and
400M tokens, roughly +0.06 per 4x. At 400M it exceeds the r20M to r40M doubling (0.11).
- **Weighting:** with the grouped prior and fixed share 0.01, documents + kNN reach 3.4911 on FineWeb
  and 4.0685 on Wikipedia (`runs/rt_param_r20M/mix_variants_dense_s400M.json`). Next to the large
  store, documents add only 0.003.
- **Mostly not copying** (`rt_evidence overlap --lps`, `runs/rt_param_r20M/novel_knn_bma_dense*.json`).
  The check keeps only scored targets whose 13-gram is absent from the kNN store.
  - **20M store:** 99.8% of FineWeb targets qualify, and the kNN gain on them is 0.019.
  - **100M store:** 99.5% qualify, and the gain is 0.067.
  - **400M store:** 98.7% qualify, and the gain is 0.122 [0.109, 0.137]. On Wikipedia the gain is
    0.167, against 0.177 on all targets.
  - **One duplicate:** one of the 512 FineWeb validation windows is entirely made of 13-grams from
    the training set, so it is left out at 400M.
  - **Scale:** most of the gain is on new text, and it is about the size of a model doubling, which
    was measured on all targets.

**First real-text win over a larger GPT** (`runs/rt_cost.json`).
- **Result:** GPT r20M with the 400M-token kNN store reaches 3.4945 on FineWeb. That beats GPT r40M
  by 0.033 [0.010, 0.059], and on Wikipedia by 0.068 [0.047, 0.091]. It closes 73% of the gap
  from r20M to r85M (3.4405).
- **Inference cost, if approximate:** about 31 GFLOPs per query against r40M's 37. This assumes an
  IVF index that keeps the 20M store's mean list size (81,920 lists, 8 probes).
- **Inference cost, as measured:** the losses above come from exact search, which costs about
  26 TFLOPs per query. IVF at that list size has only been checked on the 20M store, where it lost
  0.001-0.009.
- **Memory:** the store holds 102 GB of fp16 keys, against r40M's extra 20M parameters.
- **Against r85M:** r20M + kNN is still 0.054 [0.028, 0.077] behind it on FineWeb, at under half
  its FLOPs.

### Research-question verdict

| Question from the research plan | Answer |
|---|---|
| D1: is the similarity space wrong? | **Yes.** Chunk and LM-state keys miss parse state; document statistics plus likelihood reranking recover the latent grammar. |
| D2: does learned aggregation beat fixed kNN aggregation? | **Yes.** With identical evidence, `setx` is 0.917 NLL versus 0.991. |
| D3: can the model produce novel compositions? | **Yes.** On targets whose ending 8-gram is absent from evidence, `setx` is 1.027 versus kNN-LM's 1.078. |
| D4: do leakage and train/test mismatch cause copying? | **Yes.** L0/RETRO memorizes and fails to generalize; inference-only RAG hurts. |
| D5: is broad task diversity required? | **Yes.** It teaches the shared inference procedure, although v1 stored that knowledge in weights until evidence became informative. |
| D6: does exchangeable set structure scale? | **Yes.** `setx` improves beyond its training E; prefix concatenation fails outside its trained length. |
| Can a small PFN-LM infer an unseen grammar from raw evidence? | **Yes with useful documents:** 0.223 → 0.103 oracle KL; 0.960 leak-free NLL with reranked retrieval at the full store. |
| Does it match a larger GPT at equal FLOPs? | **Yes, on synthetic data, uncached.** The 1.3M reader with cluster retrieval beats GPT 18M by 0.0085 nats/token (95% CI [0.0052, 0.0118]) at 3.6 vs 10.0 GFLOPs/query, and by 0.0245 at 9.1 GFLOPs. |
| Can cheap retrieval replace likelihood reranking? | **Yes, with Bayesian averaging.** Averaging the reader over no evidence and the top 16 likelihood-ranked clusters beats the R=256 reranker by 0.019 nats/token (95% CI [0.016, 0.023]) at 6.4x fewer FLOPs. |
| Does it retain kNN-LM memorization and store swapping? | **Yes, when kNN-LM hypotheses join the Bayesian average.** Synthetic: memorized NLL 0.0033 (0.94 without kNN) while held-out NLL improves on document-only averaging by 0.0032 [0.0024, 0.0040]; IVF search with 8 probes matches exact search. Real text: the Wikipedia store swap gains 0.421 [0.392, 0.454] and in-store text drops to 0.10, but the kNN hypotheses, not the documents, carry the swap gain. |
| Does the result transfer to real text? | **Not with `setx`.** The real-text `setx` reader ignores evidence content (random = retrieved = same-document evidence), even after fine-tuning on same-document evidence, while a plain GPT gains 0.05-0.08 from one same-document chunk in context. In-context reading with averaging transfers; cross-attention reading does not. |
| Why is kNN-LM poor on novel next-token prediction? | **Both geometry and aggregation.** Hidden-state neighborhoods mix different predictive posteriors; hard observed-token votes add a smaller independent error. |
| Can a calibrated kNN/`setx` hybrid preserve recall without a quality cost? | **Not with a gate; yes with averaging.** The calibrated gate reaches 0.135 memorization NLL but fails the quality and non-regression gates. Averaging the reader over document sets and kNN hypotheses reaches 0.0033 with no held-out regression. |
| Does it match a larger GPT on real text? | **Yes with the full training set as kNN store, pending approximate search.** GPT r20M + 400M-token kNN beats GPT r40M by 0.033 [0.010, 0.059] on FineWeb and 0.068 on Wikipedia, at an estimated 31 vs 37 GFLOPs/query with IVF (exact search: about 26 TFLOPs). With a 20M-token store, no retrieval setting beats the next GPT size at equal FLOPs. |
| Is the n-gram first stage the real-text retrieval bottleneck? | **Yes.** Dense MiniLM retrieval recovers 46-52% (FineWeb) and 70% (Wikipedia) of the same-document ceiling, against 8-10% and 23-25% for hashed n-grams. |
| Can the likelihood reranker be distilled into the tested 128-d keys? | **Not from hashed n-gram inputs.** After fixing a bounded-logit bug, the student reaches 0.12/0.38/0.66 full-store precision@4, below raw n-grams (0.15/0.51/0.80). |

**Go/no-go:** the diagnostic thesis is supported: a learned, exchangeable reader can infer from raw
evidence, and retrieval is the central bottleneck. The original end-to-end success criterion is a
**no-go for the current method**, because it misses exact memorization and editable-store gains on
real text. On synthetic data it now beats GPT 18M at 36% of its uncached inference FLOPs. Cluster-likelihood
retrieval with Bayesian averaging removes the reranking cost on synthetic data and is the method to
carry forward. On real text, the `setx` cross-attention reader ignores evidence content, so the
real-text version should read evidence in context, as a plain GPT does, and average over retrieved
documents. That gives a 0.021 store-swap gain, and better first-stage retrieval is the next lever. The
copy-gate follow-up fails its joint quality gates, and the corrected distillation run does not beat
raw n-grams; the present hybrid should not be scaled up.

Adding kNN-LM interpolations as extra hypotheses in the same Bayesian average, rather than gating
them, removes the memorization and store-swap objections. On synthetic data this costs no held-out
quality.

On real text, dense document retrieval makes documents useful next to kNN-LM, and pushes the
documents-only store swap past the 0.05 gate at r85M. With a 20M-token kNN store, retrieval is worth
0.035-0.041 at every reader size, but loses to the next GPT size at equal FLOPs. The full 400M-token
store changes this: GPT r20M then beats GPT r40M (3.4945 vs 3.5270). Two caveats remain:
- **Approximate search:** the compute win needs approximate search at 400M keys, and that has not
  been measured.
- **Mechanism:** the win comes from token-level kNN-LM. Documents add only 0.003 next to the large
  store, so it is not yet the learned inference over documents that PFN-LM set out to show.

Next steps:
1. An IVF or IVF-PQ index over the 400M keys, rerun with the same windows.
2. The 400M store with r40M and r85M readers, to see whether the gain persists up the ladder.
3. A real-text set reader that adds to the large kNN store.

## Repository layout

```
npscale/            library
  cfg.py            layered probabilistic CFGs: exact sampling, inside probabilities, parse annotations
  data.py           corpus specs (single / mix / meta), caching, batching, fresh held-out documents
  datastore.py      overlapping-chunk datastore (offsets only), n-gram / LM-state keys, leakage L0-L3
  model.py          GPT-2 decoder (abs or RoPE) + optional chunked cross-attention to a neighbor set
  train.py          train + evaluate one CFG run (arms: param, cca)
  evaluate.py       exact CFG metrics: KL to the true next-token distribution, CYK completion
                    accuracy, NT-boundary probes, neighbor parse-state precision (D1)
  knnlm.py          token-level kNN-LM on a frozen model, exact tiled GPU search
  diagnose.py       evaluation-only diagnostics on finished checkpoints (knn, rag, d1, d6)
  evidence.py       oracle-evidence experiments: prefix (in-context), setx (deep set cross-attention), pfn2
  rerank.py         refreshed n-gram retrieval, query expansion, reader-likelihood reranking
  evidence_diag.py  fixed-neighbor D2/D3 and memorization diagnostics
  evidence_knn.py   token-level kNN-LM baseline on the grammar-pool datastore
  keydistill.py     128-d likelihood-reranker distillation and full-store quality/compute gates
  clusterbma.py     cluster n-gram-LM retrieval with online Bayesian averaging over evidence sets
  clusterbma_cost.py  equal-inference-FLOP sweep of cluster averaging against the GPT ladder
  clusterbma_knn.py cluster averaging plus kNN-LM hypotheses: held-out / memorized, exact or IVF search
  mixvariants.py    weighting schemes for the averages: grouped prior, fixed share, oracle bounds
  rt_evidence.py    real-text evidence sensitivity: oracle test, mixed-evidence fine-tuning,
                    in-context ceiling, GPT reader with Bayesian averaging (documents and kNN-LM)
                    and store swap
  rt_retrieval.py   real-text first-stage retrievers (n-gram, dense MiniLM) against the ceiling
  realtext.py       FineWeb-Edu / Wikipedia pipeline: prepare, train, real-text kNN-LM
  benchmarks.py     zero-shot LAMBADA / HellaSwag / ARC-Easy
  disk_guard.py     aborts large writes when the home quota is nearly full
scripts/
  experiments.py    every experiment group: run name -> command line
  launch.py         submit groups to Slurm, skipping finished or queued runs
  fill_queue.sh     keep up to 16 jobs queued until all listed groups are submitted
  status.sh         one-screen summary: queue, finished runs, failed logs, disk use
  bench.py          seconds per training step for every size and arm
slurm/job.sbatch    one-GPU job wrapper (exits early if the GPU is occupied outside Slurm)
analysis/
  collect.py        runs/*/results.json + diagnose.json -> analysis/results.csv, summary table
  scaling.py        ladder, iso-quality, L(N, D_store) fit, task-diversity, cost frontier -> analysis/figs/
  evidence_scaling.py  evidence iso-quality, parameter/FLOP/storage accounting, cached/uncached costs
configs/cfg/        cfg3b ... cfg3k grammar definitions from facebookresearch/PhysicsLM4 (Apache-2.0)
tests/              consistency tests (incremental decoding equals the full forward pass, retrieval, ...)
docs/literature.md  literature notes
```

Not in git (see `.gitignore`): `data/` (cached corpora, real-text tokens), `runs/` (checkpoints,
metrics, Slurm logs), `.hf_cache/`, `.venv/`, `analysis/results.csv`, `analysis/figs/`.

## Setup

The code was run with Python 3.11, PyTorch 2.5.1 (CUDA 12.1) on V100 32GB GPUs (fp16 with loss scaling,
SDPA attention).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scipy matplotlib pytest faiss-cpu datasets tiktoken
export PYTHONPATH=$PWD
export HF_HOME=$PWD/.hf_cache      # real-text downloads stay inside the project
python -m pytest -q tests          # needs a GPU
```

`datasets` and `tiktoken` are only needed for real text. FAISS is optional: the CFG datastores use exact
GPU search.

## Running

### One CFG run

```bash
# plain GPT2-rope, 1.3M parameters, on cfg3f
python -m npscale.train --name ladder_cfg3f_rope_1.3M --spec single:cfg3f --arm param --pos rope --size 1.3M

# PFN-LM v1: set-encoded neighbors, leave-one-document-out (L2), varying k, neighbor dropout and noise
python -m npscale.train --name pfn_cfg3f_1.3M --spec single:cfg3f --arm cca --set_mode set --leak L2 \
    --k 4 --kmin 1 --ndrop 0.1 --noise 0.1 --size 1.3M
```

Each run writes `runs/NAME/{config.json, metrics.jsonl, model_fp16.pt, results.json}`.
`model_fp16.pt` holds the weights with the best validation loss. While training, the run keeps one
resumable `latest.pt`, which is deleted at the end.

Main options:

| Option | Values |
|---|---|
| `--spec` | `single:cfg3f`; `mix:K:alpha:seed` (K random grammars, Zipf frequencies); `meta:K:M:seed` (K grammars, M documents each) |
| `--arm` | `param` (no retrieval) or `cca` (chunked cross-attention to retrieved neighbors) |
| `--size` | `0.1M 0.4M 1.3M 6M 18M 86M` |
| `--pos` | `rope` or `abs` |
| `--leak` | `L0` no filter; `L1` drop chunks overlapping the target span; `L2` drop the whole source document; `L3` L2 plus MinHash near-duplicates |
| `--set_mode` | `set` (order-invariant set encoding, PFN-style) or `concat` (RETRO-style) |
| `--mode` | `sim` (similarity), `oracle` (same-grammar upper bound), `random` |
| `--key_model` | name of a finished `param` run whose contextual hidden states become the retrieval keys |

Retrieval is block-causal. The input is split into 32-token blocks, and block b gets k neighbors
retrieved with block b-1 as the key. Each neighbor is a 64-token value window.

### Diagnostics on finished checkpoints

```bash
python -m npscale.diagnose --run ladder_cfg3f_rope_1.3M --what knn rag d1   # parametric runs
python -m npscale.diagnose --run pfn_cfg3f_1.3M --what d6                   # retrieval runs
```

The results go to `runs/NAME/diagnose.json`. Partial progress is kept in `diagnose.json.part`, and an
interrupted job resumes from it.

### Oracle-evidence runs

```bash
python -m npscale.evidence --name ev_prefix_E4_1.3M --arm prefix --E 4 --size 1.3M
python -m npscale.evidence --name ev_setx_E16_1.3M --arm setx --E 16 --size 1.3M   # --emin 1: E ~ U[1, 16]
```

The first run builds the grammar pool, `data/pool_K16384_M32_s2000.npz` (about 3 minutes, 150MB).
`results.json` holds:
- `unseen_kl[E]`: unseen-grammar KL for every test-time E;
- `unseen_kl_wrong_grammar` and `unseen_kl_reversed`: the two controls;
- `seen_kl_E*`: KL on pool grammars;
- `unseen_acc_E*`: completion accuracy.

### Real text

```bash
python -m npscale.realtext prepare                       # FineWeb-Edu 400M tokens + Wikipedia, about 3GB
python -m npscale.realtext train --name rt_param_r20M --arm param --size r20M
python -m npscale.realtext train --name rt_pfn_r20M --arm cca --size r20M
python -m npscale.realtext knn --run rt_param_r20M       # token-level kNN-LM, 20M-token store
```

### Whole experiment matrix on Slurm

```bash
python scripts/launch.py ladder --dry          # print what would be submitted
nohup bash scripts/fill_queue.sh real ladder pfn_single d4_leak ablate d5_meta e3_mix dstore pfn_ctx diagnose &
bash scripts/status.sh
```

Groups (defined in `scripts/experiments.py`; every CFG run is 20k steps × 96 documents on a
100k-document corpus):

| Group | What it runs |
|---|---|
| `ladder` | GPT2-abs and GPT2-rope, 0.1M-86M, on cfg3b and cfg3f (main baseline, capacity wall) |
| `pfn_single` | PFN-LM 0.1M-18M and RETRO-style 0.4M-6M on cfg3f; PFN-LM on cfg3b |
| `d4_leak` | training leakage L0-L3 at 1.3M |
| `ablate` | PFN-LM without set encoding, without leave-one-out, with random retrieval |
| `d5_meta` | number of grammars K = 4 ... 4096, parametric versus PFN-LM, plus oracle and RETRO at K=256 |
| `e3_mix` | Zipf mixtures of 16 or 256 grammars, 0.4M-6M |
| `dstore` | corpus = datastore of 10k, 30k, 300k documents (L(N, D_store) fit) |
| `pfn_ctx` | PFN-LM with contextual LM-state keys from a frozen same-size model |
| `diagnose` | kNN-LM, RAG, D1 on parametric runs; D6 on PFN-LM runs |
| `real` | real-text param r20M/r40M/r85M, PFN-LM r20M/r40M, RETRO-style r20M, kNN-LM |
| `evidence` | oracle same-grammar evidence, prefix, setx and pfn2, E = 0 to 16, 1.3M and 6M (16,384-grammar pool) |

### Analysis

```bash
cd analysis
python collect.py [NAME_REGEX]   # results.csv + summary table
python scaling.py                # figs/{ladder,iso_quality,store_scaling,task_diversity,frontier}.png, scaling.json
```

## Metrics

- `gen_kl`: held-out KL from the true next-token distribution to the model's, in nats/token, on fresh
  documents. The true distribution is computed exactly with the inside algorithm. `gen_kl_noretr` is the
  same model with retrieval switched off.
- `gen_acc`: completion accuracy. The model completes held-out prefixes, and a completion counts if CYK
  accepts it as a string of the grammar.
- `mem_kl_L0` / `mem_kl_L2`: KL on training documents that are in the datastore, with the document's own
  chunks retrievable (L0) or excluded (L2). A negative value means the model copies the document.
- `unseen_kl` / `unseen_acc`: grammars never seen in training are added to the datastore only, with
  the weights unchanged.
- `d1`: neighbor parse-state precision per tree level and for the full ancestor chain, plus
  same-grammar precision.
- Real text: held-out NLL sliced by 8-gram novelty against the training corpus (`fw_seen8`, `fw_novel8`),
  Wikipedia NLL with and without Wikipedia in the datastore, LAMBADA, HellaSwag, ARC-Easy.

## Storage budget

The home quota is 500GB, shared with other projects, so this project is capped at 50GB (currently about
8GB).
- CFG strings are sampled into small cached corpora (uint8), never pretokenized at scale.
- Chunks are stored as offsets into the token array, not as copies.
- Each run keeps only its final fp16 weights.
- Real text is about 3GB of uint16 tokens plus an 8-gram bitset.
- `disk_guard.check_disk` refuses large writes when less than 20GB of quota is free.
