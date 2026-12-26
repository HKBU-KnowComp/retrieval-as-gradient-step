# PFN-LM results: illustrated guide

This guide explains the experimental setting before presenting the results. The short conclusion is:

> **The learned reader works when it receives useful documents, but the complete PFN-LM system is not
> yet a compute-efficient replacement for a larger GPT or a kNN-LM. Averaging the reader over cheap,
> likelihood-ranked cluster evidence now beats expensive reranking on synthetic data, and beats
> GPT 18M at 36% of its inference FLOPs without any evidence cache.**

The experiments separate two questions that are easy to conflate:

1. **Retrieval:** can the system find documents that contain the relevant latent information?
2. **Reading:** if given those documents, can the model infer the latent process and predict new text?

```mermaid
flowchart LR
    Q["Query prefix<br/>64–256 observed tokens"] --> R["Retriever<br/>search the datastore"]
    DS[("Document datastore")] --> R
    R --> E["Evidence set<br/>E documents"]
    E --> Reader["Learned reader<br/>prefix, setx, or pfn2"]
    Q --> Reader
    Reader --> Y["Next-token predictions"]

    R -. "main bottleneck" .-> E
    Reader -. "works with useful evidence" .-> Y
```

## 1. What is the synthetic task?

Each synthetic **grammar** is a probabilistic context-free grammar (CFG): a hidden collection of
production rules and probabilities that generates documents. Documents from one grammar share the same
latent rules but contain different sampled token sequences.

The model is trained across many grammars so that its weights can learn a general inference procedure.
At evaluation time, it receives documents from grammars never encountered during training.

| Setting | Meaning |
|---|---|
| Training pool | 16,384 randomly generated grammars × 32 documents per grammar |
| Evaluation | 128 unseen grammars |
| Training budget | 20,000 optimization steps for the main CFG evidence runs |
| Main model scale | 1.3M non-embedding parameters; selected checks also use 6M |
| `E` | Number of evidence documents supplied to the reader |
| Query | A different document whose tokens must be predicted |
| Evidence restriction | The query document itself is excluded except in the explicit memorization test |

This construction asks whether the model can infer a new grammar from examples rather than recall a
grammar stored in its weights.

```mermaid
flowchart TB
    G["Previously unseen grammar G"] --> D1["Evidence document 1"]
    G --> D2["Evidence document 2"]
    G --> DE["Evidence document E"]
    G --> Q["New query document"]
    D1 --> M["Reader infers shared rules of G"]
    D2 --> M
    DE --> M
    Q --> M
    M --> P["Predict the unobserved query tokens"]
```

## 2. What do the model names mean?

### `prefix`: concatenate evidence into the context

All evidence tokens are placed before the query. Ordinary causal self-attention reads one long
sequence.

```text
[evidence 1] [evidence 2] ... [evidence E] [query prefix] -> predictions
```

This is simple, but the absolute positions and total context length change when `E` changes. A model
trained at `E=4` therefore encounters a different input geometry at `E=16` or `E=32`.

### `setx`: exchangeable evidence with deep cross-attention

Each evidence document is encoded separately. At every decoder layer, query tokens cross-attend to the
evidence representations from the corresponding layer.

```mermaid
flowchart LR
    subgraph Evidence["Unordered evidence set"]
        D1["doc 1"] --> Enc1["shared decoder layers"]
        D2["doc 2"] --> Enc1
        DE["doc E"] --> Enc1
    end
    Q["query tokens"] --> QL["query decoder layers"]
    Enc1 -- "cross-attention at every layer" --> QL
    QL --> O["predictions"]
```

There is no evidence-document order, so adding more documents does not create unseen positions. This
is the **exchangeable-set** or TabPFN-style property.

### `pfn2`: compressed `setx`

`pfn2` first compresses every approximately 300-token document into 8 learned summary tokens. The
summaries mix across documents before the query attends to them.

```text
E × ~300 evidence tokens -> E × 8 summary tokens -> set mixing -> query cross-attention
```

This reduces attention cost, but the experiments show that the 8-token bottleneck discards information:
best KL is 0.131, versus 0.103–0.111 for uncompressed `setx`.

### PFN-LM v1 and kNN-LM

- **PFN-LM v1** retrieves short chunks and cross-attends to a learned set representation. It mostly
  ignores its retrieved chunks in these experiments.
- **kNN-LM** retrieves token-level hidden states and directly interpolates their next-token counts with
  the language model distribution. It is excellent at exact recall and store swapping but weak on novel
  compositions.

### Mechanism-follow-up terms

- **Retrieval geometry** is the rule used to decide which stored prefixes are close. Hidden-state L2
  uses Euclidean distance between frozen LM states. Exact-posterior Hellinger is an oracle distance
  between the CFG's full next-token probability vectors.
- **Hard-vote aggregation** gives each neighbor one vote for the single token observed after it.
  **Posterior-mixture aggregation** instead averages every neighbor's full exact next-token
  distribution.
- A **decision boundary** is where the most likely predicted token changes. The diagnostic measures
  something more fundamental: whether nearby keys have similar *full predictive distributions*, even
  when their top token happens to agree.
- The **hybrid gate** outputs `g` in `p = (1-g) p_setx + g p_knn`. Its inputs are observable confidence
  statistics such as nearest distance, distance margin, vote entropy, branch agreement, and the
  `setx` probability of kNN's top token.
- An **exact-match bypass** routes directly to kNN only when a query key exactly matches a stored key
  and the kNN vote has validation-selected consensus. Exact key equality by itself is insufficient:
  one CFG context can legitimately have several different continuations.

## 3. Training and evaluation settings

### Training `E` versus test `E`

`E=4` in a run name means the reader saw four evidence documents during training. Columns labelled
`E=0`, `E=1`, ..., `E=32` report how that same trained model behaves with a different number at test
time.

`E~U[1,16]` means the training value is sampled uniformly from 1 through 16. This teaches one reader to
handle variable evidence counts.

### Evidence conditions

| Condition | Definition | Question answered |
|---|---|---|
| Oracle | All evidence comes from the query's true grammar | Can the reader use perfect retrieval? |
| Retrieved | Evidence is selected from document similarity without grammar labels | Does the full system work? |
| Wrong grammar | Evidence consistently comes from another grammar | Does the reader blindly trust evidence? |
| Random distractors | Unrelated documents are mixed with correct ones | Is the reader robust to retrieval errors? |
| `E=0` | No evidence is supplied | What can model weights do alone? |

### Robust-reader options

- **Context-document loss (`--ctx_loss`)** also trains the model to predict tokens inside evidence
  documents. It improves the no-evidence fallback without sacrificing much oracle performance.
- **Mixed evidence (`--evidence_mix`)** chooses a random number of correct documents and fills the
  remaining slots with random or look-alike wrong documents. This teaches the reader not to trust every
  retrieved item equally.
- **Retrieved training, `P=128`** uses n-gram neighbors retrieved from the first 128 query tokens during
  training. It is cheaper than full likelihood reranking but performs worse than graded mixed evidence.

### Retrieval settings

| Symbol/term | Definition |
|---|---|
| `P` | Number of observed query-prefix tokens used to retrieve documents |
| `precision@4` | Fraction of the four returned documents generated by the query's true grammar |
| 524k distractors | 524,288 unrelated training-pool documents added to the unseen-grammar store |
| N-gram retrieval | Cosine search using hashed document n-gram counts |
| Likelihood reranking | Retrieve 256 candidates, then rank them by how likely a frozen reader finds the observed query prefix |
| Refreshed retrieval | Repeat retrieval as the observed prefix grows from 64 to 128 to 256 tokens |

```mermaid
sequenceDiagram
    participant Q as Query
    participant N as N-gram retriever
    participant R as Likelihood reranker
    participant S as setx reader
    Q->>N: first P tokens
    N->>R: top 256 candidate documents
    Q->>R: score observed prefix under each candidate
    R->>S: best 4 evidence documents
    S->>Q: predict only later tokens
```

## 4. How to read the metrics

All loss numbers are in **nats per token**, and lower is better.

| Metric | Definition | Why it is used |
|---|---|---|
| NLL | Average negative log-probability assigned to the observed next token | Standard language-model loss |
| CFG KL | Difference between model cross-entropy and the exact grammar entropy | Isolates model error because the true CFG distribution is known |
| Leak-free NLL | NLL only on tokens after the prefix used for retrieval | Prevents retrieval from receiving credit for matching already-observed tokens |
| Precision@4 | Correct-grammar documents among the top four | Measures retrieval quality directly |
| Completion accuracy | Entire generated document must satisfy the grammar | Too strict here: one wrong token makes the whole document fail |
| Seen/novel ending-8-gram NLL | Split by whether the target ending 8-gram occurs in evidence | Separates recall from compositional generalization |

For these CFG tests:

```text
model NLL = irreducible grammar entropy + model KL
```

The grammar entropy is the same across compared systems. Therefore, a 0.04 reduction in leak-free NLL
is also a 0.04 reduction in model error.

### Why only score tokens after retrieval?

If retrieval sees the first 64 tokens, similar documents can repeat parts of those 64 tokens. Scoring
that same prefix would reward the system for information already provided to retrieval.

```text
query:       [ tokens 0 ................ 63 ][ tokens 64 ................ end ]
retrieval:   <--------- observes --------->
evaluation:                                  <--------- score only --------->
```

## 5. Results in seven steps

### Step A: Can a reader infer an unseen grammar?

Yes. With perfect evidence, the parameter-matched no-evidence `setx` baseline has 0.223 KL. A `setx`
reader reaches 0.124 with four documents and 0.111 with 32. The best completed run reaches 0.103.

The architecture comparison is:

| Architecture | Main behavior |
|---|---|
| `prefix` | Good near its training `E`; degrades at unseen larger evidence lengths |
| `setx` | Continues improving beyond its training `E`; best quality |
| `pfn2` | Handles sets efficiently but loses information through summary compression |

### Step B: Can retrieval find the correct evidence?

Basic n-gram retrieval struggles at large store size, but more query evidence and likelihood reranking
largely close the gap:

| Observed prefix | N-gram precision@4 | Reranked precision@4 |
|---:|---:|---:|
| 64 tokens | 0.155 | 0.457 |
| 128 tokens | 0.461 | 0.824 |
| 256 tokens | 0.785 | 0.989 |

The exact Bayesian calculation reaches 0.992 top-1 grammar identification from 64 tokens and 1.000
from 128. Thus, the query contains enough information; the cheap similarity representation fails to
extract it.

### Step C: Does the full CFG system beat GPT efficiently?

It improves quality: the full-store reranked reader reduces leak-free NLL from 1.0035 to 0.9586.
However, reranking 256 documents with a reader is expensive. Every iso-quality match through the 18M
GPT rung uses **more**, not equal, inference FLOPs.

### Step D: Does it transfer to real text?

Partly. On FineWeb-Edu, document-level `setx` genuinely uses retrieval:

```text
setx without retrieval: 3.880 NLL
setx with retrieval:    3.684 NLL
```

But it does not advance the model frontier:

| Model | Non-embedding parameters | FineWeb NLL |
|---|---:|---:|
| GPT r20M | 18.9M | 3.693 |
| `setx` r20M | 25.2M | 3.684 |
| GPT r40M | 39.4M | 3.582 |

The Wikipedia store swap also fails for `setx` (4.240 to 4.239 NLL), while kNN-LM improves from 4.331
to 3.885. `setx` learned to use evidence, but not as editable exact memory.

### Step E: Why is kNN-LM bad on novel prediction?

The exact CFG lets us replace retrieval and aggregation independently while holding candidate
positions and queries fixed:

| Held-out exact predictive KL | Hard observed-token vote | Exact posterior mixture |
|---|---:|---:|
| Hidden-state L2 retrieval | 2.0417 | 0.5698 |
| Exact-posterior Hellinger retrieval | 0.1716 | **0.0675** |

Read the rows as a retrieval intervention and the columns as an aggregation intervention:

```text
fix aggregation only: 2.0417 -> 0.5698
fix retrieval only:   2.0417 -> 0.1716
fix both:             2.0417 -> 0.0675
```

Both mechanisms matter, but retrieval geometry is larger. Hidden LM keys put prefixes with different
next-token posteriors in one neighborhood. Hard voting then throws away uncertainty by treating one
sampled continuation as the whole distribution. Thus “bad decision boundaries” is directionally
right but incomplete: the primary defect is a mismatch between key-space distance and predictive
distribution distance, before the final argmax boundary is drawn.

### Step F: Do the proposed cheap fixes pass their gates?

No. The calibrated hybrid recovers memorization but introduces a small, statistically reliable
generalization cost:

| Slice | Robust `setx` | Hybrid + consensus bypass | Required |
|---|---:|---:|---|
| Same-grammar overall NLL | **0.9246** | 0.9422 | hybrid ≤0.93 |
| Novel-8-gram NLL | **1.0316** | 1.0450 | hybrid ≤1.04 |
| Stored-query NLL | 0.8896 | **0.1353** | hybrid ≤0.25 |
| Wrong-evidence NLL | **1.0792** | 1.0886 | no supported regression |

The same-grammar hybrid delta is +0.0181 NLL with paired 95% CI [0.0162, 0.0201]. The hard bypass is
therefore not a free recall mechanism.

The first 128-dimensional distillation run is **withdrawn**: it did not test the method. Its student
scored candidates by a cosine of unit vectors divided by temperature 2, so its logits could move only
±0.5, while the teacher separates its best candidate from the median by 8-25 nats. The student
therefore learned nothing; its precision@4 is at chance even with no distractors:

| No-distractor precision@4 (P=64 / 128 / 256) | Result |
|---|---:|
| Raw n-gram cosine | 0.76 / 0.94 / 0.99 |
| First distillation run (fixed logit scale) | 0.02 / 0.02 / 0.02 |
| Same labels, learnable logit scale | 0.25 / 0.47 / 0.64 |
| Same labels, learnable scale + n-gram residual | 0.47 / 0.71 / 0.83 |

With the scale fixed, the student fits the training queries but still trails raw n-grams, because only
256 labelled queries were used.

The corrected run adds an n-gram residual, a grammar-contrastive InfoNCE term, 4,096 labelled queries,
and 4,000 steps. It now trains properly, but still trails raw n-grams:

| Full-store precision@4 (524k distractors) | P=64 | P=128 | P=256 |
|---|---:|---:|---:|
| Raw n-gram cosine | **0.152** | **0.514** | **0.795** |
| Corrected student | 0.117 | 0.375 | 0.656 |
| Gate | 0.40 | 0.74 | 0.89 |

Its same-candidate top-4 overlap with the teacher is only 0.30-0.33. The student learns grammar
identity but cannot reproduce the likelihood ranking from 512-d hashed n-gram counts, so the input
representation is now the limit.

Finally, replacing the FineWeb evidence store with Wikipedia under the expensive real-text teacher
improves Wikipedia NLL by only 0.00043, with paired 95% CI [-0.00037, 0.00120]. This misses the 0.05
prerequisite, so the planned real-text hybrid and student expansion stops there.

### Step G: Can cheap retrieval replace reranking?

Yes, once the reader stops trusting every evidence set. A loss budget on fixed queries shows why
better retrieval alone did not help. Four correct documents improve the context-loss reader by
0.08-0.10 nats/token, but four wrong documents cost 0.14-0.25. A retriever that is right 40% of the
time therefore makes the reader worse than no evidence at all.

Exact Bayes reached 99% grammar identification by doing two things the retrievers did not: it
compared the query with a whole grammar rather than one noisy document, and it scored the
**likelihood** of the query rather than vector similarity. The new method copies both and adds
Bayesian averaging over evidence hypotheses:

```mermaid
flowchart LR
    S[("Store")] --> KM["k-means clusters<br/>+ n-gram LM per cluster"]
    Q["Query prefix"] --> KM
    KM --> H1["Cluster 1 docs"]
    KM --> H2["Cluster 2 docs"]
    KM --> HK["Cluster K docs"]
    N["No evidence"] --> R["Reader, once per hypothesis"]
    H1 --> R
    H2 --> R
    HK --> R
    R --> M["Weight each hypothesis by its likelihood<br/>of the tokens seen so far"]
    M --> Y["Next-token prediction"]
```

On the full store, with the same queries and tokens as the reranker:

| Context-loss reader | Leak-free NLL | Inference GFLOPs/query |
|---|---:|---:|
| No evidence | 0.9941 | 0.7 |
| Top cluster only, no averaging | 1.0196 | - |
| Likelihood reranker, 256 candidates | 0.9586 | 1,224 |
| Averaging over 1 cluster (65,536 clusters) | 0.9599 | 13.8 |
| Averaging over 16 clusters (65,536 clusters) | **0.9393** | 191 |
| Oracle evidence | 0.9169 | - |

Averaging over 16 clusters beats the reranker by 0.019 nats/token (paired 95% CI [0.016, 0.023]) at
6.4x fewer FLOPs, and closes 71% of the gap between no evidence and oracle evidence. The number of
clusters does not need to be known: 65,536 clusters (four per grammar) works best, and 4,096 still
ties the reranker.

**Against GPT at equal inference FLOPs, with no cache.** Two choices make the reader cheap enough:
- **Fewer documents per hypothesis:** E=1 or 2 instead of 4.
- **Retrieve once:** retrieval happens only at the first prefix instead of at every refresh point.

Every reader pass is counted over the full evidence and query (`runs/clusterbma_cost.json`):

| Configuration | Leak-free NLL | GFLOPs/query |
|---|---:|---:|
| GPT 6M | 0.9964 | 3.7 |
| GPT 18M | 0.9925 | 10.0 |
| 1.3M reader, retrieve once, E=1, 1 cluster | 0.9926 | 2.7 |
| 1.3M reader, retrieve once, E=2, 1 cluster | 0.9840 | 3.6 |
| 1.3M reader, refreshed, E=2, 1 cluster | **0.9680** | 9.1 |

The 1.3M reader beats GPT 18M by 0.0085 nats/token (paired 95% CI [0.0052, 0.0118]) at 36% of its
FLOPs, and by 0.0245 below its FLOPs. At a fixed budget, more documents per hypothesis and refreshed
retrieval help more than extra averaged clusters.

## 6. Final interpretation

```mermaid
flowchart TD
    A{"Can a learned reader<br/>use raw evidence?"} -->|"Yes"| B["setx: oracle KL 0.223 -> 0.103"]
    B --> C{"Can realistic retrieval<br/>recover the gain?"}
    C -->|"Yes, with expensive reranking"| D["NLL 1.0035 -> 0.9586"]
    D --> E{"Equal-FLOP win over GPT?"}
    E -->|"No"| F["Current end-to-end method: no-go"]
    F --> G{"128-d distillation gates?"}
    F --> H{"kNN/copy hybrid gates?"}
    G -->|"Fixed student still below n-grams"| I["Need richer student inputs"]
    H -->|"Recall passes; generalization fails"| J["Do not scale current hybrid"]
    F --> K{"Real-text teacher store-swap gain?"}
    K -->|"0.00043 < 0.05"| L["Stop real-text expansion"]
    F --> M{"Cheap retrieval + Bayesian averaging?"}
    M -->|"Beats reranker at 6.4x fewer FLOPs"| N["Carry forward; needs a learned<br/>cluster scorer for real text"]
    N --> O{"Equal-FLOP win, uncached?"}
    O -->|"Yes: beats GPT 18M at 36% of its FLOPs"| P["Synthetic compute goal met"]
    P --> Q{"kNN-LM hypotheses in the average?"}
    Q -->|"Memorized 0.0033, held-out 0.0032 better;<br/>real-text swap 0.421"| R["Memorization and store swap kept"]
```

The work supports the scientific hypothesis: a learned exchangeable reader can infer a new latent
process from raw documents, and retrieval was the central synthetic bottleneck. It does **not** support
the current system as a practical scaling method yet. On synthetic data, cluster retrieval with
Bayesian averaging now beats GPT 18M at 36% of its uncached inference FLOPs, but:

1. on its own, exact memorization remains much weaker than kNN-LM (see below for the fix);
2. on real text, the `setx` reader ignores what its evidence says. Random documents, retrieved
   documents and later chunks of the query's own document all give the same NLL, even after
   fine-tuning on same-document evidence.

The real-text failure is in the cross-attention reading path, not in the data. A plain GPT gains
0.05-0.08 nats/token from one same-document chunk placed in its context. Using the GPT as the reader
works better:
- **Setup:** run the GPT once per retrieved document in context, and average the runs by their
  likelihood of the tokens seen so far.
- **Result:** Wikipedia NLL improves by 0.027 with the Wikipedia store, and the store swap is worth
  0.021 [0.014, 0.028]. That is the first real-text swap gain, but still below the 0.05 gate.

Memorization and the store swap come back when kNN-LM interpolations `(1 - lam) p_reader + lam p_kNN`
join the same average as extra hypotheses, instead of being switched in by a gate:
- **Synthetic:** memorized NLL falls to 0.0033 (0.94 with documents only), and held-out NLL is
  0.0032 [0.0024, 0.0040] *better* than document-only averaging. IVF search with 8 probes gives the
  same result at about 1/480 of the exact search cost.
- **Real text (GPT r20M):** the Wikipedia store swap gains 0.421 [0.392, 0.454], past the 0.05 gate,
  and text in the store drops from 3.79 to 0.10. The kNN hypotheses carry the swap gain; the
  documents add at most 0.008 on top.
- **Real-text retrieval:** dense MiniLM retrieval recovers 46-52% (FineWeb) and 70% (Wikipedia) of
  the same-document ceiling, against 8-25% for hashed n-grams. Inside the documents + kNN average,
  dense documents add 0.020 on FineWeb on top of kNN. The documents-only store swap reaches 0.057
  with the r85M reader, past the 0.05 gate.
- **Real-text compute:** with a 20M-token kNN store, retrieval is worth 0.035-0.041 at every GPT
  size, but loses to the next GPT size at equal FLOPs. The kNN gain grows with the store (0.022,
  0.075 and 0.145 at 20M, 100M and 400M tokens). With all 400M training tokens as the store,
  GPT r20M beats GPT r40M by 0.033 [0.010, 0.059], at an estimated 31 vs 37 GFLOPs per query.
  That estimate assumes IVF search, which is not yet verified at 400M keys.

Cluster-likelihood retrieval with Bayesian averaging (Step G) removes the reranking cost and is the
method to carry forward. Its per-cluster n-gram count tables work only because the grammar has three
terminal symbols; real text needs a learned per-cluster scorer.

The mechanism is now understood well enough to rule out the token-level bypass. Cheap distilled
retrieval from hashed n-gram inputs does not beat raw n-grams; a student with richer inputs is untested. It needs keys trained to preserve predictive
posterior geometry and a memory mechanism that copies only when a sequence-level continuation is
unambiguous.
