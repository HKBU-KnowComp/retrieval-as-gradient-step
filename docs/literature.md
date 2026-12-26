# Literature notes for PFN-LM

Each entry gives what the work does, then what we take from it and where it enters the design.

## Prior-data fitted networks
- **PFNs: Transformers Can Do Bayesian Inference** (Müller et al., ICLR 2022).
  - A transformer is meta-trained on datasets sampled from a prior, and learns to output the posterior predictive for a query given a context set.
  - The query's label is never in the context, so the network has to *infer* rather than copy.
  - Takeaway: the training target is excluded from the context, which motivates our leave-one-out leakage levels L2/L3 (diagnosis experiment D4).
- **TabPFN** (Hollmann et al., ICLR 2023) and **TabPFN v2** (Hollmann et al., Nature 2025).
  - The prior is a broad distribution over synthetic structural causal models.
  - The context is an exchangeable set: training rows attend to each other, and test rows attend to training rows.
  - It scales to thousands of in-context examples.
  - Takeaways: (1) prior diversity matters (D5); (2) set structure and attention from the query to the set (D6, and the PFN-LM cross-attention design).

## Retrieval-augmented LMs
- **kNN-LM** (Khandelwal et al., ICLR 2020).
  - Token-level datastore: (hidden state, next token) pairs.
  - The output is p = λ p_kNN + (1−λ) p_LM, where p_kNN is a softmax over negative distances.
  - Strong on memorization and domain adaptation, weak on generalization.
  - The keys come from a model trained without retrieval (D1), the aggregation is fixed (D2), and the output can only copy (D3).
- **Analyses of kNN-LM.**
  - Xu et al. 2023, "Why do Nearest Neighbor Language Models Work?": the gains come largely from the softmax bottleneck, the use of representations from different layers, and the ensembling effect.
  - Wang et al. 2023, "kNN-LM does not improve open-ended generation".
  - Together these motivate our separation of memorization and generalization evaluations.
- **REALM** (Guu et al. 2020), **RAG** (Lewis et al. 2020), **Atlas** (Izacard et al. 2022).
  - Retrieval of documents or passages is learned jointly with the LM, mostly evaluated on knowledge-intensive QA.
  - Takeaway: retrieval keys can be trained jointly (an option for PFN-LM keys).
- **RETRO** (Borgeaud et al., ICML 2022).
  - Chunked cross-attention (CCA): 64-token chunks retrieve neighbor chunks plus their continuations, using the previous chunk as the key (causal).
  - Neighbors are encoded by a small encoder.
  - Retrieval during training gives large perplexity gains, but part of them come from leakage and near-duplicates between train and test.
  - Takeaways: our block-level causal retrieval and CCA backbone, and the need for leakage levels L1-L3.
- **In-Context Pretraining** (Shi et al., ICLR 2024).
  - Related documents are packed into the same context during pretraining.
  - Takeaway: the "prepend neighbors" variant (arm C/D).
- **MassiveDS / Scaling retrieval-based LMs with a trillion-token datastore** (Shao et al. 2024).
  - Increasing datastore size monotonically improves LM loss and downstream accuracy.
  - A smaller LM with a large datastore can beat a larger LM alone, in compute-optimal terms.
  - Takeaway: the L(N, D_store) fits and the "exchange rate".

## In-context versus in-weights learning
- **Chan et al. 2022**, "Data Distributional Properties Drive Emergent In-Context Learning".
  - In-context learning emerges with bursty, Zipfian, many-class data.
  - There is a trade-off with in-weights learning, controlled by the data.
  - Takeaway: the Zipf frequency of grammars in E3 and D5.
- **Raventós et al. 2023**, "Pretraining task diversity and the emergence of non-Bayesian in-context learning".
  - There is a sharp task-diversity threshold: below it the model behaves like the Bayesian posterior over pretraining tasks (memorizing them), and above it the model solves new tasks.
  - Takeaway: D5, sweeping the number of grammars K and looking for the threshold.
- **Singh et al. 2023**, "The transient nature of emergent in-context learning".
  - In-context learning can disappear with longer training, in favour of in-weights learning.
  - Takeaway: log the closed-book versus open-book gap over training, not only at the end.

## Synthetic testbed
- **Physics of LMs Part 1** (Allen-Zhu & Li, arXiv 2305.13673).
  - Synthetic layered CFGs: cfg3b/i/h/g/f, depth 7, which need DP-like parsing.
  - Relative or rotary attention is crucial; vanilla absolute-position GPT is worse even than uniform attention.
  - Hidden states linearly encode nonterminal (NT) ancestors and boundaries.
  - A PTB-like CFG is learned by a model with about 135K parameters, but cfg3f needs GPT2-small (86M).
  - Grammar configs come from the official repository `facebookresearch/PhysicsLM4` (Apache-2.0), under `data-synthetic-pretrain/Lano-cfg/configs`.
  - Takeaway: the whole CFG testbed, the GPT2-abs and GPT2-rope ladder, and the probes.

## Parametric memory alternatives
- **Product-key memory layers** (Lample et al. 2019) and **Memory Layers at Scale** (Berges et al. 2024).
  - Sparse key-value lookups inside the network add capacity at low FLOP cost.
  - Takeaway: optional arm F, parametric memory versus a non-parametric datastore.

## Open questions this project targets
1. Which property explains why kNN-LM generalizes poorly: the similarity space (D1), the aggregation rule (D2), copy-only output (D3), or training without retrieval (D4)?
2. Is there a task-diversity threshold for "inferring from neighbors" in LMs, analogous to Raventós et al. (D5)?
3. Does a set-structured, leave-one-out, meta-trained retrieval LM (PFN-LM) give a better parameters-per-datastore exchange rate than RETRO-style training?
