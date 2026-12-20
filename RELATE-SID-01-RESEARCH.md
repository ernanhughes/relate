# RELATE-SID-01 — Research Ledger

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Access date:** 2026-12-20. This ledger distinguishes what a source says, what has been independently reproduced, what our own artifacts support, and what remains hypothesis or unavailable.

## 1. Sources actually accessed

| Source | What was actually read | Evidence class |
| --- | --- | --- |
| Netflix TechBlog, “Generative Recommendation at Netflix with Semantic IDs” (`https://netflixtechblog.com/generative-recommendation-at-netflix-with-semantic-ids-8626c8d802f4`) | Full public blog post fetched on 2026-12-20 | Vendor engineering claim; no paper or independent reproduction |
| Oh et al., “Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction,” arXiv:2610.15864 (submitted 2026-10-11; accepted to NeurIPS 2026 PALM Workshop per arXiv metadata) | arXiv abstract and metadata fetched; full PDF/body **not** read | Author abstract claim; not independently reproduced here |
| Rajput et al., “Recommender Systems with Generative Retrieval,” arXiv:2305.05065v3 (NeurIPS 2023) | arXiv abstract and metadata fetched; full paper **not** read | Peer-reviewed paper abstract claim; not independently reproduced here |
| Gloeckle et al., “Better & Faster Large Language Models via Multi-token Prediction,” ICML 2024, PMLR 235:15706–15734 (arXiv:2404.19737) | PMLR/ICML/arXiv abstract and proceedings metadata fetched; full paper **not** read | Peer-reviewed paper abstract claim; not independently reproduced here |

No source material was used to justify a RELATE acceptance threshold. Netflix's offline figures are motivation only.

## 2. Claims by source

### 2.1 Netflix blog (vendor claims)

The blog states that:

- A Semantic ID (SID) is a short sequence of learned codes derived from item content; its illustrative example has four codes, with early codes capturing broad similarity and later codes refining it, so related items can share prefixes.
- New titles can receive a SID from content before viewing-history data exists, which the blog connects to cold-start recommendation.
- The LLM vocabulary was expanded with SID tokens, and one shared instruction-tuned model was trained for recommendation, content questions and general instructions.
- Autoregressive SID generation conditions each code on prior codes and uses beam search; constrained decoding restricts each step to valid SIDs in the eligible catalog for a request.
- Multi-token prediction (MTP) predicts codes in parallel from shared context; the blog reports adding an objective that ranks the complete SID above alternatives.
- In offline experiments on Qwen3-8B (with a smaller-model check), relative to MTP the blog reports: overall ranking +2.0%, discovery +7.3%, content QA accuracy +2.0%, training cost 62% lower; MTP served about 75% more requests per second and autoregressive scored 0.8% lower on new-title ranking.
- Versus an earlier non-SID model, the blog reports up to +77.3% accuracy on new titles, but also reports worse instruction-following and general-knowledge benchmark performance after fine-tuning with the expanded SID vocabulary; a later reinforcement-learning stage improved instruction following (e.g. IFEval +12.8%).
- With combined training-system changes, the blog reports about 2.8× faster training and 73% lower cost than the previous non-SID baseline. Next steps include online tests and SID-length/task-mixture exploration.

These are vendor-reported offline results. They are not independently verified, not reproduced here, and do not establish RELATE thresholds.

### 2.2 arXiv:2610.15864 (abstract claims)

The abstract describes an industry-scale apples-to-apples comparison of single-head autoregressive decoding (typically constrained beam search) against MTP for SID generation. It reports introducing an auxiliary ranking loss over the joint SID score for MTP, and using a multi-task LLM for personalized retrieval, content QA and instruction following over a large streaming-media catalog. Per the abstract, single-head beam search beats MTP on most product-critical metrics, trains at roughly 2.6× lower dollar cost on Qwen3-8B scale, while MTP wins on raw inference throughput. It reports end-to-end gains versus a previous non-SID baseline (with an auxiliary ranking head) of +77% item cold-start ranking, +22% content-QA accuracy and +2.8× faster training, and traces language-metric regression to SID vocabulary expansion, addressed with reinforcement-learning post-training.

Only the abstract was read. Method details beyond the abstract were not verified.

### 2.3 Rajput et al. (abstract claims)

The abstract proposes generative retrieval in which a model autoregressively decodes item identifiers. It describes creating a semantically meaningful tuple of codewords as each item's Semantic ID and training a Transformer sequence-to-sequence model to predict the next item's Semantic ID from a user session. The abstract claims significant improvements over then-current state-of-the-art models on several datasets and improved retrieval for items with no prior interaction history.

The abstract does not by itself substantiate any specific quantization-training recipe, codebook implementation detail, or exact cold-start effect size.

### 2.4 Gloeckle et al. (abstract claims)

The abstract proposes training language models to predict multiple future tokens with independent output heads over a shared trunk. It reports improved sample efficiency and downstream capabilities with no training-time overhead for code and natural-language models; 13B models solved 12% more HumanEval and 17% more MBPP problems than comparable next-token models; and 4-token prediction gave up to 3× faster inference at large batch sizes.

This is a general language-model training claim, not evidence that MTP or vocabulary expansion improves RELATE's relation/compatibility tasks.

## 3. Claim classification

| Claim | Source status | Independently reproduced here? | RELATE-SID-01 position |
| --- | --- | --- | --- |
| Short learned discrete content codes can be generated from embeddings | Netflix blog; Rajput abstract | No | Implemented as deterministic hierarchical k-means and residual vector quantization; these are **not** neural RQ-VAE or Netflix's production method |
| Early codes capture broad similarity, later codes refine it | Netflix blog (illustrative) | Fixture sanity only | Hierarchical tree and RQ prefixes tested for collision/recall behaviour; real-data value untested |
| SIDs can help cold-start recommendation | Netflix blog; Rajput abstract | No | Real cold-start claim blocked by absent embeddings/data; fixture's unseen-family split is synthetic only |
| Autoregressive generation can beat MTP on quality while MTP wins throughput | Netflix blog; arXiv:2610.15864 abstract | No | Not tested; no LLM training, decoding or inference was authorized or performed |
| SID vocabulary expansion can regress general language/instruction metrics | Netflix blog; arXiv:2610.15864 abstract | No | Treated as a caution; no vocabulary expansion attempted |
| Constrained decoding should only emit eligible catalog SIDs | Netflix blog | No (no LLM decoding) | Catalogue resolution always validates codebook/representation/range/eligibility after generation; constrained decoding is not claimed |
| Relation-conditioned codebooks can expose relation-specific structure | Proposed extension; not claimed by sources | No | Implemented identity/codebook projection path and fixture exercise only; core scientific hypothesis remains open |

## 4. Findings supported by our artifacts

Only implementation-level and synthetic-fixture findings exist:

- Deterministic NumPy hierarchical k-means and residual quantization can fit small codebooks, encode unseen vectors, reconstruct, serialize, detect tampering, and report collisions/utilisation.
- Representation identity can bind source space, encoder revision, profile, codebook content, training corpus fingerprint, relation name/projection hash, seed and parameters. Incompatible codebooks produce distinct addresses for identical integer sequences.
- Catalogue lookup can keep canonical IDs separate, represent many-to-many address mappings, and return explicit unknown/retired/incompatible/ineligible/ambiguous outcomes.
- Discrete preservation can be measured without treating integer codes as continuous coordinates. Reconstructed-vector and direct-discrete verdicts remain separate.
- The fixture in `benchmarks/semantic-ids/` runs all baseline arms A–I reproducibly. It shows only that the software paths behave deterministically on one synthetic fixture; it is **not** evidence for retrieval utility, cold-start generalization, relation-conditioned superiority or agent compatibility.

## 5. Hypotheses still requiring investigation

1. Do learned discrete representations preserve useful RELATE relationships better than continuous compression at a materially lower storage/candidate cost on real frozen embeddings?
2. Do relation-conditioned codebooks outperform general semantic codebooks on held-out relation-specific retrieval and hard-negative ordering, separately for each direction where direction applies?
3. Are code prefixes meaningful at the depths needed for candidate generation, or do collision/candidate-recall losses erase the efficiency gain?
4. How stable are addresses under corpus growth, codebook refits, embedding-model revisions and relation-projection changes?
5. Can a lightweight learned sequence predictor or constrained decoder predict valid catalogue addresses conditionally better than deterministic prefix/reconstruction baselines?
6. Does semantic candidate discovery improve the existing OpenCode RELATE compatibility ranking without increasing confident-wrong decisions, and without violating safety/authority boundaries?

## 6. Unverified or unavailable material

- Full text/results tables of arXiv:2610.15864, Rajput et al. and Gloeckle et al. were not read; only abstracts/metadata were accessed.
- Netflix's datasets, training code, model checkpoints and online results are not available in this environment.
- The canonical RELATE checkout has no frozen real embedding caches, no historical Option B source embeddings, and no real agent trace adjudication corpus (see `RELATE-SID-01-BASELINE.md`).
- No LLM was called; no external model/assistant review was obtained. The self-review in `RELATE-SID-01-RESULTS.md` is not independent review.
