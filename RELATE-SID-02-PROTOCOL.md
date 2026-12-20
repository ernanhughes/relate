# RELATE-SID-02 — Prospective Experimental Protocol

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Frozen:** 2026-12-20, before any real-embedding retrieval evaluation or codebook fitting on real data. Dataset counts and split fields were inspected to define the protocol; no real-embedding result was observed. This protocol is not revised after seeing held-out test results.

## 1. Questions

Primary:

1. Does discrete semantic addressing reduce candidate-pool size while preserving real retrieval quality vs strong conventional baselines?
2. Can candidate recall loss from fixed semantic prefix retrieval be reduced by adaptive/neighbouring expansion at a measured total cost?
3. Does relation-conditioned discrete encoding add value over general semantic IDs and continuous RELATE on objective real-code structural relations?
4. Are semantic addresses stable enough across codebook seeds/rebuilds/catalogue growth for the proposed diagnostic use, and does cold-start item encoding work?
5. If representation evidence supports it (and independent review recommends proceeding), does lightweight autoregressive code prediction improve over independent code prediction and deterministic code baselines?

Secondary: real Worker agent compatibility evidence, only if independently adjudicated traces exist.

## 2. Cohorts and frozen partitions

| Cohort | Corpus | Fit population | Validation | Held-out test (opened once) | Labels |
| --- | --- | --- | --- | --- | --- |
| 1 RELATE diagnostic | `corpus/relate-0.2.0` 1,173 items / 411 queries | 712 train-split items (entity split); codebooks fit train only | 203 dev items; 72 dev-target queries | 258 test items; 78 test-target queries | Published graded positives + hard negatives; diagnostic only |
| 2 SciFact real-world | BEIR SciFact 5,183 docs / 1,109 queries | 4,516 docs with no positive train/test qrel | 809 train queries (train qrels) | 300 test queries (test qrels, 339 positive pairs) | Official BEIR qrels; retrieval catalogue = all 5,183 docs for main task |
| 3 Real code structure | Up to 400 top-level functions each from relate, ai, writer | relate + ai functions (train split; 15% hash-ordered validation slice for train-repo config) | validation slice from relate+ai | writer functions only (unseen repository) | AST coordinates via `extract_python_structure`; task = retrieve 10 nearest by robust-scaled Chebyshev AST distance among test functions (excluding self, tie by id) |
| 4 Cold-start | SciFact subset + writer code repo | Same fit populations as above; no test target docs in fit | Not used for cold-start reporting | SciFact: 102 test-only positive docs, 104 queries whose positives are all test-only; Code: writer test repo | Official qrels / AST labels; inductive encoding with no refit |

Additional frozen details:

- RELATE retrieval catalogue for main/validation: items in the corresponding split only; relevance restricted to catalogue; each query has at least its target item.
- SciFact document text = `title + "\n" + text` (trimmed); queries use query text unchanged.
- Code function text for embedding = function source with leading indentation normalized only at the first line; no AST labels are included in input text.
- Code filter rules as in `RELATE-SID-02-DATA-INVENTORY.md`; extraction is deterministic with hash-ordered cap.
- Near duplicates in code are excluded by SHA-256 of normalized source (strip trailing whitespace, collapse blank lines); additionally the full text fingerprints are recorded.
- LAION/private/Writer document contents are not used for public claims.

## 3. Embedding setup

- Model: local `sentence-transformers/all-MiniLM-L6-v2` snapshot `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, float32, L2-normalized, max length 256, no query/document prefixes, CPU.
- Freeze one embedding cache per cohort with model/tokenizer file hashes, source-text SHA-256 list, embedding array SHA-256 and manifest. No re-embedding after seeing test results; no alternate models after seeing outcomes.
- No deterministic fake embeddings are used for scientific evidence.
- Model limitation stated prospectively: this is a general English encoder, not code-specialized; code results are conditional on that encoder.

## 4. Encoders and configurations

All codebooks fit only on the fit population; encoding of catalogue items is inductive and deterministic.

| ID | Representation | Configuration |
| --- | --- | --- |
| H | Hierarchical k-means, depth 3 | `codebook_sizes=(6,6,6)`, `seed=0`, `max_iter=100`, `tolerance=1e-6`, Euclidean assignment |
| R | Residual vector quantization, 3 stages | `codebook_sizes=(8,8,8)`, `seed=0`, `max_iter=100`, `tolerance=1e-6`, Euclidean assignment |
| RP | Relation-projected RQ for code cohort | `RelationProjection.fit(train embeddings, train AST coords, alpha=1.0)`; RQ `(8,8,8)` fit on projected train coords, same seed/params |

- Validation may select among the pre-declared candidate-budget rules, reranking settings and generative beam widths only on the cohort validation partition. Test is not used for selection.
- Seeds for stability: `0,1,2,3,4` (seed 0 is the primary reported model; other seeds are stability replicates, not cherry-picked).

## 5. Retrieval methods and candidate-budget curves

### Conventional baselines

- A: deterministic random ranking (seeded hash).
- B: exhaustive native cosine (dense).
- D: PCA compression (fit on fit population; `output_dimensions=64` for 384-d embeddings) + cosine.
- BM25 lexical retrieval for SciFact (implemented in-repo, no external service; fit/inverted index on catalogue only, no qrels).
- Hybrid lexical+dense score fusion (reciprocal-rank or pre-registered normalized score fusion; simple sum of z-scored cosine and BM25, chosen before test).
- For code: cosine and PCA baselines; BM25 on code tokens as a lexical baseline (tokenized identifiers/comments via regex).

### Semantic-ID candidate generation

For each representation, the following generator families are evaluated:

1. Exact semantic address.
2. Fixed prefix depth 1, 2, 3 (or depth 1,2 for 2-stage RP).
3. Longest-prefix lookup (query full address; if no exact entry, longest shared prefix).
4. Adaptive prefix: start at deepest prefix; while active eligible candidate count is below a target minimum fraction `f_min` of catalogue and depth >1, expand to parent prefix. Pre-declared target fractions: `0.02, 0.05, 0.10, 0.20`. Stopping uses only query-time observable pool size and catalogue size.
5. Neighbouring branches: at depth 2, rank sibling depth-2 buckets sharing the depth-1 prefix by bucket centroid distance to query; union sibling buckets until target budget fraction.
6. Reconstruction-aware expansion: start from the semantic prefix bucket; top up with entries ranked by Euclidean distance between query vector and decoded/reconstructed candidate vectors until target budget fraction.
7. Multi-depth / multiple prefixes: union of buckets at pre-declared depths `{1,2}` and `{2,3}`.
8. Multiple codebooks: union of seed-0 and seed-1 prefix buckets at matched depth.
9. Prefix candidates followed by cosine reranking.
10. Prefix candidates followed by continuous RELATE reranking (code cohort / relation projection where defined).
11. Hybrid union: semantic prefix candidates + conventional cosine top candidates to target budget fraction.
12. Full codebook-aware reconstruction ranking over the catalogue (top-k by decoded-vector distance).

Candidate budget fractions (of catalogue size, capped at full catalogue, excluding the query where applicable): `{0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00}`, rounded up to at least 1. For prefix methods whose natural buckets do not match fractions, report actual realized mean pool size/fraction alongside the natural depth points; for expansion methods use target fraction as above. Also report exhaustive cosine as the quality reference (100% budget).

All methods use the same eligibility (query item excluded; cohort-specific eligibility if any) and same reranker where compared.

## 6. Metrics

For each method × cohort × budget/report point:

- Candidate recall before reranking at K (SciFact K=10; RELATE K=10; code K=10; cold-start same): `candidate_recall@10` = ideal relevant recall attainable from pool with capped top-10 (or fraction of queries whose pool contains ≥1 relevant item where specified; report the capped-pool recall definition).
- Final quality: nDCG@10 (primary), Recall@10 (capped-relevant definition for binary/graded relevance; report exact definition and denominators), MRR@10, Hit@1/5/10.
- Relation code: nDCG@10 andRecall@10 for AST-neighbour relevance; hard-negative ordering accuracy on constructed AST hard-negative triples where anchor’s AST-nearest positive must outrank a cosine-near/AST-far negative; report total cases and per-relation metrics if computed.
- Efficiency: mean/median candidate pool size, candidate reduction ratio, fallback frequency (adaptive expansion steps), total candidate-generation time per query (p50/p95), total pipeline retrieval time, peak memory where measured, artifact/codebook bytes.
- Abstention/coverage: empty result rate, no-eligible rate, ambiguity rate.
- Cold-start: same quality metrics on cold subsets, plus inductive encode success/coverage.

Definitions:

- `candidate_reduction = 1 - mean_pool_size / catalogue_other_items`.
- `Recall@K = (relevant hits in top K) / min(K, number of relevant items)` for queries with at least one relevant item in catalogue.
- `nDCG@K = DCG@K / IDCG@K` with graded relevance (RELATE grades 1/2/3; SciFact positive qrels treated as binary; code relevance = AST rank-decay? For code, use binary top-10 relevance or graded rank weights; freeze: relevant set = 10 nearest AST neighbours, binary gain 1 for each; nDCG@10).
- Candidate recall@10 for candidate generation before reranking = `min(10, relevant items in candidate pool) / min(10, total relevant items)` averaged over queries.
- Paired uncertainty: 10,000 query-level bootstrap resamples, seed `20261220`, 95% percentile intervals for differences (method minus baseline) and for primary metrics where useful. Report n, raw denominators and cohort counts. Code cohort has one held-out repository; report query-level intervals and repository-level descriptive statement, no claim of repository-generalization significance.

## 7. Hypotheses and decision rules (pre-registered)

Primary scientific decision for general retrieval:

- **H1 (efficiency/quality):** a semantic candidate generator is practically useful for scoped diagnostic/triage search if at a matched candidate budget (≤50% of catalogue) it demonstrates ≥30% mean candidate reduction vs exhaustive cosine while preserving nDCG@10 within a non-inferiority margin of `-0.01` and Recall@10 within `-0.01`, with the 95% paired CI for nDCG@10 difference excluding `< -0.02` (practical lower bound). Otherwise it is not qualified.
- **H2 (adaptive recall recovery):** adaptive/expansion strategies reduce the fixed-prefix candidate-recall loss by at least 50% relative to fixed depth-2 prefix at an average candidate fraction increase of no more than +15 percentage points vs that fixed prefix, measured at pre-declared rules/budgets. Report realized cost and whether fallback frequency/total timing eliminates savings.
- **H3 (relation-conditioned):** relation-projected SIDs qualify only if they improve nDCG@10 by ≥0.02 over general SIDs at matched capacity/budget with paired 95% CI excluding 0 and do not degrade continuous RELATE nDCG@10 by more than 0.01. Otherwise continuous RELATE remains authoritative and relation SIDs are experimental/negative.
- **H4 (cold-start):** inductive encoding is qualified if cold-start semantic methods retain nDCG@10 within -0.02 of their non-cold dense counterpart (or, where no counterpart, absolute nDCG@10 ≥ dense cosine −0.02) and coverage is 100%; otherwise cold-start qualification is negative/limited.
- **H5 (encoding/representation):** compare H vs R at matched budget on primary metrics; a winner requires ≥0.02 nDCG@10 paired advantage with CI excluding 0 or a Pareto-dominant (quality ≥ and lower pool/time) position. If no difference, report equivalence/unresolved, do not pick a winner from tiny differences.
- **H6 (lifecycle):** report exact-address stability (identical raw code rate), partition stability (adjusted Rand index / prefix ARI where raw labels permute), retrieval nDCG stability across 5 seeds, collision/utilisation changes with catalogue growth, and deterministic re-encoding of new items. A codebook is stable enough for a use case only if seed-to-seed retrieval nDCG@10 range/CI overlap is acceptable for that scope; no universal threshold. Exact raw address permanence across refits is not expected; versioned migration is required.

Generative retrieval (conditional): proceed to Stage I only if the independent reviewer recommends continuing after seeing discrete/adaptive/relation/cold-start evidence. Pre-registered lightweight comparison:

- Baselines: frequency code prior; deterministic embedding-to-code/reconstruction; independent per-token classifier; autoregressive classifier conditioned on prior codes; constrained beam search over the catalogue trie.
- Same codebooks/training data/partitions (SciFact train qrels for model training; its internal hash split for validation; test qrels held out). For each query with one or more relevant docs, use all positive docs as target examples; model predicts a doc SID; resolved candidate set of that SID is scored for retrieval. If no positive doc's address is in catalogue? All docs are catalogued.
- Models: scikit-learn multinomial logistic regression (and optional small MLP only if scikit-learn convergence/budget permits), no LLM, no vocabulary expansion. Training budget ≤10 minutes CPU, peak RAM ≤4 GB. Beam widths `{1,3,5,10}` on validation only; test evaluated once at chosen width.
- Metrics: full 3-code exact accuracy (top predicted address = target doc address, averaging over positive target docs), prefix accuracy at depths 1/2/3, valid-address rate, retrieval nDCG@10 / Recall@10 from resolved candidate lists, coverage, p50/p95 decode latency, training time. Autoregressive qualifies over independent only if it improves nDCG@10 by ≥0.01 (paired 95% CI excludes 0) or achieves equal quality with ≥20% lower p95 decoding latency; otherwise report no advantage.
- Constrained beam search must prune invalid catalogue prefixes during decoding; report valid-address rate honestly (unconstrained post-validation vs constrained).

## 8. Resource and execution limits

- Local CPU only (torch CPU, 12 GB host RAM available; no GPU assumed). Embedding generation budget ≤45 minutes wall clock, ≤8 GB RAM, cache size ≤100 MB on disk for selected cohorts; embedding caches stay under `.writer/sid02/` and are never committed.
- Codebook fitting: ≤5 minutes per fit for these cohort sizes; if exceeded, stop and record.
- Full retrieval experiment: target ≤20 minutes CPU; lightweight generative training: ≤10 minutes; no operator-scale LLM training.
- No external paid inference, subscription, Ollama enablement, database mutation, model-routing change or Web-hostile data upload. SciFact download is the only additional provisioning; model is local.
- If a compute step exceeds budget, record exact blocker and continue independent feasible cohorts. Do not silently skip a pre-registered cohort.

## 9. Stopping rules and reporting

- Freeze this protocol and manifests before executing held-out test evaluations. Validation may be used for pre-declared configuration selection only.
- Report all pre-registered methods/cohorts, including failures and negative results; no selective omission of an arm that ran.
- If a prerequisite is genuinely unavailable (e.g. no adjudicated traces), record it explicitly and close that stage; do not invent labels or treat authored fixtures as independent evidence.
- Self-review is labelled self-review. Independent review will be requested as a separate review process; if unavailable, the independence gate is recorded incomplete.
- Final overall verdict must be one of `QUALIFIED`, `QUALIFIED FOR LIMITED SCOPE`, `EXPERIMENTAL ONLY`, `NEGATIVE RESULT`, `PARTIAL`, `BLOCKED`; Worker integration occurs only if scientific and engineering evidence supports it.
