# RELATE-SID — Programme Closure

**Date:** 2026-12-20
**Closure basis:** RELATE-SID-02 real-data evaluation and independent review
**Base commits:** `d181374`, `6ea70e8` on `relate-sid-02` (from SID-01 `e56b973`, `457ec01`)

## 1. Final disposition

```text
Research programme: CLOSED — NEGATIVE RESULT
Experimental implementation: RETAINED
Generative retrieval: NOT TESTED
Worker integration: REJECTED FOR CURRENT APPROACH
Production adoption: NOT AUTHORIZED
```

This is a closure record, not a new research programme. It does not reopen the SID research, authorize further architecture work, or change Worker.

## 2. Final scientific verdict

Discrete semantic addressing was implemented reproducibly and evaluated on real pretrained MiniLM embeddings across the RELATE diagnostic corpus, the independent BEIR SciFact retrieval benchmark, real Python functions with objective AST relationship labels, and a prospective cold-start subset. It did **not** demonstrate practical retrieval value over strong conventional baselines on held-out data.

- **SciFact test** (300 queries, 5,183 docs): dense cosine nDCG@10 **0.645**, BM25 **0.665**, lexical+dense hybrid **0.712**; semantic IDs alone **0.039–0.064**; best semantic IDs + cosine rerank **0.491** at a 16.1% pool.
- **RELATE diagnostic test** (78 queries, 258 items): dense cosine **0.876**; semantic IDs alone **0.33–0.52**; best cosine-reranked semantic result **0.747**.
- **Cold-start SciFact** (104 queries, 102 unseen docs): dense cosine **0.913**; semantic-only best **0.527**; best with cosine rerank **0.624**.
- **Real code AST relations** (400 held-out `writer` functions): relation-conditioned SIDs improved on seen-repository validation (RP adaptive f5 0.261 vs general R 0.118; +0.1432 [0.0947, 0.1915]) but not on the unseen repository (0.0555 vs 0.0441; +0.0113 [0.0006, 0.0225], below the +0.02 practical threshold); dense cosine was 0.0572 and continuous RELATE 0.0564.
- **Address stability:** exact raw-address match across seeds/rebuilds was 0–0.8%; full-code ARI was 0.14–0.24 across seed/rebuild analyses. Semantic addresses are version-specific derived metadata, not durable canonical identifiers.
- **Generative retrieval was not tested.** The independent reviewer recommended against Stage I under the frozen protocol because the codebooks were coarse/collision-heavy and candidate-recall headroom was insufficient; a positive predictor result over such addresses would not establish retrieval value.

The evidence is conditional on one local general English encoder (`sentence-transformers/all-MiniLM-L6-v2`, snapshot `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, 384-d, float32, max length 256, CPU). It does not establish performance for code-specialized or larger encoders.

## 3. What the programme established

Measured, reproducible findings:

1. **Discrete semantic encoding can be implemented reproducibly without producing practically useful retrieval.** Contracts, codebooks, addresses, catalogue resolution, lifecycle and preservation measurements work and are tested; real retrieval performance is not competitive.
2. **Smaller candidate pools do not establish computational efficiency.** Candidate reduction must be evaluated with quality and total pipeline cost. Reconstruction-aware expansion performed a full decoded-catalogue scan and gave no final-quality gain; hybrid union matched dense only by including dense top candidates and still required dense scoring.
3. **Reranking cannot recover candidates omitted by the discovery stage.** Cosine/RELATE reranking improved ordering inside semantic pools (e.g. SciFact H prefix d2 nDCG 0.039→0.337) but could not reach exhaustive retrieval because relevant items were absent from the pool.
4. **Reducing address collisions does not necessarily improve prefix recall.** A validation-only capacity diagnostic reduced RQ collision rate from 91.1% to 26.1%, but at fixed prefix depths candidate recall fell as buckets shrank; reconstruction nDCG improved only modestly (0.136 vs 0.069) and remained far below dense retrieval (0.660).
5. **Codebook addresses are version-specific derived metadata, not durable canonical identifiers.** Refits, seed changes and relation-projection changes re-encoded addresses; canonical item identity must live outside addresses, with versioned namespaces and explicit migration.
6. **Coordinate predictability does not establish preservation of fine relationship ordering.** On held-out `writer` functions the continuous RELATE projection retained positive robust-scaled R² (0.179/0.278/0.222 for cyclomatic complexity/depth/call sites), yet top-10 AST neighbour overlap collapsed from 0.269 to 0.057 and retrieval nDCG fell from 0.287 to 0.056. Information remained recoverable without its relationship geometry remaining useful for retrieval.
7. **Within-repository validation does not establish cross-repository generalization.** Seen-repository validation gain for relation-projected SIDs did not transfer to the unseen repository; one unseen repository is still only one transfer test.
8. **Compatibility and preservation must remain scoped to measured tasks and representations.** Structured structural coordinates and relational geometry are distinct; neither authorizes another domain or task. Existing RELATE preservation/identity discipline remains correct.

Broader hypotheses that were **not** tested or disproved:

- That Netflix's recommender approach (personalized interaction history, learned discrete content codes, a trained generative model with constrained decoding over an eligible catalogue) fails in its own domain.
- That a sufficiently trained generative model cannot navigate semantic addresses better than deterministic prefix lookup. Poor deterministic prefix retrieval does not establish an upper bound on a differently trained predictor; there was simply insufficient evidence to justify that investment here.
- That discrete representations are inherently inferior, or that every encoder/codebook capacity/task would fail.
- That the historical CodeBERT structural-code result is invalidated. SID-02 used MiniLM, a general English encoder; it does not reproduce or overturn the CodeBERT setting.

## 4. Capability status

| Capability / finding | Status |
| --- | --- |
| Discrete representation contracts | Retained, experimental |
| Hierarchical clustering and residual quantization | Retained, experimental; not qualified retrieval |
| Codebook lifecycle and versioning mechanics | Retained, tested; raw addresses not durable |
| Representation identity and provenance | Retained, tested |
| Semantic catalogue mechanics | Retained, experimental |
| Relation-conditioned discrete codebooks | Retained, experimental; held-out result negative |
| Cold-start discrete retrieval | Experimental; not qualified (quality negative) |
| Real embedding-generation pipeline | Retained, reusable |
| SciFact evaluation infrastructure | Retained, reusable |
| Real-code cross-repository/objective AST evaluation | Retained, reusable |
| Paired comparison/lifecycle/timing harnesses | Retained, reusable with documented limitations |
| Production Semantic ID retrieval | Rejected for current approach |
| Worker Semantic ID integration | Rejected for current approach |
| Generative retrieval | Not tested; not justified under current protocol |

No production or qualified retrieval claim is made for `relate.semantic_ids`. Public README and SID documents carry the closure status; historical SID-01/SID-02 records are preserved without rewriting results.

## 5. Preserved artifacts

- **Implementation:** `src/relate/semantic_ids/` and Observatory integration (`src/relate/observatory.py`); SID-01 tests `tests/test_semantic_ids.py`, `tests/test_semantic_catalogue.py`, `tests/test_semantic_preservation.py`.
- **Benchmarks and harness:** `benchmarks/semantic-ids/` (SID-01 synthetic fixture), `benchmarks/semantic-ids/sid02/` (embedding generation, real retrieval, lifecycle, capacity, timing, analysis scripts).
- **Protocol and inventory:** `RELATE-SID-02-PROTOCOL.md`, `RELATE-SID-02-DATA-INVENTORY.md`.
- **Frozen manifests:** `evidence/sid02/manifests/` (RELATE, SciFact, code AST, SciFact license snapshot, code source checkout revisions).
- **Embedding provenance:** `evidence/sid02/embeddings_manifest.json` (model file hashes, source-text hashes, array hashes, timings; raw `.npz` caches stay ignored under `.writer/sid02/`).
- **Results:** `evidence/sid02/results/` (retrieval results, budget curves, key summary, lifecycle, capacity diagnostic, timing, results README).
- **Reports:** `RELATE-SID-01-*.md`, `RELATE-SID-02-*.md`, `RELATE-SID-02-REVIEW.md`, this closure.
- **Regression tests:** `tests/test_sid02_evidence.py` plus existing SID-01 suites; deterministic SID-01 fixture `python benchmarks/semantic-ids/run.py --check`.

Raw embeddings, SciFact extracted files and cohort text caches are not committed. They are reproducible from the documented sources and local model; no external model weights or private traces are committed.

## 6. Reproduction and verification commands

From `C:\Projects\relate`:

```powershell
# SID-01 deterministic fixture check
python benchmarks\semantic-ids\run.py --check

# SID-02 cohort + embedding cache preparation (if caches are absent)
python benchmarks\semantic-ids\sid02\prepare_cohorts.py
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python benchmarks\semantic-ids\sid02\build_embeddings.py --cohort all

# SID-02 evaluation and summaries
python benchmarks\semantic-ids\sid02\eval_retrieval.py --cohort all --split validation
python benchmarks\semantic-ids\sid02\eval_retrieval.py --cohort all --split test
python benchmarks\semantic-ids\sid02\eval_lifecycle.py
python benchmarks\semantic-ids\sid02\eval_capacity.py
python benchmarks\semantic-ids\sid02\eval_timing.py
python benchmarks\semantic-ids\sid02\analyze_results.py

# Regression suites
python -m pytest -q
```

Worker checks remain focused and unchanged (run in `C:\Projects\worker\packages\opencode-relate`):

```powershell
bun run typecheck
bun run test
bun run load-check
```

Final status at closure:

- RELATE Python suite: **164 passed, 0 failed**.
- SID-01 deterministic fixture `--check`: **MATCH**.
- Ruff on SID-02 scripts/tests: passed.
- Worker `opencode-relate`: typecheck passed, **13 tests passed**, offline load check passed.
- Worker repository: `main` at `c953f9f`, clean, unchanged.
- RELATE closure branch: `relate-sid-03` from `relate-sid-02`; no merge, push, publish or deploy.

## 7. Reusable evaluation infrastructure

Future, separately authorized RELATE experiments can reuse without rebuilding a new platform:

- `build_embeddings.py` — local, fingerprinted CPU embedding generation (model cache separately managed; no fake embeddings for evidence).
- `prepare_cohorts.py` — frozen manifests, split integrity checks and ignored text caches.
- `eval_common.py` / `eval_retrieval.py` — official-label retrieval metrics, conventional baselines (random, dense cosine, PCA, BM25, hybrid), semantic/adaptive candidate strategies, paired bootstrap and candidate-budget curves.
- `eval_lifecycle.py` — seed/rebuild/catalogue-growth/unseen-item/relation-projection stability and versioned catalogue checks.
- `eval_timing.py` — separated shared query-embedding stage and retrieval-stage timing.
- `analyze_results.py` — machine-readable summaries and curves.

These scripts are research harnesses, not production dependencies.

## 8. Known limitations and protocol deviations

The independent review and closure audit recorded:

- One small general English encoder; 256-token truncation (SciFact docs up to 10,000 chars were truncated). No code-specialized/larger-encoder test.
- Code AST labels are tie-heavy (held-out writer: 400 functions, 206 unique triples, mean 16.4 boundary ties) and come from RELATE's own AST extractor; one unseen repository only.
- SciFact fit pool excluded all judged positive docs; validation/test share 181 positive docs; query-level bootstrap ignores document/template/entity clustering and multiplicity across 97–132 methods.
- Single-method CIs use 2,000 resamples; paired comparisons use 10,000. Per-query arrays are not committed; intervals can be audited by re-running scripts with caches.
- Not computed: hard-negative ordering/per-relation metrics, explicit ambiguity/no-eligible rates, RP neighbour/multi-codebook variants, artifact-byte/peak-memory reporting. Multi-depth union was replaced by a top-2-prefix variant because nested prefix unions collapse to the shallower prefix.
- Timing is single-run and load-sensitive; it is illustrative, not a latency-savings claim.
- Evaluation scripts do not verify every embedding/codebook hash on load; review verified hashes and re-fit seed-0 codebooks.
- Code text normalization stripped trailing whitespace and collapsed blank lines beyond the protocol's first-line normalization wording; checkout revisions and license metadata are archived in manifests.
- Stage J has no independently adjudicated real Worker traces; raw 46 session logs were not exported or relabelled.

## 9. Worker boundary

Worker and `packages/opencode-relate` were not changed. There is no Semantic ID integration, runtime dependency, inference route, model-routing policy change or production configuration change. Existing `relate`, `relate_many`, `relate_rank`, `relate_health`, `UNKNOWN`, evidence and authority boundaries remain intact.

## 10. Research backlog (recorded, not obligations)

These are possible future investigations requiring a distinct hypothesis, prospective protocol, evidence and resource authorization. They do not reopen SID or constitute outstanding SID-02 work:

- CodeBERT or other code-specialized/stronger encoder transfer.
- Tie-aware structural relevance evaluation.
- Repository-level transfer across multiple unseen projects and embedding models.
- Stronger task-aligned discrete representations (if a new hypothesis justifies them).
- Separately justified generative retrieval experiments with demonstrated candidate-recall headroom.
- Independently adjudicated Worker execution traces for agent compatibility evaluation.

A separate, more fundamental RELATE question suggested by this programme is: **can learned relationship geometry reliably transfer between domains, repositories and embedding models?** That question must not be conflated with this closed Semantic ID programme.
