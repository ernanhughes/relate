# RELATE-SID-01 — Results and Final Report

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Date:** 2026-12-20
**Overall verdict: BLOCKED** — experimental core implementation is in place and tested, but scientific qualification and any Worker integration are blocked by unavailable real embedding/trace data and unmet gates G5–G8/G10/G12.

## 1. Verdicts

| Dimension | Verdict | Basis |
| --- | --- | --- |
| Implementation completeness | **PARTIAL** | Stages 0–5 core (contracts, two encoders, relation-projected codebooks, Observatory integration, discrete preservation, catalogue/retrieval, tests, fixture benchmark, docs). Generative retrieval (Stage 9), Worker integration (Stages 11–12) and operational qualification (Stages 17–18) were not built because their prerequisites/gates were not met. |
| Scientific qualification | **BLOCKED** | No frozen/approved real embeddings or real-trace adjudication data exist in the checkout. Only a synthetic fixture was run; it cannot establish retrieval utility, cold-start generalization, relation-conditioned benefit or agent compatibility. |
| Worker integration | **BLOCKED (intentionally not attempted)** | G7 and G10 are unmet; integrating an unqualified capability would violate the evidence-first boundary. Portable-artifact options are documented in `RELATE-SID-01-INTEGRATION.md`. |
| Operational qualification | **BLOCKED** | No real-data latency/cost, host smoke test, deployment rehearsal or independent review. No model calls or external spend. |
| Production readiness | **BLOCKED** | No production-readiness claim; capability remains experimental. |

## 2. Gate status

| Gate | Status | Evidence / reason |
| --- | --- | --- |
| G0 Baseline recorded | **PASS** | `RELATE-SID-01-BASELINE.md`; both repos clean at inspected heads |
| G1 Research claims classified | **PASS (abstract-level for papers)** | `RELATE-SID-01-RESEARCH.md`; full paper bodies not read, stated explicitly |
| G2 Discrete encoding reproducible | **PASS** | hierarchical k-means + RQ, deterministic tests, fixture `--check` MATCH |
| G3 Identity/versioning/catalogue validated | **PASS** | 23 focused contract/catalogue/retrieval tests including tamper/import rejection |
| G4 RELATE preservation integration | **PASS** | typed discrete profile; Observatory registration/lineage/evaluation; separate `reconstructed_vector`/`direct_discrete` kinds |
| G5 Held-out encoding/retrieval experiments | **BLOCKED** | no real frozen embeddings; fixture only |
| G6 Relation-conditioned addressing independently evaluated | **BLOCKED** | path implemented and fixture-exercised; no real held-out relation experiment |
| G7 Practical advantage/tradeoff | **NOT MET** | fixture shows prefix candidate reduction with recall loss; no real-data advantage |
| G8 Generative retrieval | **NOT STARTED** | G7 not met; no model calls authorized/performed |
| G9 Worker integration contract | **NOT APPLICABLE** | capability not qualified; design only, no Worker change |
| G10 Real agent compatibility evaluation | **BLOCKED** | no adjudicated real-trace v0.2 corpus |
| G11 Existing regressions | **PASS** | RELATE 160 passed; Worker package typecheck, 13 tests, load-check passed |
| G12 Independent review | **BLOCKED** | not obtained; self-checks are not independent review |
| G13 Operational demo/rollback | **PARTIAL** | reproducible fixture demo and rollback notes; no real-data/host smoke |

## 3. What was delivered

### RELATE code (`src/relate/semantic_ids/`)

- `contracts.py`: `SemanticID`, `SemanticEncodingProfile`, `SemanticRepresentationIdentity`, `SemanticAddress`, `CatalogueEntry`, retrieval candidate/result contracts, explicit error/status vocabulary, runtime-checkable `SemanticCodebook` protocol.
- `hierarchical.py`: deterministic recursive k-means codebook with configurable branching/depth, seeded fitting, unseen-item encoding, prefix traversal, reconstruction, fit diagnostics and canonical JSON serialization.
- `residual_quantization.py`: multi-stage residual vector quantizer with reconstruction, utilisation/error summaries, serialization and tamper detection.
- `relation.py`: `relation_projection_hash` and `fit_relation_codebook` over existing `Relation`/`RelationProjection`; codebook identity binds relation name and projection hash.
- `catalogue.py`: multi-namespace versioned catalogue, many-to-many entries, retired states, deterministic canonical export/import, integrity hashes, prefix trie, validation.
- `retrieval.py`: exact, longest-prefix, codebook-aware reconstruction lookup, reranking-only reorder, cosine and RELATE reranker factories; explicit unknown/ambiguous/retired/incompatible/no-eligible outcomes; caller-supplied eligibility.
- `evaluation.py`: code utilisation/entropy/collision/prefix statistics, prefix-neighbour recall, reconstruction metrics, reconstructed-vector results, direct-discrete results, and `DiscretePreservationProfile` with `PASS`/`WARN`/`FAIL`/`INSUFFICIENT_EVIDENCE`.
- `observatory.py`: semantic representation registration, semantic lineage traversal, and scoped semantic evaluation through the existing Observatory.

### Tests and fixture

- `tests/test_semantic_ids.py`, `tests/test_semantic_catalogue.py`, `tests/test_semantic_preservation.py`: 23 new focused tests covering deterministic fitting, fit/transform separation, empty/non-finite/invalid inputs, collisions, unused codes, serialization round-trips, tamper rejection, incompatible codebooks, multi-address/multi-item catalogues, version coexistence/retirement/eligibility, prefix longest-match, rerank safety, relation-conditioned codebooks, discrete metric definitions, PASS/FAIL/WARN/INSUFFICIENT_EVIDENCE, separation of reconstructed vs direct verdicts, and Observatory lineage/permission non-transfer.
- `benchmarks/semantic-ids/`: deterministic synthetic A–I baseline fixture with `summary.json`, `provenance.json`, `manifest.json` and byte-identical `--check`.
- Corrected the pre-existing stale assertion in `tests/test_export_space_artifact.py` (no exporter behavior changed).

### Documentation

`RELATE-SID-01-BASELINE.md`, `RELATE-SID-01-RESEARCH.md`, `RELATE-SID-01-DESIGN.md`, `RELATE-SID-01-EXPERIMENTS.md`, `RELATE-SID-01-INTEGRATION.md`, this results report; README/benchmark index updated.

### Worker

No change. `packages/opencode-relate` is clean; existing tools/contracts/inference-free behavior untouched. Worker checks re-run: typecheck passed, 13 tests passed, offline load check returned `relate, relate_many, relate_rank, relate_health`.

## 4. Comparative fixture results

Synthetic fixture only (80 test queries, 80-item catalogue, 12 latent families, 3 unseen-family test split, codebooks fitted on train families only). See `RELATE-SID-01-EXPERIMENTS.md` for method and caveats.

| Arm | Method | nDCG@10 | MRR@10 | Recall@10 | Candidate recall@10 | Candidate reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Random | 0.527246 | 0.699896 | 0.528750 | 1.000000 | 0.000000 |
| B | Native cosine | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| C | RELATE relation retrieval | 0.556427 | 0.812619 | 0.538750 | 1.000000 | 0.000000 |
| D | PCA-6 + cosine | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| E | Hierarchical SID prefix + reconstruction | 0.860468 | 0.979167 | 0.827500 | 0.827500 | 0.705696 |
| F | Residual-quantized SID reconstruction | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| G | Relation-conditioned SID | 0.496216 | 0.525050 | 0.497500 | 1.000000 | 0.000000 |
| H | Hierarchical prefix + cosine rerank | 0.863874 | 1.000000 | 0.827500 | 0.827500 | 0.705696 |
| I | Hierarchical prefix + RELATE rerank | 0.861483 | 0.985417 | 0.827500 | 0.827500 | 0.705696 |

Fixture caveat: clusters are easy and saturate cosine/PCA/RQ; E/H/I reduce candidate pools ~70.6% but lose 17.25 percentage points of Recall@10 (candidate recall 0.8275 vs 1.0) because prefix buckets omit some relevant items. Reranking improves top-1 inside the pool (H 1.0, I 0.975) but cannot recover omitted candidates. G underperforms on this fixture. **No real-embedding winner is established.**

## 5. Final report — required questions

1. **What precisely did Netflix's approach add to existing capabilities?** As reported by the blog/abstracts: learned discrete content-derived SID sequences with prefix structure, an LLM with expanded SID vocabulary and a shared recommendation/content-question objective, autoregressive constrained beam search versus MTP, and claimed offline cold-start/ranking/QA gains with a reported language-regression tradeoff. None of these existed in RELATE or `opencode-relate`, and none were reproduced here.
2. **Which parts already existed?** Space/representation identity, linear relation projections, Chebyshev relation search, discrete transformation lineage discipline, scoped preservation/calibration/neighborhood/hard-negative evaluation, codebook-free PCA/random/prefix compression, deterministic benchmark manifests, and directional compatibility/UNKNOWN contracts in Worker.
3. **Which new capabilities were implemented?** Deterministic hierarchical and residual-quantization codebooks, full semantic representation/codebook identity binding, relation-projected codebooks, versioned semantic catalogue and prefix resolution, explicit retrieval outcomes/eligibility, reconstruction-space lookup, reranking-only adapters, separate discrete preservation profiles, Observatory registration/lineage/evaluation, and a fixture benchmark.
4. **Which discrete encoding strategy performed best?** Not established scientifically. On the synthetic fixture, RQ reconstruction and PCA/cosine all saturated at 1.0; hierarchical prefix retrieval had lower recall but large candidate reduction; RQ cannot be declared best from an easy fixture.
5. **Did relation-conditioned Semantic IDs outperform general Semantic IDs?** Not on the fixture (G nDCG 0.496 vs B 1.0 / F 1.0). This does not test the real hypothesis because the fixture relation target was a shallow two-coordinate synthetic relation. Real-data G6 is blocked.
6. **Which relationships were preserved?** At implementation level: codebook/representation identity, version separation, canonical-id separation, exact code/catalogue consistency, eligibility filtering, and deterministic reconstruction/prefix measurements. On real embeddings: none measured; preserved/lost relationships remain unknown.
7. **Which relationships were lost?** In the fixture, hierarchical prefix generation lost 17.25 percentage points of accessible recall (candidate recall 0.8275) while reducing candidates ~70.6%; code quantization/reconstruction is lossy; relation-conditioned G lost ranking quality on the fixture. No real relation/hard-negative preservation claim is possible.
8. **Did cold-start performance improve?** Not demonstrated. The fixture encodes unseen synthetic families, showing the mechanics work without refitting; there is no real cold-start comparison and no evidence of improvement.
9. **How much candidate reduction was achieved?** 70.5696% on the fixture for hierarchical prefix pools (mean pool 23.25 vs 78 other items), with the recall tradeoff above. No real-data reduction measured; RQ/relation retrieval currently scores the full active pool before top-k truncation.
10. **What was lost through compression?** Fixture prefix candidate recall and some top-1 ranking quality; source-vector reconstruction error from quantization; collisions/unused codes from finite codebooks; and in the fixture, global geometry quality can remain high while direct retrieval still loses candidates. Real-data loss is unmeasured.
11. **How stable are addresses across catalogue updates?** Identity/versioning mechanics are deterministic and tested (round-trip, version coexistence, retire, tamper rejection). Long-run address stability under distribution shift/new embeddings/refit is untested. Addresses are not assumed stable across refits; versioned coexistence and explicit migration are required.
12. **Did generative retrieval offer measurable incremental value?** Not evaluated. Stage 9 was not entered because G7 was not met; no LLM, fine-tuning, vocabulary expansion or constrained decoding was performed. Model calls/tokens/cost: 0 / 0 / $0.
13. **Did semantic candidate discovery improve agent compatibility ranking?** Not evaluated. Worker was not changed; the existing 12-case authored battery remains regression-only. Real-trace evaluation (G10) is blocked.
14. **What are the actual computational costs?** Only fixture-local measurements: ~92 ms to fit all fixture codebooks/projection/PCA, ~2 ms to encode 80 test items on one Windows machine; codebook JSON sizes: hierarchical 21,743 B, RQ 4,146 B, relation-RQ 1,508 B; 80-entry catalogue JSON ~16–17 KB. Timing is environment-dependent and excluded from checked artifacts. No production latency, memory or LLM costs were measured.
15. **What can safely be integrated into Worker?** Nothing operationally yet. Safe future inputs are portable canonical JSON catalogue/address artifacts and precomputed candidate results under an explicit versioned contract, only after G7/G10 pass.
16. **What should remain experimental?** All of `relate.semantic_ids`, relation-conditioned addressing, the catalogue format, fixture benchmark claims, and any future semantic candidate discovery in Worker.
17. **What ideas should be rejected?** Treating integer codes as continuous coordinates or computing cosine/CKA over raw code tuples; using a raw code sequence as identity; using reconstructed-vector PASS as direct retrieval permission; using prefix similarity as directional relationship evidence; silent substitution for unknown/stale/ineligible addresses; adding a database as a prerequisite; making Python RELATE a mandatory Worker runtime; and LLM/vocabulary expansion before real-data G7 and authorization.
18. **What still requires independent verification?** All scientific claims on real embeddings/traces, split/leakage audit, relation-conditioned and cold-start evaluation, statistical analysis, code/artifact review, and Worker host/operational smoke. None has been independently reviewed.
19. **Are both repositories in a reviewable state?** Yes for review: RELATE changes are additive on a local feature branch (not merged/pushed) with green tests and fixture check; Worker is clean and unchanged with passing focused checks. Independent review has not occurred.
20. **What is the next justified stage?** Provision approved frozen real embeddings (or authorize a bounded generation path) and freeze real split manifests, then execute G5–G7 with the documented prospective protocol. If G7 passes, obtain independent review and proceed to Stage 9 and separately to real-trace G10 before any Worker integration.

## 6. Self-review and known limitations

Self-review (not independent) checked: typecheck/lint of new Python files, full regression suite, no integer codes passed to continuous geometry, no permission fields on retrieval results, no Worker mutation, no model calls, no secrets/large binaries, deterministic fixture `--check`. Findings disposed: fixed import/lint issues and one stale exporter test.

Remaining limitations / obligations:

- No real-embedding scientific result; G5–G8/G10/G12 remain blocked.
- No neural RQ-VAE comparison; no product-quantization/ANN index.
- No constrained decoding or LLM generation; Stage 9 not started.
- Relation-conditioned API encodes projected item coordinates; explicit ordered-role models for directional pairs are future work.
- JSON artifacts are readable/portable but not size-optimized; no claim about large-catalogue storage.
- No live OpenCode host smoke test; Worker integration was not enabled.
- No commits pushed/merged; no production changes.

## 7. Rollback

- **Worker:** no change; nothing to roll back.
- **RELATE:** changes are confined to the local review branch, additive files (`src/relate/semantic_ids/`, three test files, `benchmarks/semantic-ids/`, SID-01 docs) plus README/benchmark-index updates, Observatory semantic methods, and the stale test assertion correction. Rollback is `git switch main` (keeping `main` untouched) or `git revert` of the review commit(s); if reviewing uncommitted files, remove the added files and restore modified files. There are no migrations, runtime activations or generated data outside the committed fixture expected JSON.
