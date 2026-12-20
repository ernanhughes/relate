# RELATE-SID-01 — Experiments and Evaluation

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Status:** only deterministic fixture verification has been executed. No real-embedding or real-trace scientific experiment has been run; G5–G8 and G10 remain unmet.

## 1. Data availability

| Dataset | Availability | Use in this stage |
| --- | --- | --- |
| Frozen real embedding caches (historical CodeBERT / benchmark NPZ / SQLite) | Absent from canonical checkout; historical checkout paths absent | Not used; real-data gates blocked |
| Committed RELATE text corpus (`corpus/relate-0.2.0`, 1,173 items / 1,181 pairs / 411 queries) | Present, labels and splits only, no embeddings | Available for a future embedding-backed experiment once vectors are provisioned |
| RELATE-DOC (`corpus/doc/relate-doc-0.1.0`) | Present, 45 docs / 595 compressions / 260 transformation pairs, no embeddings | Not used |
| Worker real-trace action dataset | Protocol/schema present; actual adjudicated v0.2 traces absent | Not used |
| Synthetic fixture (`benchmarks/semantic-ids/`) | Generated deterministically from seed | Used for software correctness and demo only |

## 2. Fixture benchmark

Location: `benchmarks/semantic-ids/run.py`
Expected artifacts: `benchmarks/semantic-ids/expected/{summary,provenance,manifest}.json`

Fixture design:

- 12 latent families × 40 items = 480 synthetic 12-dimensional vectors.
- Family-separated splits fixed before fitting: train families 0–7 (320 items), validation families 8–9 (80), test families 10–11 (80). The validation split exists in the manifest and is not used for tuning.
- Codebooks are fit on train only; test items belong to families unseen by the fit. Queries are the 80 test items; the eligible catalogue is the other 79 test items. Relevance is same latent family.
- Relation coordinates are a synthetic external target (first two embedding coordinates); a `RelationProjection` is fit on train. A relation-conditioned RQ codebook is fit on projected train coordinates and evaluated on projected test coordinates.
- No test labels are used to fit codebooks or the relation projection. The fixture is synthetic; its family labels are the construction target, not independent gold labels.

Reproduction from canonical Windows checkout:

```powershell
Set-Location C:\Projects\relate
python benchmarks/semantic-ids/run.py
python benchmarks/semantic-ids/run.py --check
python benchmarks/semantic-ids/run.py --diagnostics "$env:TEMP\relate-sid-fixture-diagnostics.json"
```

WSL equivalent:

```bash
cd /mnt/c/Projects/relate
python3 benchmarks/semantic-ids/run.py --check
```

Frozen fixture identifiers (from `expected/provenance.json`):

- `source_space_hash`: `d93a62ef80dd477c`
- `split_manifest_sha256`: `d13ece0e482675d1`
- `train_corpus_id_sha256`: `33a71ba661f99f3558d15cde5cbd2ad08ada6386e9f69d8ee1cadad8dba25802`
- `train_embedding_array_sha256`: `dbf35f5668cb56f298061c333a173ac5c41b69409bd82e326d8b118562db55f7`
- `test_embedding_array_sha256`: `434ff740d14a36f33675482842b0c042b4c2a864b71b12b18e8c28c6c1e56940`
- Hierarchical codebook: representation `4ca93ca3580274ec`, codebook `sidcb_d6d5684d06fcd95d`, artifact 21,743 bytes
- RQ codebook: representation `5cbbc5a14d5cb2af`, codebook `sidcb_68d92cf1c7c0ffeb`, artifact 4,146 bytes
- Relation-codebook: representation `d61344ab22456ba5`, codebook `sidcb_aff7621f307a53cf`, artifact 1,508 bytes
- Catalogue artifact bytes: hierarchical 16,481; RQ 16,483; relation 17,085

## 3. Fixture results (not scientific qualification)

All arms use `k=10`, 80 queries, catalogue size 80. `Recall@k` is relevant hits in top-k divided by `min(k, relevant available)`; `candidate_recall@10` is the ideal recall attainable from the candidate pool before reranking; `candidate_reduction` is `1 - mean candidate pool / 79`.

| Arm | Method | nDCG@10 | MRR@10 | Recall@5 | Recall@10 | Hit@1 | Candidate recall@10 | Candidate reduction | Mean pool |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Random retrieval | 0.527246 | 0.699896 | 0.550000 | 0.528750 | 0.500000 | 1.000000 | 0.000000 | 79.00 |
| B | Native cosine retrieval | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 79.00 |
| C | Existing RELATE relation retrieval | 0.556427 | 0.812619 | 0.550000 | 0.538750 | 0.687500 | 1.000000 | 0.000000 | 79.00 |
| D | Existing PCA compression (6 dims) | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 79.00 |
| E | Hierarchical SID prefix + reconstruction | 0.860468 | 0.979167 | 0.905000 | 0.827500 | 0.962500 | 0.827500 | 0.705696 | 23.25 |
| F | Residual-quantized SID reconstruction | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 79.00 |
| G | Relation-conditioned SID | 0.496216 | 0.525050 | 0.492500 | 0.497500 | 0.500000 | 1.000000 | 0.000000 | 79.00 |
| H | Hierarchical prefix + cosine rerank | 0.863874 | 1.000000 | 0.905000 | 0.827500 | 1.000000 | 0.827500 | 0.705696 | 23.25 |
| I | Hierarchical prefix + RELATE rerank | 0.861483 | 0.985417 | 0.905000 | 0.827500 | 0.975000 | 0.827500 | 0.705696 | 23.25 |

Coverage was 1.0 and empty-result rate 0.0 for every arm on this fixture.

What these numbers do and do not mean:

- The fixture clusters are trivially separable; native cosine, PCA and RQ reconstruction all saturate. This is a ceiling effect of fixture construction, not a method advantage.
- Hierarchical prefixes reduce the candidate pool by ~70.6% but lose candidate recall and Recall@10 (0.8275) because some true-family items fall outside the chosen two-code prefix bucket. Reranking cannot recover a candidate omitted at generation. H/I improve top-1 ordering inside the same pool but do not repair candidate loss.
- Relation-conditioned addressing is worse than native retrieval on this fixture. This is an honest negative fixture observation: the relation target was only two coordinates with a shallow 2-stage code; it does not test the scientific hypothesis on real relation structure.
- B, D and F tying at 1.0 is expected on easy clusters and is not evidence that compression is lossless in general.

Diagnostics (timing and fit costs) are excluded from `--check` artifacts because they are environment-dependent; they are written only when `--diagnostics` is supplied. One local run on the owner Windows machine recorded fixture fit ~92 ms (all codebooks/projection/PCA) and test encoding ~2 ms; these are fixture micro-timings, not operational benchmarks.

## 4. What would be required for real evaluation (not executed)

Before opening held-out results, an experiment card must be created with frozen manifests and pre-declared policies:

1. Provision approved frozen embeddings (or explicitly authorized generation through the approved provider path) for the committed RELATE corpus and/or historical benchmark assets, with model/revision/tokenizer/space hashes and split hashes.
2. Freeze train/validation/test partitions by family/domain/time before codebook fitting; ensure no test item or near-duplicate family in fit data. Record all sample ids, source hashes and split manifests.
3. Pre-register primary metrics and practical margins (for example Recall@5/10 or nDCG plus candidate reduction and latency tradeoff), class-specific relation metrics, abstention/UNKNOWN behaviour, and resource ceilings; do not select thresholds on test results.
4. Run all baseline arms A–I plus lexical/hybrid baselines where the task justifies them, with paired comparisons/uncertainty intervals and raw denominators per cohort.
5. Evaluate relation-conditioned codebooks separately by relation and direction, including cross-relation incompatibility and transfer to unseen families.
6. Test lifecycle scenarios (catalogue growth, new items without refit, codebook rebuild/migration, embedding revision, retired/corrupt artifacts) using separate frozen cohorts.
7. Only after G7 passes, open the generator stage (Stage 9): deterministic prefix/reconstruction baselines, lightweight learned sequence predictor, then constrained catalogue resolution. LLM/vocabulary experiments require separate authorization and budget; no model call was made in SID-01.

No performance thresholds were set after inspecting fixture results, and the fixture results are not used to select the real evaluation policy.
