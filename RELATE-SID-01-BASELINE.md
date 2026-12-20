# RELATE-SID-01 — Stage 0 Baseline

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Date:** 2026-12-20
**Status:** Stage 0 complete (G0 met). No implementation, scientific qualification, Worker integration or adoption is claimed.
**Working tree effect:** this report only. Both canonical repositories remain otherwise unchanged.

## 1. Repository state

Both repositories are clean, on `main`, and identical to their locally known `origin/main` revisions.

| Repository | Path | Branch | HEAD | Origin/main | Working tree |
| --- | --- | --- | --- | --- | --- |
| RELATE | `C:\Projects\relate` | `main` | `1de8c95b3995791042d6eb1c150c64c7cdb3492f` | same | clean |
| Worker | `C:\Projects\worker` | `main` | `c953f9f7bc08d03f2fae0a815524e7be90c004e0` | same | clean |

Additional observations:

- The reference `C:\Projects\ai` checkout is on `main` at `09c2c6ca757a58c5115119d84eeda4c388621ab2`, clean, and was inspected read-only. No change is proposed to it.
- No AGENTS.md exists in `C:\Projects\relate`.
- Applicable rules read: `C:\Projects\worker\AGENTS.md` and `C:\Projects\worker\packages\opencode-relate\AGENTS.md`.
- Existing architecture documents read: RELATE `README.md`, `docs/scientific-state.md`, `evidence/RELATE-1.0-AUDIT.md`; Worker `docs/workspace.md`; package `README.md`, `DESIGN.md`, `experiments/E01-freeze.md`, `experiments/trace-extraction-protocol.md` and `experiments/replay-schema.json`.
- There are no unrelated uncommitted changes to preserve. No feature branch or worktree was needed for a read-only Stage 0.

## 2. Architectural rules that constrain the extension

RELATE's applicable invariants are implemented, not merely stated:

- Identity is not quality, compatibility or usability (`SpaceIdentity`, `PreservationProfile.usable_for`).
- Every vector transformation creates a derived space with a new hash and lineage; preservation permission never propagates through lineage.
- Evaluation requires an explicit `ReferenceFrame`; verdicts are policy-scoped (`PASS`, `WARN`, `FAIL`, and fail-closed for unmeasured scopes).
- Hard-negative, neighborhood, counterpart, calibration and geometry results stay separate; no scalar compatibility score is manufactured.
- `RelationProjection` and `Relation` operate on an explicit embedding space and learned relation coordinates.
- Worker remains thin; `opencode-relate` is a deterministic, inference-free TypeScript plugin with a pure core and no Python or embedding dependency.
- Existing Worker tools/contracts are `relate`, `relate_many`, `relate_rank` and `relate_health`; `UNKNOWN` is first-class and rankings never carry execution permission.
- Model output, compatibility evidence and rankings are never acceptance or authority.

Implication for SID-01: `VectorTransformation` and `PreservationProfile` are shaped for continuous numeric vectors. A semantic address is categorical derived metadata, so it needs an explicit typed discrete contract and discrete preservation measurements rather than overloads of the vector contracts.

## 3. Capability inventory

### 3.1 RELATE (Python)

| Capability | Location | What exists now | SID-01 relevance |
| --- | --- | --- | --- |
| Space identity | `src/relate/spaces/identity.py`, `registry.py`, `derivation.py` | Hashed pipeline identity (`model`, revision, tokenizer, prefixes, length, truncation, dtype, normalization, post-processing), derived identities, registry | Reuse identity discipline; do not treat discrete code sequences as vector spaces |
| Relation projection | `src/relate/model.py`, `src/relate/relations/base.py` | Ridge fit from frozen embeddings to external relation coordinates, robust IQR scaling, Chebyshev search, optional cosine candidate pool, NPZ save/load | Reuse `Relation.project` as a relation-conditioned input path; relation artifact lacks a full portable representation identity today |
| Transformation contract | `src/relate/transformations/contract.py` | `TransformationSpec`, `TransformationArtifact`, `TransformationProvenance`, `VectorTransformation`, `ContentTransformation`, canonical hashing | Extend with a separate discrete transformation contract; do not make code tuples satisfy `VectorTransformation` |
| Compression | `src/relate/transformations/compression.py` | PCA, seeded random projection, prefix truncation; fit/transform separation; artifact provenance | Baselines D/E/F comparison; existing code does not learn discrete codebooks |
| Semantic operators | `src/relate/transformations/operators.py`, `evaluate.py`, `records.py` | Content cases, identity/constant-delta/linear/affine operators, selection and `NONE_PASS` | Preserve; content transformations are distinct from discrete encodings |
| Observatory | `src/relate/observatory.py` | Space registration, bridge fitting/evaluation, derived lineage, canonical transformation evaluation, compression/operator façades, evidence and calibration lists, result inspection | Add discrete encoding through a new typed path; lineage must compose but verdicts must not |
| Hard-negative evaluation | `src/relate/evaluation/hard_negatives.py`, `baselines.py`, `cards.py` | Injected scorer, WIN/TIE/LOSS, per-relation/group deltas, evaluation cards | Reranking comparisons and negative controls |
| Geometry diagnostics | `src/relate/evaluation/geometry.py` | CKA, effective rank, participation ratio, TwoNN, sampled geometry | Reconstructed-vector geometry only; never compute CKA/cosine directly over arbitrary code indices |
| Neighborhoods | `src/relate/evaluation/neighborhoods.py` | Neighborhood overlap, top-1 agreement, counterpart recovery, local density, hubness, stability | Baseline metrics; add prefix/collision-aware discrete equivalents |
| Calibration | `src/relate/evaluation/calibration.py`, `retrieval/calibration.py`, `retrieval/policy.py` | Distributions, ROC/EER, operating points, ambiguity, decisions, policy | Measure calibration transfer and false-confidence; do not present heuristic scores as probabilities |
| Preservation | `src/relate/evaluation/preservation.py` | Explicit reference frames, typed requirements, policies, scoped verdicts and profiles | Separate reconstructed-vector and direct-discrete profiles; add true unknown/insufficient-evidence handling where needed |
| Signal bundles | `src/relate/retrieval/signals.py` | Evidence-only per-result bundle; external signals separated | Candidate discovery should emit explicit provenance and limitations, not authority |
| Evidence/operations | `src/relate/inventory.py`, `replay.py`, `option_b_replay.py`, `export_space_artifact*.py` | Read-only asset inventory, deterministic replay, verified projection export | Patterns for fingerprints, immutability, validation and artifact manifests |
| Benchmarks | `benchmarks/{bridges,calibration,compression,cross-space,geometry,hard-negatives,neighborhoods,operators,preservation,signal-bundles}/` | Deterministic fixtures, `run.py`, `--check`, `expected/` JSON artifacts, provenance | Reuse runner/check convention and pre-registered policy style; fixtures are synthetic/deterministic |
| Corpus | `corpus/`, `corpus/doc/`, `corpus/dev/` | Text/label/query releases, splits, validators, deterministic builders | Labels and splits are available; no embeddings are committed |

The `benchmarks/README.md` directory list is stale relative to the ten benchmark directories actually present (`relation-search`, `retrieval`, `transformations` are not directories; `hard-negatives`, `neighborhoods`, `geometry`, `cross-space`, `preservation`, `signal-bundles` exist). This is documentation drift, not a runtime failure.

### 3.2 Worker `opencode-relate` (TypeScript)

| Capability | Location | What exists now |
| --- | --- | --- |
| Plugin adapter | `src/plugin.ts`, `src/index.ts` | Thin OpenCode V2 plugin registration; four tools |
| Pair classification | `src/engine/classify.ts`, `types.ts`, `tools.ts` | Cue-based deterministic classifier; six labels including `UNKNOWN`; direction, evidence spans, producer provenance |
| Compatibility ranking | `src/engine/compatibility.ts`, `ranking-types.ts` | Asymmetric need→action affinity + lexical grounding; five rank relations; explicit 0.55 top / 0.15 margin / 0.40 ambiguity floor; `observed`/`ambiguous`/`unknown`; no permission fields |
| Tools | `src/tools.ts` | `relate`, `relate_many` (1–8), `relate_rank` (1–16), `relate_health` |
| Evaluation | `scripts/eval.ts`, `scripts/eval-actions.ts`, `tests/battery.json`, `tests/action-battery.json` | 24-case classification battery and 12-case authored action battery; offline evaluators |
| Freeze/protocol | `experiments/E01-freeze.md`, `trace-extraction-protocol.md`, `replay-schema.json`, `replay-example.json` | E01 frozen as regression/architectural evidence only; real-trace v0.2 protocol exists but no derived real-trace evaluation dataset is present |
| Integration boundary | `package.json` | Runtime dependency only on `@opencode/plugin`; no embedding model, no Python process, no vector store, no provider configuration |

### 3.3 Duplicate-capability check

No existing semantic-ID, vector-quantization, residual-quantization, codebook, product-quantization, learned discrete representation, hierarchical codebook, semantic-address trie, catalogue resolution or generative-retrieval implementation exists in either repository. Existing "compression" means continuous PCA/random projection/prefix truncation, not learned discrete encoding. Existing "catalogue" in Worker refers to model catalogues, unrelated to semantic addresses.

No existing relation observations or compatibility scoring should be replaced: candidate discovery and ranking are separate capabilities.

## 4. Test baseline

Environment: Windows, Python 3.13.15, NumPy 2.5.5, scikit-learn 1.9.1 (optional replay extra), Node 25.8.2, Bun 1.4.3.

| Suite | Command | Result |
| --- | --- | --- |
| RELATE full Python suite | `python -m pytest -q` in `C:\Projects\relate` | **136 passed, 1 failed, 1 warning** (137 collected, 5.94 s) |
| Worker RELATE typecheck | `bun run typecheck` in `packages\opencode-relate` | passed |
| Worker RELATE tests | `bun run test` | **13 passed, 0 failed** (5 suites) |
| Worker offline tool load | `bun run load-check` | passed: `relate`, `relate_many`, `relate_rank`, `relate_health` |

Pre-existing failure:

- `tests/test_export_space_artifact.py::test_export_space_artifact_reproduces_published_predictions`
- The test asserts `result["verification"]["published_test_predictions_exact"]`, but commit `06664d0` replaced that field with the finer-grained `published_prediction_artifact_exact`, `runtime_predictions_bit_exact`, `runtime_predictions_numerically_equivalent`, `runtime_prediction_reproduction` and related fields (`src/relate/export_space_artifact.py:422-444`). The exporter itself returns `SPACE_PROJECTION_EXPORTED_AND_VERIFIED`.
- This is a stale test assertion unrelated to SID-01. It was recorded here before Stage 1 and corrected separately in `tests/test_export_space_artifact.py` to assert the current `published_prediction_artifact_exact` plus runtime numerical-equivalence fields. No exporter behavior changed. No other RELATE test fails.

Ordinary tests do not require network access, live model inference, PostgreSQL or credentials. Worker focused checks performed no inference.

## 5. Data and artifact availability

### 5.1 Committed data (present)

| Asset | Contents | Counts / fingerprints | Embeddings |
| --- | --- | --- | --- |
| `corpus/relate-0.2.0/` | Items, typed pairs, graded queries, splits, BM25 scores, datasheet | 1,173 items, 1,181 pairs, 411 queries; 5 domains; 11 relation labels; 63 template families; 250 entity families; corpus hash `695654cbd0bdadcbe0140f85927ad8799a6a3306ab431bc1ec48fdec195f7719` | **None** |
| `corpus/doc/relate-doc-0.1.0/` | 45 long documents, 595 compressions, 260 transformation pairs, splits | corpus hash `111cc2bb9008557d632061f98a0e4f847b91293e31bcdb2d78285a35de7f7914` | **None** |
| `corpus/dev/corpus/` | Small development corpus | 54 items, 36 pairs, 3 queries | **None** |
| `space/assets/option-b-demo-projection.npz` + `.json` | Historical Option B fitted projection only (25,102-byte NPZ; 768 embedding dimensions → 3 relation coordinates) | Projection artifact and verification hashes | **No source/train/test embeddings** |

The committed corpus is a controlled synthetic/template-generated diagnostic instrument, not an application trace corpus. Its splits are usable for deterministic fixture work, but synthetic correctness alone cannot establish retrieval utility or generalization.

### 5.2 Referenced assets that are absent locally

The following were checked and are **not present**:

- `C:\Projects\relate\.writer\` — absent.
- `.writer/benchmarks/embedding-cache.sqlite3`, per-run `real_embeddings.npz`, and `manifests/` directories referenced by the README replay recipes — absent.
- Historical Option B cache paths `.writer/option-b/cache/gpu-batch10-a.sqlite3` / `-b.sqlite3` — absent.
- Historical checkout `C:\Projects\similarity_is_relative` and its `artifacts\canonical\option-b` — absent.
- `C:\Projects\relate_new` and `C:\Projects\opencode-relate` — absent.
- The only binary array/database-like file in the RELATE checkout is the demo projection NPZ above; no `.npy`, `.sqlite3`, `.parquet` or `.pkl` assets are present.
- Inspection of `C:\Projects\ai` found no preserved embedding cache, and its architecture remains untouched.

The benchmark documentation is explicit that CodeBERT assets are absent from this machine and that historical figures are treated as external references, not reproduced results.

### 5.3 Consequence

Stage 1–4 implementation and deterministic correctness tests can proceed with NumPy on controlled fixtures and committed labels. **Stages 6+ scientific retrieval evaluation cannot be qualified from the current checkout**: no frozen real embedding matrices, no approved embedding-generation provision, and no eligible model call authorization were established in Stage 0. Generating embeddings or invoking any model would require the existing approved provider/execution path; no such call was made. Until that prerequisite is supplied, any experimental outcome is fixture-level only and must be labelled as such.

## 6. Architectural risks and design constraints

| Risk | Evidence | Required handling |
| --- | --- | --- |
| Overloading continuous vector contracts | `VectorTransformation` assumes numeric input/output; `evaluate_transformation` computes cosine/Chebyshev/CKA/neighborhoods | Introduce a typed discrete transformation and separate discrete preservation measurement; never pass integer code tuples through continuous CKA/cosine as if they were coordinates |
| Representation identity is finer than a code sequence | `SpaceIdentity` hashes the representation pipeline; a code sequence alone is not unique without codebook and fit provenance | Define `SemanticRepresentationIdentity` / codebook identity binding source space hash, encoder revision, relation projection identity, codebook ID/version, training corpus fingerprint, algorithm, codebook sizes, code length, policy, seed/fit parameters and evidence references |
| Relation projections lack a standalone portable identity | `Relation` stores `name`, `projection`, `space_hash`, `method`; `RelationProjection.save` does not include relation names/corpus/identity metadata | Before relation-conditioned SIDs, compute and serialize an explicit relation-representation identity (space hash + projection parameters + relation names + training correspondence/corpus fingerprint); keep direction/roles explicit |
| Directional relations are not item-level coordinate maps | `RelationProjection` maps an item embedding to relation coordinates; no pairwise role representation exists | Treat directional relations as ordered role-conditioned representations/scoring (evaluate both directions separately); do not infer direction from prefix similarity |
| Code index is categorical | Existing geometry code treats every column as a real coordinate | Use exact/prefix agreement, codebook-aware distances, reconstructed-vector geometry, collision/coverage metrics and task metrics; keep reconstructed-vector verdict separate from direct-discrete retrieval verdict |
| Catalogue ambiguity and eligibility | No catalogue exists; Worker compatibility ranking already distinguishes eligibility from scoring | Catalogue must allow multiple canonical IDs per address, multiple addresses per item, caller-supplied eligibility, explicit unknown/stale/ambiguous/retired outcomes, and deterministic export/import; RELATE invents no permissions |
| Codebook lifecycle | No versioning exists; derived identities are immutable and lineage preserves parent hashes | Codebooks and catalogues need versioned coexistence, migration/aliasing policy, stale/rejected artifacts, deterministic reload; canonical IDs never depend on addresses |
| Test baseline not green | One pre-existing exporter test fails | Fix separately before G11; do not conceal it inside SID work or report the baseline as fully passing |
| Scientific data gap | No frozen embedding caches; corpus is synthetic; Worker action battery is authored/frozen and circular | Do not claim G5–G8/G10 from synthetic fixtures or authored batteries; require frozen split manifests, real held-out embeddings/traces and independent adjudication |
| Scope creep into Worker execution | Worker laws keep gateway thin, tools inference-free, policy/authority external | Any semantic capability is optional, disabled by default, candidate-only; no inference, no model-routing change, no automatic acceptance, no Python runtime dependency |
| Dependency / portability | RELATE runtime depends only on NumPy; Worker package depends only on `@opencode/plugin` | Keep NumPy-only initial quantization; prefer canonical JSON + validated portable artifacts; avoid database/model dependencies in the core |

## 7. Proposed implementation plan

The plan is intentionally ordered by evidence and keeps later gates contingent.

1. **Stage 1 — contracts and identity (G2/G3 foundation).** Add `relate.semantic_ids` with frozen dataclasses/enums for `SemanticID`, codebook spec/artifact, `SemanticEncodingProfile`, `SemanticRepresentationIdentity`, `SemanticAddress`, catalogue entry, retrieval result and explicit error/abstention reasons. Canonical hashing and validation must bind every field listed above; incompatible codebooks never compare equal. Keep canonical item IDs separate from addresses.
2. **Stage 2 — deterministic discrete encoders.** Implement lightweight NumPy k-means/hierarchical clustering with configurable depth/branching, deterministic seeded fitting, fit/transform separation, collision reporting, reconstruction statistics and canonical serialization. Add residual vector quantization with configurable stages/sizes, residual/reconstruction error, utilization and artifact validation. Do not add a neural RQ-VAE or new heavy dependency initially.
3. **Stage 3 — relation-conditioned representations.** Define a serializable relation-representation identity around `RelationProjection`; compare native general codebooks against relation-projected codebooks per relation and for both directions where directional. Support multiple independent representations per item and test cross-relation incompatibility.
4. **Stage 4 — Observatory integration.** Add a typed discrete encoding producer and an explicit discrete evaluation path that records new derived representation identity/lineage without using vector preservation as a proxy. Measure prefix agreement, codebook-aware distances, reconstructed-vector geometry, collisions/occupancy/coverage and task metrics. Keep vector, reconstructed-vector and direct-discrete verdict scopes separate. Preserve all existing compression/operator/bridge behavior.
5. **Stage 5 — catalogue and retrieval.** Implement canonical ID↔address catalogue with versioned codebooks, prefix trie/index, exact/prefix lookups, multi-address and multi-item collisions, stale/retired/incompatible rejection, deterministic JSON import/export, eligibility filtering supplied by caller, and explicit unknown/no-result outcomes. Retrieval strategies: exact, longest prefix, codebook-aware approximate, prefix + cosine rerank, prefix + RELATE rerank, relation-conditioned.
6. **Stage 6–8 — benchmarks and lifecycle (conditional on data).** First add reproducible deterministic fixture benchmarks and artifact `--check` runners. Then, only when approved frozen real embeddings and split manifests exist, pre-register policies and metrics (Recall@1/5/10, MRR, nDCG where labels support it, hard-negative accuracy, candidate recall/reduction, abstention, cold-start, unseen-family, directional consistency, calibration transfer, cost/latency) before opening held-out results. Run multi-seed stability, catalogue growth, codebook refit/version migration, embedding-model revision and corruption tests.
7. **Stage 9 — generative retrieval (only if G7 passes).** Start with deterministic prefix and frequency baselines, then a lightweight learned sequence predictor; compare independent code prediction vs autoregressive prediction and constrained decoding. Any LLM/vocabulary-expansion work is a separate authorized, budgeted step with honest labeling and no hidden paid/free fallback.
8. **Stage 10–12 — optional Worker contract (only for qualified capabilities).** Define a versioned portable JSON semantic-catalogue/candidate artifact with provenance, representation/codebook/catalogue identifiers, strategy, eligibility and limitations. Keep `opencode-relate` inference-free and disabled by default; preserve all four existing tools/schemas and never turn candidate discovery into compatibility truth. Evaluate integration options (portable artifact reader/resolver first; explicit provider only if justified) without making Python a mandatory Worker runtime dependency.
9. **Stage 13–18 — independent evaluation, review and release gates.** Real-trace agent compatibility evaluation requires the existing v0.2 extraction protocol, independent adjudication and no score exposure. Independent scientific/engineering review is a separate gate. Only after G11 can a reviewable release be proposed; no merge, deployment, plugin activation or package publication without owner approval.

## 8. Stage 0 gate verdict

- **G0 (baseline recorded and existing functionality understood): PASS.**
- **Implementation completeness:** not started beyond Stage 0.
- **Scientific qualification:** none; blocked at retrieval evaluation by absence of frozen/approved embeddings and held-out data.
- **Worker integration:** no change; baseline only.
- **Operational qualification / production readiness:** none claimed.

Next executable work without new authorization or data: Stages 1–4 and deterministic fixture/conformance tests in RELATE. Real-data Stages 5–8 and any Worker capability require the embedding/trace prerequisites and the gate outcomes above.
