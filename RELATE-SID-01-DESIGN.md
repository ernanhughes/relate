# RELATE-SID-01 — Design

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Status:** experimental implementation in RELATE; no Worker integration and no production-readiness claim.

## 1. Boundary and invariants

RELATE owns the scientific representation runtime:

- embedding/space identity and lineage;
- relation projections;
- codebook fitting and discrete encoding;
- discrete preservation measurement;
- catalogue resolution and candidate retrieval.

Worker/`opencode-relate` remains independent: directional relationship observations, directional compatibility ranking, evidence and `UNKNOWN`. It does not depend on Python RELATE, does not embed embeddings, and is unchanged by this stage.

The extension preserves the following laws:

- Canonical item identity is never replaced by a semantic address.
- A semantic address is replaceable derived metadata bound to an exact representation identity.
- A raw integer sequence is not self-identifying; two incompatible codebooks with the same integer sequence produce different `SemanticAddress` values.
- Codebook fitting is separate from encoding; encoding new data never mutates or refits an artifact.
- Continuous vector contracts (`VectorTransformation`) are not overloaded with categorical codes.
- Reconstructed-vector preservation does not automatically qualify direct discrete-code retrieval; they are separate `evaluation_kind`s and separate profiles.
- Relation/identity lineage grants no permission. Usability exists only as explicit scoped policy verdicts.
- A retrieval result returns candidates, not truth, compatibility, acceptance or execution authority.

## 2. Module map

```text
src/relate/semantic_ids/
    __init__.py               public exports
    contracts.py              identities, addresses, profiles, entries, result/error contracts
    _util.py                  finite vector/matrix validation (private)
    _kmeans.py                deterministic NumPy k-means (private)
    hierarchical.py           recursive hierarchical k-means codebook
    residual_quantization.py  multi-stage residual vector quantization
    relation.py               relation-projected codebook fitting and projection hash
    catalogue.py              versioned namespaces, entries, deterministic export/import, prefix trie
    retrieval.py              exact/prefix/reconstruction retrieval, cosine/RELATE rerank hooks
    evaluation.py             discrete preservation measurements and profiles
```

Integration with existing architecture:

- `Observatory` gained `register_semantic_representation`, `semantic_representation`, `evaluate_semantic_encoding`, and `lineage` traversal across semantic and vector derivations. Semantic lineage uses `DerivationRecord` with `kind="semantic_encoding"` and `transformation_id=codebook_id`; it carries no verdicts.
- `Relation` / `RelationProjection` feed `fit_relation_codebook`. The projection is consumed as an explicit relation-conditioned input path; no relation semantics are invented.
- `PreservationPolicy`, `Requirement`, `PreservationResult`, and `ReferenceFrame` are reused, but verdicts are emitted as `DiscreteScopeVerdict` with `PASS`, `WARN`, `FAIL`, or `INSUFFICIENT_EVIDENCE`. Missing required measurements are not silently treated as PASS or FAIL.

## 3. Identity and contracts

### 3.1 `SemanticEncodingProfile`

Fields: `algorithm`, `codebook_sizes`, `code_length`, `distance_policy`, `encoder_id`, `encoder_revision`, `seed`, `parameters`.

Validation requires positive codebook sizes, `code_length == len(codebook_sizes)`, finite JSON-serializable parameters and integer/None seed. The profile hash is deterministic.

### 3.2 `SemanticRepresentationIdentity`

Fields: `source_space_hash`, `profile`, `codebook_id`, `codebook_version`, `training_corpus_fingerprint`, optional paired `relation_name` + `relation_projection_hash`, `calibration_ref`, `preservation_ref`.

`representation_id` is the first 16 hex characters of SHA-256 over the canonical JSON body. `to_dict()` includes the computed id; `from_dict()` rejects tampering. This identity binds every item named in the plan: source space, encoder/algorithm revision, optional relation projection, codebook identity/version, training corpus fingerprint, codebook sizes, code length, distance policy, seed/fit parameters and evidence references.

### 3.3 Addresses and items

- `SemanticID(codes)` is a validated non-empty tuple of non-negative integers.
- `SemanticAddress(representation_id, codebook_id, codebook_version, codes)` binds a code sequence to its exact namespace; equality includes all fields.
- `CatalogueEntry(item_id, address, state, metadata)` carries canonical item identity separately. Multiple entries can share an address and one item can have multiple addresses.
- `SemanticRetrievalResult` contains strategy, explicit status, representation/codebook/catalogue identities, candidates, match counts, eligibility filtering counts, ambiguity flag, reason and metadata.

### 3.4 Codebook artifact identity

`HierarchicalCodebook` and `ResidualQuantizer` both expose `representation`, `codebook_id`, `dimensions`, `encode`, `decode`, `reconstruct`, `to_dict`, `from_dict`, `save`, `load`, and `content_hash`. The `SemanticCodebook` runtime-checkable protocol describes the shared surface.

`codebook_id = "sidcb_" + hash(fit content)` binds source space, corpus fingerprint, profile, relation binding and all centroid arrays. Reload recomputes it and rejects tampered centroids, schema or representation identity. Saved artifacts are deterministic canonical JSON; no pickle is used.

## 4. Discrete encoders

### 4.1 Hierarchical k-means (`fit_hierarchical_codebook`)

- Fits recursively on the fit matrix; each depth uses its configured branching factor from `codebook_sizes`.
- Child node ids use the mixed-radix prefix of earlier codes; unseen paths fall back deterministically to code `0` rather than failing encoding.
- Seeded k-means++ initialization plus deterministic Lloyd iterations with stable tie resolution. Empty clusters are repaired by moving the worst-fit point from a non-singleton cluster where possible; otherwise the unused code remains visible in diagnostics.
- At most the occupied nodes are stored. `levels[depth]` is a sorted tuple of `(node_id, centroids)` with centroid shape `(branching_at_depth, dimensions)`.
- Reconstruction of a path is the deepest available centroid encountered; unseen branches retain the last available ancestor centroid.
- Fits on a non-empty finite matrix; encoding accepts 1-D vector, 2-D matrix (including zero rows -> empty tuple) and rejects dimension/non-finite errors.

### 4.2 Residual vector quantization (`fit_residual_quantizer`)

- Fits one k-means stage per configured codebook size sequentially on the residual; stage `s` centroids quantize the remaining residual.
- Encoding walks the same residual chain; decoding sums the assigned centroids across stages.
- Fit summary reports initial/final MSE, per-stage inertia, used codes, iterations and residual MSE after each stage.
- The same validation, determinism, finite-data and serialization rules apply.

### 4.3 Scope limits

No neural RQ-VAE, autoencoder, product quantization index, ANN library or new dependency is introduced. The initial implementation is deliberately NumPy-only and inspectable.

## 5. Relation-conditioned representations

`relation_projection_hash(relation)` hashes the fitted `RelationProjection` parameters (coefficients, intercept, scaling statistics, embedding mean, alpha and relation names). It does not claim to identify the training corpus; the caller must supply `training_corpus_fingerprint` separately.

`fit_relation_codebook(relation, embeddings, ...)`:

1. projects source embeddings through the existing `RelationProjection`;
2. fits the configured residual or hierarchical codebook on projected coordinates;
3. records the native `source_space_hash`, `relation_name` and projection hash in `SemanticRepresentationIdentity`.

Encoding afterwards applies `relation.project` then the codebook's `encode`; the codebook itself operates on projected coordinates. Multiple codebooks can coexist for one item under distinct representation ids. This enables general and relation-specific addresses, including separate directional experiments, without equating raw integer codes across spaces. Directional relation experiments must model ordered roles outside the item-level projection; the current API does not claim that symmetric code prefixes express `SUPPORTS` versus `CONTRADICTS`.

## 6. Discrete preservation measurement

`semantic_ids.evaluation` implements:

- `code_statistics`: per-position codebook utilisation, entropy/normalised entropy, effective codes, max bucket fraction; exact-address collision count/rate; per-depth prefix uniqueness/collision/max bucket.
- `prefix_neighbor_recall`: fraction of each item's native cosine top-k whose prefix matches at each depth.
- `reconstruction_metrics` and `reconstructed_geometry`: continuous measurements only on decoded/reconstructed vectors.
- `direct_discrete_results`: converts code/prefix statistics into generic `PreservationResult` measurements (`codebook_utilization`, `discrete_identity`, `prefix_structure`, optional `discrete_neighborhood`).
- `reconstructed_vector_results`: continuous geometry/neighbourhood/reconstruction results against source vectors.
- `build_discrete_preservation_profile`: judges supplied measurements under explicit `PreservationPolicy` objects for one `evaluation_kind` (`reconstructed_vector` or `direct_discrete`).

Verdict rule: any failed required measurement -> `FAIL`; otherwise any missing required measurement -> `INSUFFICIENT_EVIDENCE`; otherwise any advisory miss -> `WARN`; otherwise `PASS`. Policy scopes without a measured verdict are fail-closed in `usable_for(scope)`. A reconstructed-vector profile never creates a direct-discrete verdict; a direct profile never reuses reconstructed geometry as a proxy.

## 7. Catalogue and retrieval

### 7.1 Catalogue

`SemanticCatalogue` contains one namespace per representation identity. A namespace has `catalogue_version`, `status` (`active`/`retired`), sorted unique `CatalogueEntry` entries and metadata. Entries are validated against the namespace representation's exact id, codebook id/version, code length and per-position code ranges.

Export/import is deterministic canonical JSON with a content-derived `catalogue_id`. Duplicate namespaces, duplicate `(item_id, codes)` entries, malformed fields, invalid ranges and tampered ids are rejected.

### 7.2 Resolution outcomes

Both exact and prefix lookup return explicit statuses rather than substituting an unrelated candidate:

`resolved`, `ambiguous`, `empty_catalogue`, `unknown_representation`, `incompatible_codebook`, `retired_codebook`, `invalid_address`, `unknown_address`, `unknown_prefix`, `retired_entry`, `no_eligible_candidates`, `no_candidates`.

Eligibility is always supplied by the caller (a set/collection of canonical ids or predicate). `None` means the caller imposes no eligibility filter; RELATE never invents permissions. Ineligible matches are removed before reranking and counted in `filtered_ineligible`.

### 7.3 Strategies

- `exact_lookup`: full address only; multiple active item ids at one address -> `ambiguous` with all eligible candidates.
- `prefix_lookup`: longest existing prefix trie node; accepts a short query prefix; filters active entries then caller eligibility. If the deepest matching node contains only retired entries, returns `retired_entry` rather than falling back to a shallower unrelated bucket.
- `codebook_aware_lookup`: Euclidean distance between query vector and decoded entry reconstructions (higher-first score is `-distance`), with k and eligibility. This is reconstruction-space retrieval, not cosine over code integers.
- `rerank_result`: reorders only already-eligible candidates; missing scores (``None``) skip a candidate and are counted; non-finite scores are errors. It can never add an ineligible or new candidate.
- `cosine_reranker` and `relation_reranker`: injected higher-is-better scorers using caller-supplied canonical embeddings for prefix-candidate reranking. `relation_reranker` reuses `RelationProjection` and Chebyshev distance.
- `prefix_then_rerank`: convenience composition of prefix generation + injected reranking.

There is no embedding store or database in the package. Callers own embeddings, eligibility and any authority policy.

## 8. Lifecycle and migration model

- Codebook versions are immutable fitted artifacts. New data can be encoded without refitting. A new fit produces a new representation id; old namespaces/artifacts continue to resolve independently.
- Renaming or bumping `codebook_version` changes representation identity even if centroid arrays are identical.
- Migration/aliasing of canonical items is an explicit catalogue operation: build a new namespace and map canonical ids; old addresses remain in old namespaces. Canonical item ids do not change when addresses change.
- Stale or retired namespaces/entries are distinguishable outcomes, never silently treated as active. Corrupt/tampered artifacts fail import.
- Historical retrieval reproduces from its original codebook + catalogue artifacts; no historical compatibility is assumed across codebook rebuilds.

## 9. Security, authority and non-goals

- Canonical item ids, catalogue membership and eligibility remain external/caller-owned; RELATE does not grant access or execution permission.
- Worker compatibility rankings remain separate; semantic candidate discovery would be an optional upstream stage at most.
- No operational database, secrets, network/model calls or automatic model routing are introduced.
- Non-goals for this stage: neural generative retrieval, LLM vocabulary expansion, constrained LLM decoding, production ANN indexing, Worker tool activation, schema changes to existing `relate*` tools.
