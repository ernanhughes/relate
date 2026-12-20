# RELATE-SID-01 — Worker / OpenCode Integration Decision

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Decision:** no Worker runtime or plugin change at this stage. The capability is implemented and tested only in RELATE as an experimental representation/retrieval layer.

## 1. Why no integration now

The programme gates make integration conditional on demonstrated value:

- G7 (a practically useful measured retrieval advantage or acceptable efficiency/quality tradeoff on real data) is **not met**: the only executed benchmark is a synthetic fixture, and it shows a candidate-reduction/candidate-recall tradeoff rather than a real-embedding result.
- G10 (real agent compatibility evaluation with independent adjudication) is **not met**: no real-trace v0.2 adjudicated corpus or independent evaluation is present.
- G12 (independent review) is **not met**.

Integrating an unqualified candidate-discovery capability into `opencode-relate` would add operational surface without evidence and could create the false impression that semantic proximity is a directional relationship observation or compatibility verdict. It could also add runtime/configuration risk to a package that is intentionally inference-free and dependency-light.

## 2. Preserved Worker boundaries

The Worker workspace and `packages/opencode-relate` were inspected but not modified. Current contracts remain:

- Tools: `relate`, `relate_many`, `relate_rank`, `relate_health` with unchanged schemas.
- Deterministic cue classifier (six labels including `UNKNOWN`), directional pair observation, compatibility ranking with explicit `observed`/`ambiguous`/`unknown` statuses.
- No `permission_to_execute`, no `authorized`/`should_execute`, no automatic acceptance.
- Runtime dependency only on `@opencode/plugin`; no Python checkout, embedding model, vector database or network inference is required.
- Worker model routing and policy files were not touched; no model was called.

## 3. Integration options evaluated

| Option | Fit | Decision |
| --- | --- | --- |
| 1. Load a portable semantic catalogue artifact in a minimal TS reader/resolver | Matches JSON canonical artifacts and keeps Worker inference-free | **Preferred future path if G7/G10 pass**; not implemented now |
| 2. Consume precomputed Semantic IDs and retrieval signals offline | Good for research evaluation and replay; no runtime dependency | **Acceptable for future offline evaluation**; no runtime integration required |
| 3. Explicitly configured RELATE provider over versioned HTTP/JSON | Fits Worker's canonical HTTP/JSON interoperability and explicit executor/provider discipline if dynamic codebooks/projections are needed | **Conditional future option**; only explicit configuration, no silent fallback or automatic inference |
| 4. Bounded Python subprocess adapter | Adds mandatory adjacent checkout / interpreter lifecycle, security and cross-platform failure modes | **Rejected as default**; only revisit with a separately justified bounded operational requirement |

No option was enabled. An adjacent Python checkout is not a runtime dependency of Worker.

## 4. Portable artifact contract already available for a future reader

RELATE now exports deterministic canonical JSON via `SemanticCatalogue.to_dict()` (`schema: "relate.semantic-catalogue.v1"`). Key fields:

```text
schema, catalogue_id, metadata
namespaces[]:
  representation:
    representation_id, source_space_hash, profile{...},
    codebook_id, codebook_version, training_corpus_fingerprint,
    relation_name, relation_projection_hash, calibration_ref, preservation_ref
  catalogue_version, status, metadata
  entries[]: item_id, address{representation_id, codebook_id, codebook_version, codes}, state, metadata
```

`SemanticRetrievalResult.to_dict()` is the candidate result envelope. If a future TS reader is added, it must carry at least: representation id, codebook id/version, catalogue id/version, retrieval strategy, candidate canonical ids, matched-prefix/candidate-pool facts where available, caller eligibility scope, source/qualification references and known limitations. It must not emit compatibility truth, acceptance or execution permission.

Required future conformance cases before any Worker activation:

- existing four tools unchanged; semantic capability absent/disabled unless explicitly configured;
- missing, corrupt, unknown-codebook, retired, incompatible and ineligible artifacts fail closed;
- same integer codes across incompatible codebooks never match;
- ambiguity/collisions return multiple candidate ids explicitly, never a silent substitution;
- no inference or model-routing change from enabling/loading a catalogue;
- provider timeout/failure handling if an explicit provider is ever introduced;
- no mutation of `worker.models.yaml` or Worker default policy.

## 5. Conditional future plugin surface (not added)

Only if gates pass would optional experimental tools be considered, e.g. `relate_semantic_search` (catalogue candidate discovery) and `relate_semantic_health` (artifact/readiness, no inference). Discovery would remain separate from `relate_rank`; a candidate omitted by a retrieval stage cannot be ranked, and that failure mode must be measured. No tool names or schemas are added in this stage.
