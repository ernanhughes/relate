# RELATE-SID-02 — Worker Integration Decision

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Decision:** leave `packages/opencode-relate` unchanged. Do not add semantic tools, provider loading, model-routing changes or gateway changes in SID-02.

## 1. Why

The real-data evidence does not meet the protocol's adoption bar for a Worker capability:

- On the independent SciFact test split (300 queries, 5,183 documents), pre-registered semantic-ID retrieval/adaptive variants had nDCG@10 between 0.039 and 0.064, versus 0.645 for dense cosine, 0.665 for BM25 and 0.712 for lexical+dense hybrid.
- Reranking semantic candidates with cosine improved results (best adaptive prefix rerank 0.491 nDCG@10 at 16.1% pool) but remained below exhaustive dense/lexical baselines and did not establish a practical quality/cost advantage.
- Relation-conditioned SIDs improved over general SIDs on seen-repository validation code functions, but did not generalize to the held-out `writer` repository (RP adaptive-f5 nDCG@10 0.0555 vs dense cosine 0.0572; validation 0.2612 vs cosine 0.1462). Continuous RELATE also dropped to 0.0564 on the held-out repository, so the projection itself did not transfer.
- Cold-start semantic retrieval was deterministic inductively but far below dense retrieval (best semantic nDCG@10 0.527–0.494 vs dense 0.913 on the 102-doc SciFact cold subset).
- Seed/refit address instability (exact-address match ~0–0.8%; full-code ARI ~0.15–0.24) requires versioned migration; raw addresses are not persistent keys.
- No independently adjudicated real-trace action dataset was available for Stage J. Worker contains raw agent session logs (46 JSONL files) and an illustrative replay example, but no frozen state→candidate→outcome adjudication. The authored 12-case action battery is regression-only.

Adding candidate-discovery tooling to Worker without evidence would add operational surface and risk confusing semantic proximity with compatibility, evidence or permission. Worker laws require compatibility evidence and external authority to remain separate.

## 2. Preserved boundaries and verification

Worker was not modified:

- canonical `/v1/work`, HTTP/JSON contracts, executor selection and model routing untouched;
- tools remain `relate`, `relate_many`, `relate_rank`, `relate_health` with unchanged schemas;
- no Python checkout, embedding model, vector store or network inference dependency added;
- no permission/acceptance fields added;
- no model calls, spending or provider changes.

Focused Worker checks must still pass after SID-02 (`bun run typecheck`, `bun run test`, `bun run load-check`); see `RELATE-SID-02-RESULTS.md` for actual outputs.

## 3. Real agent compatibility evidence (Stage J)

Inventory result:

- Protocol/schema: `packages/opencode-relate/experiments/trace-extraction-protocol.md`, `replay-schema.json`.
- Available: 46 raw Pi/OpenCode session logs under `C:\Projects\worker\data\acpx\pi\sessions\` (~5.3 MB), `replay-example.json` (illustrative single example), frozen 12-case authored action battery.
- Unavailable: sanitized, independently adjudicated `relate-action-trace-v0.1` records with candidate-level outcome evidence (`selected`, `exec_succeeded`, `reduced_problem`, `enabled_later_step`, `created_new_failure`, `appropriateness`, rationale, source/provenance).

Raw logs do not contain downstream candidate adjudication and were not exported or relabelled. Existing scorer outputs were not shown to any adjudicator. Stage J is therefore **BLOCKED by missing independent adjudication**, not by a code failure. No claim is made about semantic candidate discovery improving agent compatibility.

## 4. What would be required before any integration

1. A real-trace v0.2 dataset built under the existing protocol, with independent adjudication and explicit UNKNOWN/ambiguous cases.
2. A frozen evaluation showing an eligible-candidate coverage/quality benefit from candidate discovery without worsening confident-wrong rate, abstention or authority boundaries.
3. A versioned portable artifact contract with representation/codebook/catalogue identifiers, retrieval strategy, eligibility supplied by the caller, source/qualification references and limitations.
4. Cross-language conformance tests for malformed/stale/incompatible artifacts, collisions, eligibility and UNKNOWN; no inference by default; no mandatory adjacent RELATE checkout.
5. Separate engineering review and explicit owner approval for any plugin activation.

The RELATE-exported `SemanticCatalogue.to_dict()` JSON and `SemanticRetrievalResult.to_dict()` shape remain available for a future minimal reader, but no Worker reader or tool is enabled in SID-02.
