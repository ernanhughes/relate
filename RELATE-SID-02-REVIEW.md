# RELATE-SID-02 — Independent Review and Disposition

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Review type:** separate fresh-context reviewer session (`ses_d6bc0ab0bffeNA3zMyptFMQ7tD`), read-only audit, 2026-12-20. This is an independent agent review process, not an external human or third-party audit. It did not modify files.
**Primary recommendation:** **Close with a negative scientific result.**
**Generative retrieval decision:** **Not justified now — do not proceed under the current protocol.**

## 1. Review outcome

The reviewer audited dataset provenance, label independence, split integrity, codebook fitting, metric implementation, paired bootstrap, adaptive/reconstruction strategies, relation-conditioned validation-vs-test transfer, cold start, lifecycle, timing and Worker boundary. It independently reproduced point estimates and paired CIs for RELATE and code test artifacts and re-fit cached seed-0 codebooks, finding identical `codebook_id`/centroids.

It concluded:

- No data-leakage or codebook-fit defect invalidates the negative result; H1/H3/H4 fail and H2 is not practically met.
- Relation-projected SIDs improved only on seen-repository validation and collapsed on the held-out writer repository; continuous RELATE also failed transfer there.
- Cold-start inductive mechanics work but semantic retrieval quality is far below dense retrieval.
- Raw addresses are unstable across seeds/rebuilds (exact match <1%; ARI low); versioned migration is required.
- Stage J has no independently adjudicated real-trace dataset; Worker remains unchanged and no integration is justified.
- Codebooks are too coarse/collision-heavy and candidate recall too low for a meaningful generative-prediction experiment; a future generative attempt needs a new protocol with a stronger encoder/codebooks and demonstrated candidate-recall headroom.

## 2. Findings and dispositions

### Critical

| Finding | Disposition |
| --- | --- |
| C1. No qualified retrieval application; H1/H3/H4 fail on real data (genuine negative result, no leakage defect). | **Accepted.** Final verdict set to negative result; Worker not integrated; feature verdicts recorded in `RELATE-SID-02-RESULTS.md`. |
| C2. Stage I generative gate not met; do not proceed under protocol. | **Accepted.** No generative models trained; generative section records not executed/not justified. |

### High

| Finding | Disposition |
| --- | --- |
| H1. H2 evidence text was factually wrong (only f5 met 50%; actually f10/f20 recon-expand also meet/approach criteria, with f20 over +15 pp cost). | **Fixed.** RESULTS now reports f5/f10/f20 recovery and pool deltas and keeps the practical conclusion (full-scan cost, no nDCG gain). |
| H2. H1 blanket claim was false for near-chance code cohort; several methods numerically within −0.01 of dense cosine. | **Fixed.** H1 decision and final answers now distinguish SciFact/RELATE failure from near-floor single-repo code non-inferiority, which is not practical qualification. |
| H3. H3 validation/test numbers were misattributed (f5 vs prefix d1). | **Fixed.** Matched f5 (+0.1432 validation; +0.0113 test [0.0006, 0.0225]) and prefix d1 (+0.1406 validation; +0.0080 test [−0.0028, 0.0190]) separated; artifact comparisons added and results regenerated. |
| H4. Cold-start "best semantic 0.527" ignored cosine-reranked 0.6236. | **Fixed.** Text now says semantic-only best 0.5272; best with cosine rerank 0.6236, still far below dense 0.9133 and H4 margin. |
| H5. Capacity wording was wrong: candidate recall at fixed depths decreases as buckets shrink; collisions fall and reconstruction nDCG improves modestly. | **Fixed.** Capacity narrative replaced; collision reduction (26.1% vs 91.1%) and reconstruction nDCG (0.136 vs 0.069) stated accurately. |
| H6. Timing claims single-run/load-sensitive; no memory/artifact bytes; semantic methods slower than cosine. | **Partly fixed/accepted as limitation.** RESULTS qualifies timing as single-run illustrative, cites observed rerun variation, notes embedding dominates and recon-expand full scan; no latency-savings claim. Memory/artifact-byte reporting remains a documented limitation. |
| H7. Missing pre-registered methods/metrics, key_summary omissions, nonexistent method names. | **Partly fixed.** Added longest-prefix methods, recon-top-100%, H-vs-R and RP-vs-R paired comparisons; `key_summary.json` now includes all methods and extra metrics; removed nonexistent f10 relation-rerank references from summary selection. Still not computed: hard-negative ordering, explicit ambiguity/no-eligible rates, RP neighbor/multi-codebook variants, specified multi-depth (identical to shallower prefix; replaced by top-2-prefix), per-query arrays. Documented as protocol deviations/limitations. |
| H8. Relation projection diagnostic R² was wrong (reviewer reproduced an invalid comparison of scaled predictions against raw AST labels). | **Corrected beyond review.** Proper comparison against robust-scaled targets yields positive R² validation 0.130/0.440/0.426 and test 0.179/0.278/0.222; top-10 AST overlap still collapses 0.269→0.057 and continuous RELATE nDCG 0.2868→0.0564. Diagnostic saved in `lifecycle.json` (`relation_transfer_diagnostic`) and RESULTS corrected. |

### Medium

| Finding | Disposition |
| --- | --- |
| M1. H5/seed interpretation overstated; ARI range mixed H/R, H-vs-R reverses across validation/test. | **Fixed.** RESULTS now reports H 0.225–0.240, R 0.155–0.186, relation change 0.059, H-better-on-validation and R-better-on-test reversal, and no stable winner. |
| M2. Code AST labels are tie-heavy and from RELATE's own extractor; one held-out repository; near-chance baselines. | **Accepted and documented.** Added tie statistics (206 unique triples, mean 16.4 boundary ties, 3.5 zero-distance peers on test), label-source limitation, and single-repo caution to RESULTS. |
| M3. Lifecycle relation-projection diagnostic used test split and inconsistent projected-query normalization; not directly comparable. | **Fixed/labelled.** Normalization pathway corrected for the diagnostic and marked as post-test exploratory stability check, not directly comparable to main RP tie-breaking nDCG. |
| M4. Query-level bootstrap ignores template/entity/document clustering; many methods without multiplicity; single-method CIs use 2,000 resamples; per-query arrays unavailable. | **Accepted as limitations.** Paired comparisons use 10,000 resamples; per-method CI resample count and clustering/multiplicity caveats documented; per-query arrays not saved. |
| M5. Code reduction denominator used total catalogue instead of catalogue-other-items; code fractions/reduction biased ~0.25 pp. | **Fixed.** `eval_retrieval.py` now computes fraction/reduction against mean eligible catalogue-other-items; results regenerated. |

### Low

| Finding | Disposition |
| --- | --- |
| L1. Duplicate test assertion; tests only ranges/presence. | **Fixed duplicate; expanded assertions** for longest-prefix, recon-top-100%, lifecycle diagnostics and manifests. Tests do not fully re-verify all hashes; documented limitation. |
| L2. Provenance hygiene: SciFact license metadata not archived, code repo commits not pinned in manifest, evaluation does not verify embedding/codebook hashes on load, cold-start codebook identity differs only by name, timing computed adaptive method twice. | **Partly fixed.** Added `scifact_license.json` and `code_ast_sources.json` provenance records; timing script cleaned; model/text/array hashes and manifests are recorded and reviewed. Evaluation-load hash verification and cold-identity naming remain documented limitations. |

## 3. Claims corrected compared with the interim draft

The reviewer required removal/correction of the following claims; all are corrected in `RELATE-SID-02-RESULTS.md`:

1. H2 recovery values (f5/f10/f20) and cost tradeoff.
2. Capacity-diagnostic direction (collisions/reconstruction improve; fixed-depth candidate recall falls).
3. H1 code-cohort near-floor non-inferiority qualification.
4. H3 matched validation/test comparisons.
5. Cold-start semantic-only vs cosine-reranked values.
6. H5/seed ARI ranges and H-vs-R reversal.
7. Relation projection R² (correct robust-scaled comparison; ordering still fails transfer).
8. Timing claims (single-run, illustrative, full-scan overhead).
9. Code validation qualification limits (seen-repo, tie-heavy, self-extractor labels, single repository).
10. Removed all placeholder text; review record now exists.

## 4. Reviewer recommendation and programme decision

**Recommendation adopted:** close the SID-02 scientific programme with a **negative result** for general semantic-ID retrieval, adaptive/prefix candidate generation, relation-conditioned SIDs and cold-start retrieval under the tested MiniLM/general-English-encoder protocol. Retain the implementation (contracts, deterministic codebooks, catalogue/lifecycle mechanics) only as **non-qualified experimental code**. Do not proceed to generative retrieval under the current protocol; do not integrate into Worker; Stage J remains blocked by lack of independently adjudicated real traces.

This review does not establish behavior for code-specialized or larger encoders, larger/better-aligned codebooks, or other relation domains. Those require a new pre-registered protocol.
