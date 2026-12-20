# RELATE-SID-02 — Real Data Qualification, Adaptive Retrieval and Conditional Generative Retrieval

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Date:** 2026-12-20
**Overall research verdict:** **NEGATIVE RESULT**

## 1. Decision summary

| Component | Verdict | Basis |
| --- | --- | --- |
| Discrete representations (contracts/encoders/catalogue/lifecycle mechanics) | **EXPERIMENTAL ONLY** | Identity, codebooks, catalogue and deterministic encoding work and are tested; real retrieval quality is not competitive. Retain as non-qualified experimental code. |
| General semantic retrieval | **NEGATIVE RESULT** | SciFact test nDCG@10 0.039–0.064 vs dense 0.645, BM25 0.665, hybrid 0.712; RELATE diagnostic 0.33–0.52 vs dense 0.876. |
| Relation-conditioned retrieval | **NEGATIVE RESULT (held-out)** | Seen-repository code validation improved (RP adaptive f5 0.2612 vs general R 0.1180, +0.1432 [0.0947, 0.1915]; continuous RELATE 0.2868), but held-out `writer` repo showed RP adaptive f5 0.0555 vs general R 0.0441 (+0.0113 [0.0006, 0.0225], below the pre-registered +0.02 practical threshold) and dense cosine 0.0572; continuous RELATE also 0.0564. |
| Cold-start retrieval | **NEGATIVE RESULT** | Inductive encoding deterministic, but semantic-only cold nDCG@10 ≤0.5272 vs dense 0.9133; cosine reranking of semantic candidates reaches 0.6236, still far below dense. |
| Adaptive/prefix candidate recovery | **MIXED / no practical gain** | Several reconstruction-expansion variants recover ≥50% of depth-2 candidate-recall loss (H f5 50.6%, H f10 66.9%, R f10 68.0% on SciFact test), but only via a full decoded-catalogue scan, and final nDCG stays ~0.04–0.06 without rerank/below dense with rerank; f20 exceeds the +15 pp cost limit. |
| Generative retrieval | **NOT JUSTIFIED / NOT EXECUTED** | Independent reviewer recommended against Stage I under the frozen protocol: codebooks are coarse/collision-heavy, candidate-recall headroom is poor, relation/cold-start transfer fails, and predicting unstable addresses cannot establish retrieval value. No generative model was trained. |
| Agent compatibility | **BLOCKED** | No independently adjudicated real-trace dataset; only raw sessions and authored 12-case battery. |
| Worker integration | **NOT EXECUTED (not qualified)** | No capability evidence supporting integration; Worker unchanged. |
| Production readiness | **NOT READY** | Experimental-only implementation; no production deployment claim. |

Real-data experiments were executed with local pretrained MiniLM embeddings on three cohorts: the RELATE diagnostic corpus, the independent BEIR SciFact retrieval benchmark, and real Python functions with objective AST relationship labels. Discrete semantic addressing did **not** demonstrate practical retrieval value over strong conventional baselines on any real held-out cohort. On SciFact test, dense cosine reached nDCG@10 0.645, BM25 0.665 and lexical+dense hybrid 0.712, while semantic-ID methods reached 0.039–0.064; cosine reranking of semantic candidates improved to at most 0.491 at a 16.1% pool but remained below exhaustive dense/lexical baselines. Adaptive/reconstruction expansion recovered candidate recall only partially and at disproportionate cost; hybrid union matched dense only by explicitly including dense top candidates.

Relation-conditioned codebooks produced a large gain on validation code functions from seen repositories (+0.143 nDCG for RP adaptive f5 vs general R), but this did not generalize to an unseen repository (+0.011 [0.0006, 0.0225] for adaptive f5; prefix d1 +0.008 [−0.0028, 0.0190]); both are below the +0.02 practical threshold. The relation projection still predicted AST coordinates moderately on the held-out repository (scaled R² 0.179/0.278/0.222, all positive), but its top-10 AST neighbour overlap collapsed from 0.269 (validation) to 0.057 (test), and continuous RELATE nDCG fell from 0.2868 to 0.0564. Cold-start items encoded inductively without refit, but semantic cold-start retrieval was far below dense. Addresses were not stable across seeds/rebuilds (full-code ARI 0.14–0.24), confirming the need for versioned migration. All results are conditional on one small general English encoder (MiniLM, 256-token truncation). Worker integration is not recommended; Stage J real-trace evaluation is blocked by missing adjudicated labels. Independent review recommended closing with a negative scientific result.

## 2. Real embeddings actually used

- Local model: `sentence-transformers/all-MiniLM-L6-v2`, snapshot `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, 384-d float32, L2-normalized, max sequence length 256, CPU (`torch 2.7.1+cpu`), no query/document prefixes.
- No model was downloaded; no external inference or paid service was used. No fake/deterministic embeddings were used for evidence.
- Model file hashes, source-text fingerprints, per-cohort keys and timings are in `evidence/sid02/embeddings_manifest.json`; raw NPZ caches stay under ignored `.writer/sid02/embeddings/`.
- Total encoding time was 921.6 s (~15.4 min) for 8,621 texts (RELATE 1,173 items + 150 queries; SciFact 5,183 docs + 1,109 queries; code 1,006 functions), within the 45-minute protocol budget. Peak RSS stayed below 855 MB. See `RELATE-SID-02-DATA-INVENTORY.md`.

Protocol was frozen in `RELATE-SID-02-PROTOCOL.md` before any real-embedding evaluation. Dataset counts and split fields were inspected to define the protocol; no real retrieval result was observed before freezing. Validation was run before test; configuration was pre-declared, not selected on test. Test was re-executed only to correct a reporting bug in the paired-bootstrap implementation (point estimates unchanged; the erroneous CIs from an intermediate analysis were discarded and are not used).

## 3. Cohorts and held-out results

### 3.1 SciFact (independent real-world retrieval)

Cohort: BEIR SciFact (license CC-BY-SA-4.0), 5,183 documents, official test split **300 queries / 339 positive qrels**; main catalogue all 5,183 docs. Codebooks fit on 4,516 documents with no positive qrel in either train or test; all 667 judged documents are outside codebook fitting. Validation used the 809 train queries.

| Method | nDCG@10 | Recall@10 | Candidate recall@10 | Mean pool | Pool fraction | Fallback rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0.0010 | 0.0033 | 1.0000 | 5183.0 | 1.000 | 0.00 |
| Dense cosine (full) | 0.6451 | 0.7833 | 1.0000 | 5183.0 | 1.000 | 0.00 |
| PCA-64 cosine | 0.5402 | 0.6982 | 1.0000 | 5183.0 | 1.000 | 0.00 |
| BM25 | 0.6646 | 0.7849 | 1.0000 | 5183.0 | 1.000 | 0.00 |
| Lexical+dense hybrid | **0.7124** | **0.8367** | 1.0000 | 5183.0 | 1.000 | 0.00 |
| H exact address | 0.0391 | 0.1034 | 0.2809 | 35.8 | 0.007 | 0.00 |
| H prefix depth 1 | 0.0400 | 0.1026 | 0.6957 | 875.4 | 0.169 | 0.00 |
| H prefix depth 2 | 0.0391 | 0.1034 | 0.4560 | 166.0 | 0.032 | 0.00 |
| H adaptive t5% | 0.0400 | 0.1026 | 0.6857 | 832.1 | 0.161 | 1.00 |
| H recon-expand t5% | 0.0410 | 0.1059 | 0.7310 | 260.0 | 0.050 | 1.00 |
| H prefix d2 + cosine rerank | 0.3369 | 0.3987 | 0.4560 | 166.0 | 0.032 | 0.00 |
| H adaptive t5% + cosine rerank | 0.4905 | 0.5803 | 0.6857 | 832.1 | 0.161 | 1.00 |
| H hybrid union (d2 + cosine top 10%) | 0.6451 | 0.7833 | 0.9900 | 595.3 | 0.115 | 1.00 |
| R exact address | 0.0609 | 0.1231 | 0.1731 | 17.8 | 0.003 | 0.00 |
| R prefix depth 1 | 0.0639 | 0.1397 | 0.6403 | 673.8 | 0.130 | 0.00 |
| R prefix depth 2 | 0.0641 | 0.1331 | 0.3520 | 102.4 | 0.020 | 0.00 |
| R adaptive t5% | 0.0639 | 0.1397 | 0.6387 | 662.4 | 0.128 | 1.00 |
| R recon-expand t5% | 0.0631 | 0.1381 | 0.6618 | 260.0 | 0.050 | 1.00 |
| R prefix d2 + cosine rerank | 0.2923 | 0.3387 | 0.3520 | 102.4 | 0.020 | 0.00 |
| R adaptive t5% + cosine rerank | 0.4661 | 0.5583 | 0.6387 | 662.4 | 0.128 | 1.00 |
| R hybrid union (d2 + cosine top 10%) | 0.6451 | 0.7833 | 0.9900 | 562.1 | 0.108 | 1.00 |

Paired query bootstrap (10,000 resamples, seed 20261220, 95% percentile intervals):

- H prefix d2 vs dense cosine nDCG@10: **−0.6060 [−0.6507, −0.5587]**.
- R prefix d2 vs dense cosine: **−0.5810 [−0.6268, −0.5325]**.
- H adaptive t5% vs H prefix d2: nDCG@10 +0.0010 [−0.0041, +0.0067]; candidate recall **+0.230 [+0.183, +0.278]** at pool fraction 16.1% vs 3.2%.
- H recon-expand t5% vs H prefix d2: nDCG +0.0019 [−0.0057, +0.0097]; candidate recall **+0.275 [+0.219, +0.331]** at pool 5.0% vs 3.2%.
- H prefix d2 + cosine rerank vs H prefix d2: nDCG +0.2978 [+0.2523, +0.3444], still **−0.3082 [−0.3587, −0.2562]** vs full cosine.
- R adaptive t5% + cosine rerank vs dense cosine: 0.4661 vs 0.6451.

The hybrid union equals full dense nDCG only because its final ranking is cosine over a pool that already contains cosine's top 10%; it does not show semantic IDs are competitive, and cosine top-10% candidate selection still requires scoring the catalogue unless a separate ANN index exists.

**SciFact result: discrete semantic addressing is not practically useful for this task under the tested encoders.** Semantic candidate generators are far below conventional dense/lexical baselines, even at larger candidate pools. Adaptive expansion recovers candidate recall by enlarging/falling back to conventional scoring but does not produce competitive final ranking.

### 3.2 RELATE diagnostic corpus

Cohort: published entity split; codebooks fit on 712 train items; held-out test catalogue 258 test items, **78 test-target queries**. Corpus is template-generated diagnostic data.

| Method | nDCG@10 | Recall@10 | Candidate recall@10 | Mean pool | Pool fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense cosine | **0.8762** | 0.9950 | 1.0000 | 258.0 | 1.000 |
| PCA-64 cosine | 0.8464 | 0.9657 | 1.0000 | 258.0 | 1.000 |
| BM25 | 0.6815 | 0.8384 | 1.0000 | 258.0 | 1.000 |
| Lexical+dense hybrid | 0.8413 | **1.0000** | 1.0000 | 258.0 | 1.000 |
| H prefix depth 2 | 0.4072 | 0.5934 | 0.7639 | 17.6 | 0.068 |
| H adaptive t10% | 0.3467 | 0.5130 | 0.8407 | 48.5 | 0.188 |
| H prefix d2 + cosine rerank | 0.7050 | 0.7639 | 0.7639 | 17.6 | 0.068 |
| H adaptive t5% + cosine rerank | 0.7162 | 0.7828 | 0.7828 | 30.3 | 0.117 |
| R prefix depth 1 | 0.5003 | 0.7123 | 0.9211 | 39.5 | 0.153 |
| R prefix depth 2 | 0.4392 | 0.6071 | 0.6505 | 12.5 | 0.048 |
| R adaptive t5% | 0.4867 | 0.6792 | 0.8199 | 25.1 | 0.097 |
| R recon-expand t5% | 0.5178 | 0.7305 | 0.8020 | 13.0 | 0.050 |
| R adaptive t5% + cosine rerank | 0.7473 | 0.8199 | 0.8199 | 25.1 | 0.097 |
| R recon top-10% | 0.5178 | 0.7305 | 0.8991 | 26.0 | 0.101 |

RELATE diagnostic test corroborates the SciFact direction: semantic-only variants are well below dense cosine; cosine reranking narrows but does not close the gap except when the cosine candidates themselves are unioned into the pool.

### 3.3 Real code structural relationships (unseen repository)

Corpus: 1,006 real top-level Python functions from `relate` (206), `ai` (400), `writer` (400); deduplicated normalized sources; 520 train + 86 validation from `relate`/`ai`; **400 writer test functions** from an unseen repository. Objective labels from RELATE's AST extractor (cyclomatic complexity, max nesting depth, distinct call-site count); task = retrieve the 10 nearest other functions by robust-scaled Chebyshev AST distance.

| Arm / method | Validation nDCG@10 | Test nDCG@10 | Test Recall@10 | Test candidate recall@10 | Test mean pool / fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| A native cosine | 0.1462 | 0.0572 | 0.0505 | 1.0000 | 399.0 / 0.998 |
| B general H prefix d2 | 0.0720 | 0.0481 | 0.0420 | 0.1400 | 42.0 / 0.105 |
| B general R prefix d2 | 0.0674 | 0.0366 | 0.0335 | 0.0685 | 19.5 / 0.049 |
| B general R adaptive t5% | 0.1180 | 0.0441 | 0.0418 | 0.1353 | 44.1 / 0.110 |
| C continuous RELATE | **0.2868** | 0.0564 | 0.0535 | 1.0000 | 399.0 / 0.998 |
| D relation-projected R prefix d1 | 0.2629 | 0.0542 | 0.0525 | 0.2812 | 71.4 / 0.178 |
| D relation-projected R adaptive t5% | 0.2612 | 0.0555 | 0.0537 | 0.2620 | 64.5 / 0.161 |
| D relation-projected R recon top-10% | 0.2622 | 0.0551 | 0.0530 | 0.1760 | 40.0 / 0.100 |
| E general R adaptive t5% + continuous RELATE rerank | — | see results JSON | — | — | — |

Matched relation-conditioned vs general SID comparisons (paired query bootstrap, 10,000 resamples):

- Validation, adaptive f5: RP 0.2612 vs general R 0.1180, diff **+0.1432 [0.0947, 0.1915]**.
- Held-out writer, adaptive f5: RP 0.0555 vs general R 0.0441, diff **+0.0113 [0.0006, 0.0225]**, below the pre-registered +0.02 practical threshold.
- Held-out writer, prefix depth 1: RP 0.0542 vs general R 0.0462, diff **+0.0080 [−0.0028, 0.0190]**.
- Held-out writer, reconstruction top-10%: RP 0.0551 vs general R 0.0477, diff **+0.0074 [−0.0034, 0.0184]**.
- Continuous RELATE validation 0.2868 → held-out test 0.0564 (dense cosine test 0.0572; difference **−0.0008 [−0.0124, +0.0107]**).

Diagnostic (`evidence/sid02/results/lifecycle.json` → `relation_transfer_diagnostic`): compared in the correct robust-scaled coordinate space, the relation projection had positive held-out R² of 0.179 (cyclomatic), 0.278 (max depth) and 0.222 (call sites), with validation R² 0.130/0.440/0.426. Thus moderate coordinate prediction transfers, but top-10 AST neighbour overlap drops from 0.269 (validation) to 0.057 (test). Relation *ordering* fails to transfer even though coarse coordinate regression survives. (An earlier diagnostic compared scaled projections against raw AST coordinates and produced misleading negative R²; that comparison was invalid and has been removed/replaced.)

Cohort limitations: writer test labels are tie-heavy (400 functions have 206 unique AST coordinate triples; mean 3.5 other items at zero distance; mean 16.4 items tied at the 10th-neighbour boundary, median 10, max 65), and labels come from RELATE's own AST extractor. Dense cosine itself is near chance on writer test (nDCG 0.0572 vs random 0.0233). Only one unseen repository was tested; repository-level generalization cannot be inferred.

**Relation result: no held-out evidence that relation-conditioned discrete encoding adds value over general SIDs or continuous RELATE.** Validation improvement did not generalize across repository; continuous RELATE remains the authoritative continuous relationship representation by protocol but has not demonstrated transfer to this unseen repository.

### 3.4 Cold-start

SciFact cold subset: 102 documents relevant only to test queries (never in train qrels or codebook fit), 104 test queries whose relevant docs are all in the subset; catalogue = those 102 docs.

| Method | nDCG@10 | Recall@10 | Candidate recall@10 | Mean pool |
| --- | ---: | ---: | ---: | ---: |
| Dense cosine | **0.9133** | **0.9808** | 1.0000 | 102.0 |
| Lexical+dense hybrid | 0.9111 | 0.9808 | 1.0000 | 102.0 |
| H adaptive t5% | 0.4261 | 0.6029 | 0.6606 | 14.25 |
| H recon-expand t5% | 0.4701 | 0.6452 | 0.6452 | 6.00 |
| R adaptive t5% | 0.4206 | 0.5394 | 0.5875 | 12.58 |
| R recon-expand t5% | 0.4935 | 0.6279 | 0.6279 | 6.00 |
| H/R hybrid union 10% (final cosine) | 0.9133 | 0.9808 | ~0.981 | ~12.2 |
| H/R recon top-10% | 0.4931 / 0.5272 | 0.7106 / 0.7077 | 0.7317 / 0.7125 | 11.0 |

Inductive encoding succeeded: 102 unseen docs encoded without refit in 0.0012 s, repeat deterministic, 77 unique addresses (24.5% collisions). Semantic-only cold retrieval was far below dense cosine: semantic-only best nDCG@10 0.5272 (`R_recon_top_10`); with cosine reranking the best was 0.6236 (`H_adaptive_f5_rerank_cosine`), still −0.2897 below dense 0.9133 and far outside the −0.02 H4 margin. Deep-prefix/exact methods had high empty-result rates (e.g. R exact coverage far below 100%). Code `writer` repository was also entirely unseen and showed the same failure. **Cold-start qualification is negative for retrieval quality despite successful inductive mechanics.**

### 3.5 Adaptive retrieval and candidate-recall degradation

Candidate-recall degradation is **not explained by one cause**:

1. **Address capacity/collisions:** pre-registered 3-token codebooks have 216 hierarchical leaves and 512 RQ combinations for 5,183 SciFact docs. Measured RQ: 459 unique addresses, 91.1% collision rate; H: 95.8%. Post-hoc validation-only capacity diagnostic shows increasing RQ capacity to 65,536 possible addresses reduces collisions to 26.1% (3,829 unique) and improves reconstruction nDCG modestly (depth-1 0.136 vs 0.069, still far below dense 0.660), while prefix candidate recall at fixed depths *decreases* because buckets shrink (16⁴ vs 8³: depth 1 0.520 vs 0.651; depth 2 0.219 vs 0.340; depth 3 0.093 vs 0.169). Capacity/collision is a contributor, but not the sole cause.
2. **Prefix bucket size / semantic alignment:** depth-1 buckets average 13–17% of the catalogue; depth-2 2–3%; depth-3 0.3–0.7%. Relevant items frequently fall outside deeper buckets. Prefix partitions are unsupervised embedding clusters and are only weakly aligned with relevance.
3. **Final ranking within buckets:** reconstruction ranking is poor even when relevant items are in the pool (H exact nDCG 0.039 with candidate recall 0.281). Continuous cosine reranking improves ordering but cannot recover relevant items missing from the candidate pool.
4. **Adaptive expansion behavior:** on SciFact test, H adaptive t5% expanded to depth-1 on every query (fallback 1.00), growing pool from 3.2% to 16.1% and recovering 42.2% of candidate-recall loss relative to depth-2; H recon-expand f5 recovered 50.6% at 5.0% pool (+1.8 pp, nDCG 0.039→0.041); H recon-expand f10 recovered 66.9% at 10.0% pool (+6.8 pp, nDCG 0.041); R recon-expand f10 recovered 68.0% at 10.0% pool (+8.0 pp, nDCG 0.064→0.063); f20 recovered 80–83% but cost +16.8–18.0 pp pool (over the +15 pp limit). All recon-expand variants require a full decoded-catalogue distance scan. Neighbour branches recovered 24.8–29.1% at 6.7–8.0% pool. Adaptive depth fallback on R recovered 44.2–44.5%; longest-prefix/exact methods recovered less (R longest-prefix −27.1%). Thus H2's numerical ≥50% recovery threshold is met by recon-expand f5/f10 (and partially R f10/f5/f20) on SciFact, but this recovery buys no final-quality gain and incurs full-scan cost.
5. **Reranking:** cosine reranking of semantic pools improved nDCG substantially (SciFact H 0.039→0.337 at depth 2; adaptive 0.040→0.491) but stayed below exhaustive dense cosine 0.645; hybrid union matched dense only by explicitly including dense cosine top-10% candidates. On code, continuous RELATE reranking improved H adaptive test 0.0490→0.0583 (vs dense 0.0572; difference +0.0012 [−0.0091, +0.0116]) and general R adaptive 0.0441→0.0512, but not enough to establish useful advantage.

Timing (SciFact test, 300 queries; local CPU) — retrieval stage given cached query embedding, p50/p95 ms:

| Method | p50 ms | p95 ms | Note |
| --- | ---: | ---: | --- |
| Dense cosine full | 0.463 | 1.915 | full 5,183×384 scoring |
| Dense cosine top 10% | 0.334 | 0.607 | still scans full catalogue |
| BM25 full | 3.123 | 4.262 | lexical scoring |
| PCA-64 full | 0.144 | 0.216 | reduced width |
| H prefix d2 | 0.609 | 0.922 | codebook encode + prefix lookup + bucket ranking |
| H adaptive t5% | 2.801 | 4.796 | expansion/fallback included |
| H recon-expand t5% | 10.392 | 16.633 | full decoded-catalogue distance scan |
| R recon-expand t5% | 9.643 | 13.333 | full decoded-catalogue distance scan |
| H prefix d2 + cosine rerank | 0.415 | 0.586 | candidate-pool cosine only |
| H hybrid union top 10% | 1.034 | 2.042 | includes full dense scoring |
| Shared query embedding (MiniLM, batch 1) | 28.078 | 41.132 | external shared stage, measured separately on 60 queries |

In this single, load-sensitive run, reconstruction-aware expansion's retrieval stage p50 is ~21–22× dense cosine's p50 (10.4/9.6 ms vs 0.463 ms) and it performs a full decoded-catalogue distance scan, eliminating any efficiency rationale. Query embedding cost (~28 ms p50, separate shared stage) dominates all retrieval-stage times on CPU for this small catalogue. Timings are single-run illustrations without repeats/warmup/interleaving; repeated runs during audit varied materially (e.g. cosine p50 0.332–0.463 ms; embedding p50 21.9–28.1 ms), so relative retrieval-stage differences at sub-millisecond scale are noisy, while the multi-millisecond full-scan cost is consistent with algorithmic work. No latency-savings claim is made.

### 3.6 Codebook lifecycle and stability

`evidence/sid02/results/lifecycle.json`:

- **Seed stability (SciFact validation, 5 seeds, full catalogue):** per-seed ranges vs seed 0: exact raw address match H 0.0–0.8%, R 0.0–0.5%; full-code ARI H 0.225–0.240, R 0.155–0.186; depth-1 prefix ARI 0.498–0.658. Retrieval validation nDCG (recon top-10) varied H 0.052–0.070 and R 0.041–0.075. Raw addresses are **not stable across refits/seeds**; partitions are only moderately stable at coarse prefix depth.
- **Catalogue growth (RQ seed 0, 100→5,183 docs):** unique addresses plateau at 459 (of 512), collision rate rises 0.200→0.911; depth-2 candidate-pool fraction stays ~2% while absolute pool grows. Any index needs address-version migration and collision handling.
- **Rebuild on 80% fit docs:** exact address match 0.04%, full ARI 0.143; validation nDCG 0.052. Rebuild changes addresses and needs a new versioned namespace.
- **Unseen items without refit:** 102 cold docs encoded deterministically in ~1.2 ms, repeat exact, 77 unique addresses; mechanics work, quality is the issue (above).
- **Relation projection change (code, full train vs 80% train; exploratory post-test diagnostic):** exact address match 0.0%, full ARI 0.059; test nDCG 0.0464 vs 0.0456 in the lifecycle diagnostic (not directly comparable to main RP nDCG due to a different tie-breaking normalization path; treated as exploratory stability only). Address migration required.
- **Catalogue operations:** build 2.97 ms for 121 entries (two namespaces); exact lookup returned `resolved` for active old/new versions, `retired_entry` for retired address, `unknown_representation` for absent codebook, and prefix lookup resolved; canonical item IDs remained unchanged.
- **Conclusion:** versioned coexistence and explicit migration are required; addresses cannot be treated as durable keys.

## 4. Protocol decision rules H1–H6

| Rule | Outcome | Evidence |
| --- | --- | --- |
| H1 efficiency/quality vs dense | **FAIL on SciFact/RELATE; not practical on code** | On SciFact test no semantic method at ≤50% pool comes within −0.01 nDCG/Recall of dense cosine (gaps 0.15–0.60 nDCG); same on RELATE diagnostic. On writer code test several methods are numerically within −0.01 of dense cosine (e.g. H adaptive f5 + cosine rerank −0.0044 [−0.0116, +0.0023]; RP adaptive f5 + relation rerank +0.0061 [−0.0027, +0.0147]) only because dense cosine itself is near chance (0.0572 vs random 0.0233) in a tie-heavy single-repo task; this is near-floor non-inferiority, not practical qualification. Hybrid union matches dense only by including dense top candidates and still requires full dense scoring. |
| H2 adaptive recall recovery | **Numerically met by recon-expand variants; not practically met** | SciFact test vs H/R depth-2 prefix: H recon-expand f5 50.6% recovery (+1.8 pp), H f10 66.9% (+6.8 pp), R f10 68.0% (+8.0 pp); f20 80–83% exceeds +15 pp cost limit. All require a full decoded-catalogue scan and yield no final-quality gain (nDCG ~0.04–0.06; with cosine rerank still ≤0.49 vs dense 0.645). Adaptive depth fallback recovers 42–45% at +11–13 pp; neighbor branches 25–29%. No strategy combines recall recovery with competitive final quality and net efficiency. |
| H3 relation-conditioned added value | **FAIL on held-out** | Matched RP vs general R adaptive f5: validation +0.1432 [0.0947, 0.1915], writer test +0.0113 [0.0006, 0.0225] (<+0.02); prefix d1 test +0.0080 [−0.0028, 0.0190]. Scaled R² on writer remains modestly positive (0.179/0.278/0.222), but top-10 AST overlap collapses 0.269→0.057 and continuous RELATE nDCG 0.2868→0.0564 (vs cosine 0.0572). Continuous RELATE remains the protocol fallback but failed transfer on this cohort. |
| H4 cold-start qualification | **FAIL** | Inductive encoding works deterministically, but semantic-only cold-start nDCG ≤0.5272 (best with cosine rerank 0.6236) vs dense cosine 0.9133 on SciFact cold subset; outside −0.02 margin; writer repo result also negative. |
| H5 encoding comparison | **NO STABLE WINNER** | RQ beat H on SciFact test (~0.022–0.025 nDCG; validation differences included zero) and on RELATE test (e.g. R adaptive f5 0.4867 vs H 0.3569; H was better on RELATE validation: H prefix d2 − R = +0.2095 [0.1186, 0.3000]); code differences mixed. Seed variation is comparable to or larger than H–R differences; both fail against conventional retrieval. |
| H6 lifecycle stability | **NOT MET for durable raw addresses; versioning required** | Exact raw address match across seeds/rebuilds 0–0.8%; full-code ARI H 0.225–0.240, R 0.155–0.186, rebuild 0.143, relation-projection change 0.059; depth-1 prefix ARI 0.50–0.66. Versioned coexistence/retirement mechanics pass. |

## 5. Generative retrieval (Stage I)

**Not executed; not justified under the frozen protocol.** The independent reviewer (Stage H) recommended against proceeding to generative retrieval because:

1. Stage I was conditional on the independent review recommendation after discrete/adaptive/relation/cold-start evidence; that evidence is negative and SID-01 G7 was not met.
2. The pre-registered codebooks are too coarse/lossy to support generative address prediction: 216 H leaves / 512 RQ addresses for 5,183 SciFact docs, collision rates 95.8% (H) and 91.1% (R), and reconstruction ranking far below dense.
3. Relation-conditioned codebooks failed held-out repository transfer and cold-start retrieval failed; code partitions are unstable across seeds/refits (exact match <1%, full ARI ~0.15–0.24).
4. Independent/autoregressive code classifiers would predict unstable, collision-heavy addresses whose candidate-recall ceiling is already below conventional baselines; a positive code-prediction result would not establish retrieval value.

No frequency/classifier/autoregressive/beam models were trained, no LLM/vocabulary expansion was attempted, and no model inference was performed. A future generative attempt requires a new pre-registered protocol with a stronger encoder and/or larger better-aligned codebooks, demonstrated candidate-recall headroom, and a fresh gate.

## 6. Worker real-trace evidence and integration

Stage J is blocked: raw Pi/OpenCode session JSONL files (46 files, ~5.3 MB) exist under `C:\Projects\worker\data\acpx\pi\sessions\`, but no independently adjudicated `relate-action-trace-v0.1` dataset with candidate-level outcome evidence exists. No raw sessions were exported or relabelled; no scorer output was shown to adjudicators. The existing 12-case action battery remains authored regression evidence only.

Stage K is therefore **not executed**. Worker remains unchanged, with existing tools/contracts and no Python/embedding dependency. See `RELATE-SID-02-INTEGRATION.md`.

## 7. Acceptance criteria A–L

| Criterion | Status | Evidence |
| --- | --- | --- |
| A real pretrained embedding model evaluated | **PASS** | local MiniLM snapshot, 8,621 texts, manifests |
| B RELATE diagnostic with real embeddings | **PASS** | 78 test queries, dense 0.876 vs semantic 0.33–0.52 |
| C independent real-world corpus | **PASS** | SciFact 5,183 docs / 300 test queries, official qrels |
| D relation-conditioned on real code relationships | **PASS (evaluation executed; negative held-out result)** | 1,006 real functions, 400 writer test; validation gain failed transfer |
| E candidate recall degradation investigated | **PASS** | adaptive/expansion, capacity, collision and ranking analyses |
| F recall/efficiency curves vs strong baselines | **PASS** | `budget_curves.json`, timing; BM25, dense, PCA, hybrid baselines |
| G cold-start/lifecycle experiments | **PASS** | SciFact cold subset, writer repo, seeds, growth, rebuild, retirement |
| H denominators/uncertainty/artifacts | **PASS** | n/query counts, 10k paired bootstrap, manifests, hashes, JSON artifacts |
| I existing tests/contracts intact | **PASS** | see verification below |
| J independent review | **PASS** | separate fresh-context reviewer session completed; report and dispositions in `RELATE-SID-02-REVIEW.md`; reviewer recommended closing with a negative result |
| K lightweight generative retrieval | **NOT EXECUTED — NOT JUSTIFIED** | independent reviewer recommended against Stage I; no model trained |
| L Worker integration only if qualified | **PASS (no integration; not qualified)** | Worker unchanged and checks pass |

## 8. Final decision — required questions

1. **Does discrete semantic addressing offer practical value over existing retrieval?** **No, not on the tested real cohorts.** Semantic-ID and adaptive methods were far below dense cosine, BM25 and lexical+dense hybrid on SciFact test and below dense cosine on the RELATE diagnostic test. Candidate reduction was achievable only by accepting large quality loss or by including conventional dense candidates, which removes the claimed semantic advantage.
2. **Can the candidate recall loss be reduced satisfactorily?** Not without losing the efficiency/quality case. On SciFact test relative to depth-2 prefix, reconstruction expansion recovers 50.6%/66.9%/80.1% of H recall loss at target 5%/10%/20% (pool +1.8/+6.8/+16.8 pp) and 47.8%/68.0%/83.2% for R (+3.0/+8.0/+18.0 pp); f20 exceeds the +15 pp protocol cost limit. H/R f5/f10 meet the numerical >=50% recovery criterion where applicable, but require a full decoded-catalogue scan (p50 ~9.6-10.4 ms vs dense 0.46 ms in one run), and final nDCG stays ~0.04-0.06 without rerank (<=0.49 with cosine rerank vs dense 0.645). Adaptive depth fallback recovers 42-45% at +11-13 pp; neighbour branches 25-29%; longest-prefix recovers negative. Recall can be bought back only by expensive expansion/fallback, not as a free semantic improvement.
3. **At what candidate-budget ranges is the approach useful?** No semantic budget range demonstrated practical usefulness on SciFact or RELATE diagnostic. At 5-50% candidate budgets, semantic-only methods remained 0.15-0.60 nDCG@10 below dense cosine on SciFact. Conventional top-B dense/PCA/BM25/hybrid curves are in `budget_curves.json`; hybrid union with dense top-10% matched dense nDCG at ~11-12% realized pool, but only by including dense top candidates and after full dense scoring. On the near-chance, tie-heavy writer code task some methods fall within -0.01 of dense cosine, which is near-floor non-inferiority, not a qualified application.
4. **Which discrete encoding method works best?** No stable winner. RQ beat H on SciFact test (e.g. adaptive t5% 0.0639 vs 0.0400; differences ~0.022-0.025 nDCG with CIs barely excluding 0) and RELATE test (adaptive t5% 0.4867 vs 0.3569), but H beat R on RELATE validation (H prefix d2 - R = +0.2095 [0.1186, 0.3000]); code differences were mixed and mostly non-significant. Seed variation was comparable to or larger than H-R differences, and both failed against conventional retrieval. Additional capacity reduced collisions (validation-only: 65,536 possible addresses -> 26.1% collision vs 91.1% for 512) and slightly improved reconstruction nDCG, but prefix candidate recall at fixed depth fell because buckets shrank; capacity is not a solution.
5. **Does relation-conditioned encoding offer additional value?** Only in the seen-repository validation setting, not on the held-out repository. Matched adaptive f5: validation RP 0.2612 vs general R 0.1180, **+0.1432 [0.0947, 0.1915]**; held-out writer test 0.0555 vs 0.0441, **+0.0113 [0.0006, 0.0225]**, below the pre-registered +0.02 threshold. Prefix d1 test +0.0080 [-0.0028, 0.0190]. Continuous RELATE at test 0.0564 vs dense cosine 0.0572 (difference -0.0008 [-0.0124, +0.0107]). The projection retained moderate coordinate predictability (scaled R2 0.179/0.278/0.222 on writer test), but top-10 AST neighbour overlap collapsed 0.269 -> 0.057. Relation-conditioned discrete encoding is not qualified; continuous RELATE remains the protocol fallback but is not transfer-qualified on writer.
6. **Does conventional RELATE reranking recover meaningful improvements?** It improves ordering inside semantic candidate pools but not enough to beat full conventional retrieval. On code test, RELATE reranking lifted H adaptive from 0.0490 to 0.0583 nDCG (vs cosine 0.0572; difference +0.0012 [-0.0091, +0.0116]) at a 12.7% pool, general R adaptive from 0.0441 to 0.0512, and RP adaptive f5 from 0.0555 to 0.0562; these are not practically significant held-out gains. On SciFact, cosine reranking of semantic pools improved nDCG to at best 0.491 (16.1% pool) vs full cosine 0.645. Conventional reranking is useful within a candidate pool but cannot recover omitted relevant items.
7. **Does semantic addressing work for previously unseen items?** Inductive encoding works mechanically: 102 unseen SciFact docs encoded without refit deterministically in ~1.2 ms (77 unique addresses, 24.5% collisions), and 400 writer functions encoded with codebooks fit on other repos. Retrieval quality does not qualify: semantic-only cold SciFact best nDCG 0.5272; best with cosine rerank 0.6236 vs dense 0.9133; unseen-repo code relation transfer failed.
8. **Are codebooks sufficiently stable for the proposed use case?** No for durable raw addresses: exact address match across 5 seeds was 0-0.8%, full-code ARI H 0.225-0.240 / R 0.155-0.186, and 80% rebuild exact match 0.04% (ARI 0.143); relation-projection change exact match 0.0% (ARI 0.059). Coarse depth-1 prefix ARI was 0.50-0.66 and retrieval nDCG varied (e.g. R 0.041-0.075 across seeds). Versioned coexistence, retirement and canonical-ID preservation work, but any deployment requires re-encoding/migration and cannot rely on address permanence.
9. **Does autoregressive prediction outperform independent multi-code prediction?** **Not tested — Stage I was not justified.** Independent review recommended against training generative models on the coarse/collision-heavy codebooks under the frozen protocol. This remains an open question for a future protocol with stronger representations, not a positive or negative result from SID-02.
10. **Does the approach provide a useful capability for agent compatibility ranking?** **Not established; Stage J is blocked.** No independently adjudicated real-trace dataset exists; raw Worker session logs were not converted into labels. The authored 12-case battery is regression-only. No claim is made about semantic candidate discovery improving compatibility ranking.
11. **Which features should be integrated into Worker?** **None in SID-02.** Keep Worker unchanged. Portable RELATE catalogue JSON and candidate result envelopes remain available for a future qualified integration, but no reader/tool/provider was enabled.
12. **Which approaches should remain experimental or be rejected?** Reject as qualified retrieval: general discrete SIDs, adaptive prefix lookup, reconstruction expansion, relation-projected SIDs and hybrid semantic union as a substitute for dense/lexical retrieval. Retain only as experimental: codebook/identity/catalogue/lifecycle mechanics and the capacity diagnostic. Retain authoritative: continuous RELATE relation geometry where domain-valid (not yet transfer-qualified on writer), BM25/dense/hybrid retrieval for SciFact, and external Worker semantics/authority. No generative models were trained; no LLM/vocabulary/Worker integration was attempted.

## 9. Verification and reproducibility

Commands:

```powershell
Set-Location C:\Projects\relate
python benchmarks\semantic-ids\sid02\prepare_cohorts.py
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python benchmarks\semantic-ids\sid02\build_embeddings.py --cohort all
python benchmarks\semantic-ids\sid02\eval_retrieval.py --cohort all --split validation
python benchmarks\semantic-ids\sid02\eval_retrieval.py --cohort all --split test
python benchmarks\semantic-ids\sid02\eval_lifecycle.py
python benchmarks\semantic-ids\sid02\eval_capacity.py
python benchmarks\semantic-ids\sid02\eval_timing.py
python benchmarks\semantic-ids\sid02\analyze_results.py
python -m pytest -q
```

Regression tests (`tests/test_sid02_evidence.py`, added with the existing suite) verify manifest self-hashes/split disjointness, embedding identity/model file hashes, result bounds/coverage, lifecycle statuses and timing structure. Full Python suite run after all SID-02 changes: **164 passed, 0 failed** (160 SID-01 baseline tests + 4 SID-02 evidence tests; 1 unrelated pytest-asyncio deprecation warning).

Raw caches under `.writer/sid02/` are ignored and not committed: `embeddings/*.npz` (about 12.3 MB), cohort JSON (~10 MB) and SciFact extracted data. Committed artifacts are code, small manifests/fingerprints, result JSONs, docs and tests. No model weights, raw private traces or secrets are committed.

**Independent review:** a separate fresh-context reviewer session (read-only, not an external human audit) completed Stage H and recommended **closing with a negative scientific result** and **not proceeding to generative retrieval**. Its findings and all dispositions are recorded in `RELATE-SID-02-REVIEW.md`. Critical/high corrections applied before closure:

- Corrected H2 recovery evidence (recon-expand f5/f10/f20; f20 exceeds +15 pp cost limit; f5/f10 meet ≥50% recovery only via full decoded-catalogue scan and without final-quality gain).
- Corrected H1 on the code cohort: near-chance, tie-heavy writer results within −0.01 of dense cosine are near-floor non-inferiority, not practical qualification; SciFact/RELATE fail H1.
- Separated matched H3 comparisons (adaptive f5 vs prefix d1) and corrected cold-start reporting (semantic-only best 0.5272; cosine-reranked 0.6236 vs dense 0.9133).
- Corrected capacity wording (collisions fall; fixed-depth candidate recall falls as buckets shrink; reconstruction nDCG improves modestly).
- Corrected H5/seed ranges and H-vs-R reversal; no stable encoder winner.
- Corrected the relation-transfer diagnostic: compared in robust-scaled coordinate space, R² is positive (0.179/0.278/0.222 test), but top-10 AST neighbor overlap collapses 0.269→0.057 and continuous RELATE nDCG falls 0.2868→0.0564. The reviewer's reproduced negative-R² diagnostic compared scaled predictions to raw labels and was invalid; the corrected diagnostic is saved in `lifecycle.json`.
- Added longest-prefix, recon-top-100%, H-vs-R and RP-vs-R paired comparisons; fixed candidate-fraction denominator to use catalogue-other-items; `key_summary.json` now includes all methods; corrected lifecycle projected-query normalization and labelled the post-test stable diagnostic; added SciFact license and code-source checkout provenance files.

**Unresolved limitations accepted in the final result:**

- All findings are conditional on one small general English MiniLM encoder (256-token truncation); no code-specialized or larger encoder was tested.
- Code cohort is one unseen repository with tie-heavy AST labels from RELATE's own extractor; repository-generalization significance cannot be inferred.
- Query-level bootstrap does not model template/entity or shared-document clustering; many arms were run without multiplicity adjustment; single-method CIs use 2,000 resamples while paired comparisons use 10,000; per-query arrays are not committed.
- Not computed: hard-negative ordering accuracy/per-relation metrics, explicit ambiguity/no-eligible rates, artifact-byte/peak-memory reporting, RP neighbour/multi-codebook variants, and multi-depth union (subset union collapses to the shallower prefix; top-2-prefix variant was used instead).
- Timing is a single-run, load-sensitive illustration (variation observed across runs); no latency-savings claim.
- Evaluation scripts do not verify every embedding/codebook hash on load; manifests/arrays were verified during review.
- Stage J has no independently adjudicated real traces; raw Worker sessions were not exported or relabelled.
- Code extraction normalization stripped trailing whitespace on every line and collapsed blank lines (broader than the protocol's first-line normalization wording); code-source checkout revisions were archived in `evidence/sid02/manifests/code_ast_sources.json`, and manifest hashes are of normalized function source. SciFact `cc-by-sa-4.0` metadata snapshot archived in `scifact_license.json`.

## 10. Costs, limitations and rollback

- Model calls/tokens/external spend: **0 / 0 / $0**; embedding generation was local CPU only. Total encoding 15.4 min, peak RSS ≤855 MB. Full retrieval sweeps and lifecycle ran in minutes; exact timing in `timing_scifact_test.json`.
- Model limitation: one general English MiniLM encoder (not code-specialized, 256-token truncation); SciFact documents up to 10,000 chars were truncated. Results are conditional on this encoder.
- Codebook capacity was pre-registered at 3 tokens; exploratory capacity diagnostic was validation-only and post-hoc, not used to re-open test selection.
- Label independence: SciFact qrels are official; RELATE labels are template-generated diagnostic; code AST labels are objective but from RELATE's own extractor and tie-heavy. No independent human adjudication was used for code.
- Independent review scope/limitations are in `RELATE-SID-02-REVIEW.md`; it was a separate agent session, not an external human audit.
- Unresolved metrics/protocol deviations listed in section 9 (hard-negative ordering, ambiguity/no-eligible rates, some RP variants, multi-depth union substitution, per-query arrays, single-run timing).
- Rollback: SID-02 changes are additive on local branch `relate-sid-02`; no Worker changes, no production activation, no database migration. Discard/revert the SID-02 commit(s) to return to SID-01 state; raw caches under `.writer/sid02/` remain ignored.
