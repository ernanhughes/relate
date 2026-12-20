# RELATE-SID-02 — Data Inventory

> **Programme status (2026-12-20): CLOSED — NEGATIVE RESULT.** Retained as a historical record; see `RELATE-SID-FINAL.md` for final disposition. Semantic IDs remain experimental and unqualified; Worker integration is rejected for the current approach.

**Date:** 2026-12-20
**Scope:** read-only inventory before real-embedding evaluation. No private source text was sent to an external service.

## 1. Checkout state

| Repository | Branch / HEAD | State |
| --- | --- | --- |
| RELATE | `relate-sid-01` at `e56b973` (SID-01 commits `e56b973`, `457ec01` on top of `1de8c95`) | clean at start of SID-02 |
| Worker | `main` at `c953f9f` | clean; unchanged |
| AI reference | `main` at `09c2c6ca757a58c5115119d84eeda4c388621ab2` | read-only; unchanged |

## 2. Local embedding infrastructure

Installed Python environment (Windows, Python 3.13.15):

- `torch 2.7.1+cpu` — CUDA is **not** available in this Python environment; all embedding work runs on CPU.
- `sentence-transformers`, `transformers`, `onnxruntime`, NumPy 2.5.5, scikit-learn 1.9.1, SciPy.
- No `datasets`, `faiss`, `fastembed` or `lightgbm` installed. No new platform was installed.

Local Hugging Face cache (`C:\huggingface_models\hub`):

- `models--sentence-transformers--all-MiniLM-L6-v2` is complete at snapshot `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` with `model.safetensors` (90,868,376 bytes), tokenizer files, config and pooling module. Verified load offline and encode returns 384-d normalized float32 vectors with max sequence length 256.
- `models--BAAI--bge-small-en-v1.5`, `models--answerdotai--ModernBERT-base`, `models--cross-encoder--ms-marco-MiniLM-L-6-v2` and `models--dslim--bert-base-NER` are incomplete/cache placeholders; not used.
- Ollama model directory exists on `E:\ollama_models`, but Ollama was not enabled or used; no model-routing configuration was touched.

Local existing project artifacts inspected read-only:

- `C:\Projects\ai\src\ai\embed\` contains shared embedding providers (`EmbeddingService`, `HNetEmbedder`, `OllamaEmbedder`, deterministic fake provider). HNet/Ollama require their external provider; deterministic fake embeddings are **not** scientific evidence and were not used. The AI runtime was not imported into RELATE.
- `C:\Projects\writer\.cache\search_index.sqlite3` is an FTS5 text search index (535 rows), not an embedding cache.
- Writer/AI contain model weights and reporting artifacts for other tasks, but no compatible frozen embedding matrix covering the cohorts below.
- Historical RELATE CodeBERT/NPZ/SQLite caches remain absent. The historical checkout `C:\Projects\similarity_is_relative` is absent.

## 3. Selected local embedding model

| Field | Value |
| --- | --- |
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Snapshot/revision (cache) | `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` |
| Output dimensions | 384 |
| Pooling | Sentence-Transformers `Transformer` + `Pooling` + `Normalize` (mean pooling, L2 normalize) |
| Max sequence length | 256 tokens |
| Query/document prefixes | none (symmetric model) |
| Precision | float32 |
| Truncation | model tokenizer truncation to 256 tokens (recorded) |
| Device | CPU (`torch 2.7.1+cpu`); CUDA unavailable |
| License / source | Apache-2.0 (model card in local snapshot); local HF cache; model files are not committed to Git. |

Embeddings will be generated once per cohort into `.writer/sid02/embeddings/` (ignored by Git) with NPZ caches and manifest fingerprints. The exact model/tokenizer file hashes, text fingerprints and timings will be recorded after generation.

## 4. Datasets and cohorts

### Cohort 1 — RELATE diagnostic corpus (present, no embeddings)

`C:\Projects\relate\corpus\relate-0.2.0`:

- 1,173 items; 1,181 typed pairs; 411 graded queries; 5 domains; 250 entity families; 63 template families.
- Published splits: entity split `train=712 / dev=203 / test=258` items (250 families: 148/41/61); query targets by entity split: 261 train / 72 dev / 78 test.
- Corpus is template-generated diagnostic data, not independent real-world generalization evidence.
- Source texts, labels and split ids are already committed; embeddings are not.

### Cohort 2 — Independent real-world retrieval: BEIR SciFact (provisioned)

Downloaded from the official BEIR public dataset URL:

- URL: `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`
- SHA-256: `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`
- License metadata (HF `BeIR/scifact` API, checked 2026-12-20): `cc-by-sa-4.0`, public/ungated.
- Extracted under `.writer/sid02/datasets/scifact/scifact/` (ignored by Git; zip/reference hash recorded).

Contents:

- 5,183 documents (`corpus.jsonl`: `_id`, `title`, `text`, `metadata`; text lengths 174–10,000 chars, mean 1,401).
- 1,109 queries (`queries.jsonl`: `_id`, `text`).
- qrels: train 919 positive rows / 809 queries / 565 docs; test 339 positive rows / 300 queries / 283 docs (scores positive; 1–5 relevant docs per judged query). Query ids are disjoint between train/test.
- 181 positive documents overlap between train and test qrels. For cold-start analysis, the test-only positive documents are 102 (283 − 181) and 104 test queries have all positive docs in that test-only set.

Frozen prospective use:

- Codebook fit pool: all documents **not** appearing as a positive qrel in either train or test (5,183 − 667 = 4,516 docs). This keeps all judged target documents out of codebook fitting.
- Main retrieval catalogue: all 5,183 docs; retrieval queries are a fixed evaluation partition (train qrels for validation/tuning, test qrels held out for final evaluation).
- Cold-start subset: catalogue = 102 test-only positive docs; queries = 104 test queries whose relevant docs are all in that subset; codebook fit pool remains the 4,516 docs (none of these 102 target docs used in fitting).
- BM25, dense cosine, PCA-compressed cosine, hybrid lexical+dense baselines are included; no relevance judgments are generated by the semantic system.

### Cohort 3 — Real software structural relationships (build from local repositories)

Build a real Python-function corpus from local repositories read-only:

- `C:\Projects\relate\src` (Python package source)
- `C:\Projects\ai\src` (Python package source)
- `C:\Projects\writer\packages` (Python package source; excluding virtualenvs, `node_modules`, caches, generated/build directories, tests)

Prospective extraction/filtering rules (fixed before extraction):

- Parse with Python `ast`; extract top-level function definitions (including async) with ≥3 source lines.
- Skip syntax-invalid files, generated/very large files (>200 KB), duplicate normalized source hashes, and functions with no body evidence.
- Deterministic cap: at most 400 functions per repository, selected by stable hash ordering of `(repo, relative path, qualname, source_sha256)`; preserve repository membership.
- Repository-separated split: fit/train on `relate` + `ai`; test on `writer` (entirely unseen repository family). Within train repositories, a fixed 15% hash-ordered validation slice can be used for configuration selection; test repo is opened once.
- Objective labels from RELATE's existing AST extractor (`relate.python.extract_python_structure`): cyclomatic complexity, maximum control nesting depth, distinct call-site count.
- Relation task: for each test function query, ground-truth relevant items are its 10 nearest other test functions under Chebyshev distance in robust-scaled AST coordinates (definition independent of embeddings and of the semantic-ID system). Query identity itself is excluded.
- General semantic/functional task (secondary): repository-independent function text retrieval is not claimed; only the objective AST-relation task is primary here. Characterization of exact formula: Chebyshev distance on robust-scaled coordinates (median/IQR scale as in `RelationProjection`), tie-broken by item id.

### Cohort 4 — Cold-start

- SciFact cold subset as above (102 unseen target docs, 104 queries).
- Unseen-repository code subset: `writer` test repo; codebooks and relation projection fit only on `relate`+`ai`.
- Inductive encoding only: new items are encoded after fit without modifying codebooks; evaluation labels are never used during encoding or model fitting.
- Distinguish inductive encoding (new item maps to code) from unseen-item retrieval quality.

### Worker real-trace cohort (Stage J)

- Protocol/schema present in `C:\Projects\worker\packages\opencode-relate\experiments\`.
- No independently adjudicated real-trace v0.2 dataset was present at SID-01 baseline. Local Worker/history artifacts will be inspected read-only during SID-02; if no independently adjudicated action-outcome traces exist, Stage J will be recorded as unavailable rather than fabricating or circularly labelling data.

## 5. Data not used

- Private Writer book/document contents (the FTS index was only inspected for schema/row count, not exported).
- Historical `C:\Projects\history` conversation records (will be inspected only for availability/adjudication evidence; no private text will be sent externally).
- Any external paid inference, subscription model, Ollama enablement, new platform installation or operational database.

## 6. Storage and Git hygiene

- Large artifacts (SciFact extracted files, embedding NPZ caches, raw embeddings, timing logs beyond small summaries) stay under `.writer/sid02/` or OS temp and are not committed.
- Committed artifacts will be small manifests, fingerprints, split ids, scripts and machine-readable result summaries sufficient to reproduce from the source data and cache recipe.

## 7. Actual embedding generation record (SID-02 execution)

All three cohorts were encoded once with the local cached model; caches are under `.writer/sid02/embeddings/` (ignored by Git). No model was downloaded and no external inference was used. Execution was CPU-only (`torch 2.7.1+cpu`, CUDA unavailable), batch size 64, float32, L2-normalized (verified norms within 2e-5 of 1.0).

Model file hashes read from the local snapshot:

- `model.safetensors`: 90,868,376 bytes, SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`
- `config.json`: 612 bytes, SHA-256 `953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41`
- `tokenizer.json`: 466,247 bytes, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`
- Complete per-file hashes and text fingerprints are in `evidence/sid02/embeddings_manifest.json`.

| Cohort/group | Count | Dimensions | Encode time | Throughput | Array SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| RELATE items | 1,173 | 384 | 9.61 s | 122.0/s | `9c583a53de8fb882c5bc087b80eea707943ae9ed86d1066c4d7c7a5e1b56861d` |
| RELATE queries (validation+test) | 150 | 384 | 1.40 s | 107.6/s | `f97bcf795f3d9cd8009232e83f334471f32947f7bd08ccc42f2214a51b0fd595` |
| SciFact docs | 5,183 | 384 | 766.91 s | 6.8/s | `a2a6eb93bbff60a05742cd4a10fb2b9129168cbe2c2c5ff7177e7c017999560f` |
| SciFact queries | 1,109 | 384 | 20.42 s | 54.3/s | `6570a58cfb671301d4881474e1285cee8130cafa01c4277b2f9cca8d9a421424` |
| Code functions | 1,006 | 384 | 121.37 s | 8.3/s | `ec38f89b6573ae6457e446b685374947ca0dde46723653eae37cd8c232cd8692` |

Total wall-clock encoding time: 921.6 s (about 15.4 min), within the 45-minute protocol budget. Observed peak process RSS during encoding: ~556 MB (RELATE), ~855 MB (SciFact), ~724 MB (code), measured by `psutil`. Cache sizes: 1.88 MB, 8.95 MB and 1.43 MB respectively. Embedding manifests include all ordered keys; raw matrices remain ignored under `.writer/`.

Reproduction:

```powershell
python benchmarks\semantic-ids\sid02\prepare_cohorts.py
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python benchmarks\semantic-ids\sid02\build_embeddings.py --cohort all
```

## 8. Worker real-trace availability (Stage J)

Read-only inventory found:

- `C:\Projects\worker\packages\opencode-relate\experiments\` contains the extraction protocol, replay schema, an illustrative `replay-example.json` and the E01 freeze; no adjudicated v0.2 trace dataset.
- `C:\Projects\worker\data\acpx\pi\sessions\` contains 46 raw Pi/OpenCode session JSONL files (~5.3 MB). These are raw agent session logs, not frozen state→candidate→outcome records, and contain no independent adjudication of candidate appropriateness.
- No `*trace*`, `*adjudicat*`, or `action-battery` dataset files beyond the authored 12-case v0.1 battery and example were found in Worker or History.

Stage J therefore has **no independently adjudicated real-trace cohort**. Raw logs were not exported or converted into labels; the authored battery is not independent qualification. This is recorded as a genuine data/adjudication blocker, not overcome by inventing labels.
