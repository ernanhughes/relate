# RELATE

**Search frozen embeddings by a relation they contain, not only by the cosine geometry they expose by default.**

**RELATE treats embedding geometry as measured evidence rather than permission.**

RELATE is a relation-aware embedding runtime for measuring, comparing,
transforming, and governing embedding spaces. Its core remains tiny:
`RelationProjection` takes embeddings you already have, learns a projection
into measurable relation coordinates, and ranks targets in that relation space.

## Public reference map

RELATE is the implementation and evidence reference for
[*Embeddings From First Principles*](https://programmer.ie/books/embeddings-from-first-principles/).

- Book: [Embeddings From First Principles](https://programmer.ie/books/embeddings-from-first-principles/)
- Solution page: [RELATE](https://programmer.ie/solutions/relate/)
- Background article: [RELATE: Searching Embeddings by Relation, Not Just Similarity](https://programmer.ie/post/relate/)
- Interactive demo: [RELATE on Hugging Face Spaces](https://huggingface.co/spaces/ernanhughes/relate-demo)
- Programmer.ie source: [book](https://github.com/ernanhughes/next-books/tree/main/content/books/embeddings-from-first-principles), [solution](https://github.com/ernanhughes/next-books/blob/main/content/solutions/relate.md), [article](https://github.com/ernanhughes/next-books/blob/main/content/post/relate.md)
- Repo reference guide: [`docs/reference-map.md`](docs/reference-map.md)

The public writing explains the argument. This repository preserves the
runtime, corpus, benchmarks, replay paths, and audit trail that make the
argument inspectable.

```python
import numpy as np
from relate import RelationProjection

model = RelationProjection.fit(
    training_embeddings,
    training_relation_coordinates,
    relation_names=("complexity", "depth", "call_sites"),
)

hits = model.search(
    source_embedding,
    target_embeddings,
    k=10,
)

for hit in hits:
    print(hit.index, hit.relation_distance, hit.cosine_distance)
```

That is the implementation. There is no experiment framework inside the package.

## Why this exists

Cosine similarity collapses an embedding into one fixed notion of closeness. A frozen embedding can contain information that is predictable from its coordinates but poorly exposed by that default geometry.

The original real-code result used frozen CodeBERT embeddings and three objective Python AST coordinates:

1. cyclomatic complexity;
2. maximum control nesting depth;
3. distinct call-site count.

A ridge projection recovered those coordinates from the embeddings. Chebyshev distance in the recovered coordinate space reached `0.7328515625` hard-negative ordering accuracy, compared with `0.532458984375` for raw cosine and `0.533314453125` for raw Euclidean distance.

The product claim is intentionally narrower than the old research programme:

> Given useful relation labels, a small learned projection can expose relation-specific information in frozen embeddings that cosine search misses.

## Cosine can still help

For a large target set, cosine can cheaply generate candidates and RELATE can rerank them:

```python
hits = model.search(
    source_embedding,
    target_embeddings,
    k=10,
    candidate_pool=500,
)
```

This does not blend unlike distance units. Cosine chooses a broad candidate pool; the learned relation defines the final order.

## Python structural coordinates

The three coordinates from the successful code result are included as a small adapter:

```python
from relate import PYTHON_RELATION_NAMES, extract_python_structure

training_relation_coordinates = np.vstack(
    [extract_python_structure(source).as_array() for source in training_functions]
)

model = RelationProjection.fit(
    training_embeddings,
    training_relation_coordinates,
    relation_names=PYTHON_RELATION_NAMES,
)
```

Embedding generation is intentionally external. RELATE accepts NumPy-compatible arrays from any encoder.

## Replay preserved assets

The old benchmark SQLite database and preserved NPZ/NPY arrays can be inspected and replayed without generating a single new embedding.

First inventory the local assets:

```powershell
python -m relate.inventory C:\Projects\relate `
    --output C:\Projects\relate\replay-inventory.json
```

This opens `.writer/benchmarks/embedding-cache.sqlite3` read-only and records every embedding contract, row count, dimension, NPZ key, array shape, dtype, model identifier, dataset hash, and standalone NPY file it can find. Large array values are not loaded merely to produce the inventory.

The SQLite database contains text and embedding vectors. It does not contain the frozen pair labels and split assignments. A faithful PAWS or BigClone replay therefore uses the per-run `real_embeddings.npz` together with its sibling `manifests` directory:

```powershell
python -m relate.replay replay-pairs `
    --snapshot experiments\benchmarks\outputs\paws\mxbai-embed-large\real_embeddings.npz `
    --manifests experiments\benchmarks\outputs\paws\mxbai-embed-large\manifests `
    --output replay-paws.json
```

The replay refuses to run when the NPZ dataset hash, manifest metadata, split hashes, row counts, labels, IDs, texts, or embedding dimensions do not match. It reproduces the original comparison between cosine-only, absolute difference, elementwise product, residual, full-pair, and shuffled-label readouts.

### Historical Option B replay

The original CodeBERT result can also be reconstructed without loading a model. Keep the copied GPU caches at:

```text
.writer/option-b/cache/gpu-batch10-a.sqlite3
.writer/option-b/cache/gpu-batch10-b.sqlite3
```

Then point the replay at the committed canonical Option B artifact directory in the old research checkout:

```powershell
python -m relate.option_b_replay `
    --canonical-root C:\Projects\similarity_is_relative\artifacts\canonical\option-b `
    --output C:\Projects\relate_new\.writer\option-b\replay-option-b.json
```

The command opens both SQLite caches read-only. For every frozen train, validation, and test row it verifies the stable key, source hash, extraction fingerprint, dtype, dimension, payload hash, and row-array hash. It then requires both independently generated caches to reconstruct exactly the frozen canonical matrix hashes before recomputing the five historical hard-negative methods.

The replay succeeds only when its complete scientific decision exactly equals the already published independent Option B verification. It does not regenerate embeddings, refit probes, change thresholds, or alter RELATE-E01.

This is a replay of preserved inputs, not a reopening of the invalid RELATE-E01 identity.

## Install and test

```bash
python -m pip install -e ".[dev]"
pytest
```

For users who only need replay support without the test dependency:

```bash
python -m pip install -e ".[replay]"
```

## Scope

RELATE contains:

- a NumPy-only ridge projection;
- robust scaling of relation coordinates;
- Chebyshev relation search;
- optional cosine candidate generation;
- the Python AST coordinates behind the original result;
- read-only SQLite, NPZ, and NPY inventory;
- deterministic replay of preserved external pair benchmarks;
- read-only reconstruction and replay of the historical Option B result;
- focused unit tests.

RELATE does **not** contain an experiment manager, artifact ledger, authorization system, publication workflow, model downloader, or agent architecture.

## Runtime: Observatory

`RelationProjection` is now one capability inside RELATE rather than the
entirety of RELATE. The canonical path:

```python
import relate

runtime = relate.Observatory()
source = runtime.register_space(model="encoder-a", dimensions=32)
target = runtime.register_space(model="encoder-b", dimensions=32)

native = runtime.compare_spaces(source_vectors, target_vectors,
                                correspondence=eval_correspondence,
                                source_space=source, target_space=target)

bridge = runtime.fit_bridge(source_vectors, target_vectors,
                            source_space=source, target_space=target,
                            correspondence=train_correspondence, method="ridge")

evaluation = runtime.evaluate_bridge_full(
    bridge, source_vectors, target_vectors,
    correspondence=eval_correspondence,
    source_space=source, target_space=target)

evaluation.profile.usable_for("retrieval")      # True on a measured PASS
evaluation.profile.explain("threshold_transfer")  # names the failed gates
```

Try `python -m relate.cli demo` for the whole book in one command:
bridge, compression, and operator cartridges judged through one path.

## The three layers

```text
IDENTITY
What produced this vector?
Exact and hashable (space_hash).

COMPATIBILITY
What behavior survives between representations?
Measured and task-dependent (native comparison, preservation results).

USABILITY
What may this transformed representation be used for?
Policy-scoped and fail-closed (usable_for over declared verdicts).
```

> **Same identity does not prove quality. Different identity does not prohibit comparison. A bridge does not grant usability. Measurement earns scoped permission.**

## One transformation lifecycle

```text
Bridge
Compression
Semantic operator
        │
        ▼
VectorTransformation
        │
        ▼
Derived Space
        │
        ▼
Measurement Spine
        │
        ▼
PreservationProfile
```

> **Every transformation creates a new representation identity and an obligation to measure what survived.**
>
> Transformation lineage is composable. Preservation permission is not.

Every operation knows which space it belongs to (`SpaceIdentity` /
`space_hash`), which relation is asked (`Relation` / `RelationProjection`),
and what evidence authorizes it (`EvaluationCard`, `CalibrationRecord`,
`PreservationProfile`, `usable_for`). Cross-space use without a measured
bridge is denied; a bridge without a preservation profile is not usable for
anything. See `src/relate/observatory.py`, `corpus/README.md`,
`benchmarks/README.md`, and `evidence/README.md`.

## Closed research programme: relation-aware semantic addressing (RELATE-SID)

**Status: CLOSED — NEGATIVE RESULT.** The experimental `relate.semantic_ids`
implementation is retained for reproducibility and further separately
authorized research, but it is **not qualified for retrieval**, relation-
conditioned addressing or cold-start retrieval. It is **not integrated into
Worker**, and production adoption is not authorized. Generative retrieval was
**not tested** because independent review found it unjustified under the
frozen protocol. SID-02 did not disprove Netflix's recommendation research; it
showed that converting our existing embeddings to discrete semantic addresses
did not produce competitive retrieval under the tested conditions.

The implementation still provides deterministic hierarchical k-means and
residual-quantization codebooks, representation-bound semantic addresses,
relation-projected codebooks, a versioned semantic catalogue with explicit
resolution outcomes, and separate reconstructed-vector/direct-discrete
preservation profiles. Canonical item IDs and semantic addresses remain
distinct; raw addresses are version-specific derived metadata, not durable
identifiers. Worker `opencode-relate` is unchanged.

Start with:

- [`RELATE-SID-FINAL.md`](RELATE-SID-FINAL.md) — programme closure, final disposition, findings and research backlog;
- [`RELATE-SID-02-RESULTS.md`](RELATE-SID-02-RESULTS.md) — real-data evaluation, corrected results and limitations;
- [`RELATE-SID-02-REVIEW.md`](RELATE-SID-02-REVIEW.md) — independent review and dispositions;
- [`RELATE-SID-02-PROTOCOL.md`](RELATE-SID-02-PROTOCOL.md) — frozen prospective protocol;
- [`RELATE-SID-02-DATA-INVENTORY.md`](RELATE-SID-02-DATA-INVENTORY.md) — cohorts, embeddings and provenance;
- [`RELATE-SID-02-INTEGRATION.md`](RELATE-SID-02-INTEGRATION.md) — Worker non-integration decision;
- [`RELATE-SID-01-BASELINE.md`](RELATE-SID-01-BASELINE.md), [`RELATE-SID-01-DESIGN.md`](RELATE-SID-01-DESIGN.md), [`RELATE-SID-01-RESEARCH.md`](RELATE-SID-01-RESEARCH.md) — historical design/research record.

Independent review recommended closing with a negative scientific result and
not proceeding to generative retrieval. Existing continuous RELATE
projections, bridges, retrieval strategies, corpus/evidence infrastructure and
Worker contracts are unchanged.
