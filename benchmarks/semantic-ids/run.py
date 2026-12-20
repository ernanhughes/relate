"""Reproducible fixture benchmark for RELATE semantic IDs.

This is a deterministic synthetic correctness/latency/demo fixture, NOT a
scientific retrieval evaluation. It exists to exercise every implemented
encoding/retrieval path and every baseline arm on the same frozen split.
Real-data qualification requires approved frozen embeddings and split manifests,
which are absent from the canonical checkout (see RELATE-SID-01-BASELINE.md).

    python benchmarks/semantic-ids/run.py           # write expected/
    python benchmarks/semantic-ids/run.py --check   # verify byte-identical
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from relate import SpaceIdentity
from relate.relations.base import fit_relation
from relate.semantic_ids import (
    CatalogueEntry,
    CatalogueNamespace,
    SemanticAddress,
    SemanticCatalogue,
    codebook_aware_lookup,
    cosine_reranker,
    fit_hierarchical_codebook,
    fit_relation_codebook,
    fit_residual_quantizer,
    prefix_lookup,
    relation_projection_hash,
    relation_reranker,
    rerank_result,
)
from relate.semantic_ids.contracts import canonical_json, hash_text
from relate.transformations import fit_pca

BENCHMARK_ID = "relate-sid-01-fixture-v1"
SEED = 20261220
DIMENSIONS = 12
FAMILIES = 12
PER_FAMILY = 40
K = 10
PREFIX_DEPTH = 2
TRAIN_FAMILIES = tuple(range(8))
VALIDATION_FAMILIES = (8, 9)
TEST_FAMILIES = (10, 11)
METHOD_ORDER = ("A", "B", "C", "D", "E", "F", "G", "H", "I")
METHOD_LABELS = {
    "A": "random retrieval",
    "B": "native cosine retrieval",
    "C": "existing RELATE relation retrieval",
    "D": "existing PCA compression",
    "E": "hierarchical Semantic ID prefix retrieval",
    "F": "residual-quantized Semantic ID retrieval",
    "G": "relation-conditioned Semantic ID retrieval",
    "H": "hierarchical Semantic ID candidates + cosine reranking",
    "I": "hierarchical Semantic ID candidates + RELATE reranking",
}


def _dump(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def build_fixture() -> dict:
    """Generate family-separated synthetic embeddings, relation coords and splits."""
    rng = np.random.default_rng(SEED)
    centers = rng.normal(size=(FAMILIES, DIMENSIONS)) * 2.0
    blocks = []
    families: list[int] = []
    for family in range(FAMILIES):
        blocks.append(
            centers[family]
            + rng.normal(scale=0.35, size=(PER_FAMILY, DIMENSIONS))
        )
        families.extend([family] * PER_FAMILY)
    vectors = np.vstack(blocks).astype(np.float64)
    # Relation coordinates are a deterministic external relation target. They
    # are not derived from the new encoder or from a model judgement.
    relation_coordinates = vectors[:, :2].copy()

    ids = [f"fixture-{index:04d}" for index in range(vectors.shape[0])]
    index_by_family = {
        family: [
            index
            for index, value in enumerate(families)
            if value == family
        ]
        for family in range(FAMILIES)
    }
    train_indices = [
        index for family in TRAIN_FAMILIES for index in index_by_family[family]
    ]
    validation_indices = [
        index for family in VALIDATION_FAMILIES for index in index_by_family[family]
    ]
    test_indices = [
        index for family in TEST_FAMILIES for index in index_by_family[family]
    ]
    return {
        "seed": SEED,
        "dimensions": DIMENSIONS,
        "vectors": vectors,
        "relation_coordinates": relation_coordinates,
        "ids": ids,
        "families": families,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices,
    }


def build_manifest(fixture: dict) -> dict:
    def split_rows(indices: list[int]) -> list[dict]:
        return [
            {"item_id": fixture["ids"][index], "family": fixture["families"][index]}
            for index in indices
        ]

    return {
        "benchmark_id": BENCHMARK_ID,
        "fixture_only": True,
        "warning": "Synthetic fixture for correctness and demonstration only; not a model-quality or application-generalization result.",
        "seed": fixture["seed"],
        "dimensions": fixture["dimensions"],
        "families": FAMILIES,
        "per_family": PER_FAMILY,
        "train_families": list(TRAIN_FAMILIES),
        "validation_families": list(VALIDATION_FAMILIES),
        "test_families": list(TEST_FAMILIES),
        "splits": {
            "train": split_rows(fixture["train_indices"]),
            "validation": split_rows(fixture["validation_indices"]),
            "test": split_rows(fixture["test_indices"]),
        },
        "relation_coordinates": "first two embedding coordinates (external synthetic relation target)",
        "no_tuning": "codebooks fit on train only; validation not used for selection; test opened once by this deterministic runner",
    }


def _array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _id_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _top_ids(scores: dict[str, float], *, k: int = K) -> list[str]:
    return [
        item_id
        for item_id, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
    ]


def _cosine_order(query: np.ndarray, vectors: np.ndarray, ids: list[str], query_index: int) -> list[str]:
    norms = np.linalg.norm(vectors, axis=1)
    qnorm = float(np.linalg.norm(query))
    similarities = (vectors @ query) / np.maximum(norms * qnorm, 1e-300)
    scores = {
        ids[index]: float(similarities[index])
        for index in range(len(ids))
        if index != query_index
    }
    return _top_ids(scores)


def _metrics(rankings: list[list[str]], fixture: dict, *, test_ids: list[str], pools: list[list[str]]) -> dict:
    family_by_id = {
        fixture["ids"][index]: fixture["families"][index]
        for index in fixture["test_indices"]
    }
    n = len(test_ids)
    hit1 = hit5 = hit10 = 0.0
    recall1 = recall5 = recall10 = 0.0
    reciprocal = 0.0
    ndcg = 0.0
    nonempty = 0
    pool_sizes = 0.0
    candidate_recall = 0.0
    for query_id, ranking, pool in zip(test_ids, rankings, pools, strict=True):
        relevant_total = sum(
            1 for candidate in test_ids if candidate != query_id and family_by_id[candidate] == family_by_id[query_id]
        )
        relevant = {candidate for candidate in test_ids if candidate != query_id and family_by_id[candidate] == family_by_id[query_id]}
        if ranking:
            nonempty += 1
        hits1 = sum(1 for candidate in ranking[:1] if candidate in relevant)
        hits5 = sum(1 for candidate in ranking[:5] if candidate in relevant)
        hits10 = sum(1 for candidate in ranking[:10] if candidate in relevant)
        hit1 += float(hits1 > 0)
        hit5 += float(hits5 > 0)
        hit10 += float(hits10 > 0)
        recall1 += hits1 / max(1, min(1, relevant_total))
        recall5 += hits5 / max(1, min(5, relevant_total))
        recall10 += hits10 / max(1, min(10, relevant_total))
        first = next((rank for rank, candidate in enumerate(ranking[:10], start=1) if candidate in relevant), None)
        if first is not None:
            reciprocal += 1.0 / first
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, candidate in enumerate(ranking[:10], start=1)
            if candidate in relevant
        )
        ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(10, relevant_total) + 1))
        ndcg += dcg / ideal if ideal > 0 else 0.0
        relevant_in_pool = sum(1 for candidate in pool if candidate in relevant)
        candidate_recall += min(10, relevant_in_pool) / max(1, min(10, relevant_total))
        pool_sizes += len(pool)
    mean_pool = pool_sizes / max(1, n)
    return {
        "queries": n,
        "hit_at_1": hit1 / n,
        "hit_at_5": hit5 / n,
        "hit_at_10": hit10 / n,
        "recall_at_1": recall1 / n,
        "recall_at_5": recall5 / n,
        "recall_at_10": recall10 / n,
        "mrr_at_10": reciprocal / n,
        "ndcg_at_10": ndcg / n,
        "coverage": nonempty / n,
        "empty_result_rate": 1.0 - nonempty / n,
        "mean_candidate_pool_size": mean_pool,
        "candidate_reduction_ratio": 1.0 - mean_pool / max(1, n - 1),
        "candidate_recall_at_10": candidate_recall / n,
    }


def _round_metrics(payload: dict) -> dict:
    return {
        key: (round(value, 6) if isinstance(value, float) else value)
        for key, value in payload.items()
    }


def run() -> tuple[dict, dict, dict, dict]:
    fixture = build_fixture()
    manifest = build_manifest(fixture)
    vectors = fixture["vectors"]
    relation_coordinates = fixture["relation_coordinates"]
    train_idx = fixture["train_indices"]
    test_idx = fixture["test_indices"]
    train_vectors = vectors[train_idx]
    test_vectors = vectors[test_idx]
    train_relation = relation_coordinates[train_idx]
    test_ids = [fixture["ids"][index] for index in test_idx]
    vectors_by_item = {item_id: test_vectors[pos] for pos, item_id in enumerate(test_ids)}

    source_space = SpaceIdentity(
        model="synthetic-sid-fixture-v1", dimensions=DIMENSIONS, revision="1"
    )
    train_corpus_hash = _id_hash([fixture["ids"][index] for index in train_idx])
    split_manifest_hash = hash_text(canonical_json(manifest))
    fit_started = time.perf_counter_ns()
    hierarchical = fit_hierarchical_codebook(
        train_vectors,
        source_space_hash=source_space.space_hash,
        training_corpus_fingerprint=train_corpus_hash,
        codebook_sizes=(4, 4, 4),
        codebook_version="fixture-v1",
        seed=31,
    )
    residual = fit_residual_quantizer(
        train_vectors,
        source_space_hash=source_space.space_hash,
        training_corpus_fingerprint=train_corpus_hash,
        codebook_sizes=(4, 4, 4),
        codebook_version="fixture-v1",
        seed=37,
    )
    relation = fit_relation(
        "synthetic_relation",
        train_vectors,
        train_relation,
        space_hash=source_space.space_hash,
        relation_names=("axis_a", "axis_b"),
    )
    projection_hash = relation_projection_hash(relation)
    relation_test = relation.project(test_vectors)
    relation_codebook = fit_relation_codebook(
        relation,
        train_vectors,
        training_corpus_fingerprint=train_corpus_hash,
        codebook_sizes=(4, 4),
        codebook_version="fixture-relation-v1",
        seed=41,
    )
    pca = fit_pca(
        train_vectors,
        output_dimensions=6,
        source_space_hash=source_space.space_hash,
        fit_corpus_hash=train_corpus_hash,
    )
    fit_ms = (time.perf_counter_ns() - fit_started) / 1_000_000.0

    encode_started = time.perf_counter_ns()
    hierarchical_codes = hierarchical.encode(test_vectors)
    residual_codes = residual.encode(test_vectors)
    relation_codes = relation_codebook.encode(relation_test)
    encode_ms = (time.perf_counter_ns() - encode_started) / 1_000_000.0

    hierarchical_entries = tuple(
        CatalogueEntry(
            test_ids[pos],
            hierarchical.representation.make_address(hierarchical_codes[pos]),
        )
        for pos in range(len(test_ids))
    )
    residual_entries = tuple(
        CatalogueEntry(
            test_ids[pos],
            residual.representation.make_address(residual_codes[pos]),
        )
        for pos in range(len(test_ids))
    )
    relation_entries = tuple(
        CatalogueEntry(
            test_ids[pos],
            relation_codebook.representation.make_address(relation_codes[pos]),
        )
        for pos in range(len(test_ids))
    )
    hierarchical_catalogue = SemanticCatalogue(
        (CatalogueNamespace(hierarchical.representation, "fixture-hier-v1", hierarchical_entries),)
    )
    residual_catalogue = SemanticCatalogue(
        (CatalogueNamespace(residual.representation, "fixture-rq-v1", residual_entries),)
    )
    relation_catalogue = SemanticCatalogue(
        (CatalogueNamespace(relation_codebook.representation, "fixture-rel-v1", relation_entries),)
    )

    pca_test = pca.transform(test_vectors)
    rankings: dict[str, list[list[str]]] = {method: [] for method in METHOD_ORDER}
    pools: dict[str, list[list[str]]] = {method: [] for method in METHOD_ORDER}
    timings: dict[str, list[float]] = {method: [] for method in METHOD_ORDER}
    all_eligible_others = lambda query_id: {item for item in test_ids if item != query_id}

    for query_pos, query_id in enumerate(test_ids):
        query_vector = test_vectors[query_pos]
        eligible = all_eligible_others(query_id)
        other_ids = [item for item in test_ids if item != query_id]

        def record(method: str, ranking: list[str], pool: list[str], elapsed_ns: int) -> None:
            rankings[method].append(ranking)
            pools[method].append(pool)
            timings[method].append(elapsed_ns / 1_000_000.0)

        # A — deterministic pseudo-random retrieval.
        started = time.perf_counter_ns()
        random_scores = {
            item_id: float(int(hashlib.sha256(f"{BENCHMARK_ID}|{query_id}|{item_id}".encode()).hexdigest()[:12], 16))
            for item_id in other_ids
        }
        record("A", _top_ids(random_scores), other_ids, time.perf_counter_ns() - started)

        # B — native cosine.
        started = time.perf_counter_ns()
        record("B", _cosine_order(query_vector, test_vectors, test_ids, query_pos), other_ids, time.perf_counter_ns() - started)

        # C — existing RELATE relation projection search.
        started = time.perf_counter_ns()
        hits = relation.projection.search(
            query_vector, test_vectors, k=K, exclude_index=query_pos
        )
        record("C", [test_ids[hit.index] for hit in hits], other_ids, time.perf_counter_ns() - started)

        # D — existing PCA compression + cosine.
        started = time.perf_counter_ns()
        record("D", _cosine_order(pca_test[query_pos], pca_test, test_ids, query_pos), other_ids, time.perf_counter_ns() - started)

        # E/H/I share hierarchical prefix candidate generation.
        started = time.perf_counter_ns()
        query_codes = hierarchical_codes[query_pos].codes
        prefix_address = SemanticAddress(
            representation_id=hierarchical.representation.representation_id,
            codebook_id=hierarchical.representation.codebook_id,
            codebook_version=hierarchical.representation.codebook_version,
            codes=query_codes[:PREFIX_DEPTH],
        )
        prefix_started = time.perf_counter_ns()
        prefix = prefix_lookup(
            hierarchical_catalogue,
            prefix_address,
            eligible=eligible,
            min_prefix_length=1,
        )
        prefix_pool = [candidate.item_id for candidate in prefix.candidates]
        prefix_elapsed = time.perf_counter_ns() - prefix_started

        started = time.perf_counter_ns()
        if prefix.candidates:
            def hierarchical_reconstruction_score(candidate, query=query_vector):
                reconstructed = hierarchical.reconstruct(candidate.address.semantic_id)
                return -float(np.linalg.norm(reconstructed - query))

            hierarchical_ranked = rerank_result(
                prefix,
                hierarchical_reconstruction_score,
                strategy="hierarchical_prefix_reconstruction",
                k=K,
            )
            hierarchical_ranking = [c.item_id for c in hierarchical_ranked.candidates]
        else:
            hierarchical_ranking = []
        e_elapsed = time.perf_counter_ns() - started
        record("E", hierarchical_ranking, prefix_pool, prefix_elapsed + e_elapsed)

        started = time.perf_counter_ns()
        cosine_ranked = rerank_result(
            prefix,
            cosine_reranker(query_vector, vectors_by_item),
            strategy="prefix+cosine",
            k=K,
        )
        record("H", [c.item_id for c in cosine_ranked.candidates], prefix_pool, prefix_elapsed + (time.perf_counter_ns() - started))

        started = time.perf_counter_ns()
        relation_ranked = rerank_result(
            prefix,
            relation_reranker(relation, query_vector, vectors_by_item),
            strategy="prefix+relation",
            k=K,
        )
        record("I", [c.item_id for c in relation_ranked.candidates], prefix_pool, prefix_elapsed + (time.perf_counter_ns() - started))

        # F — residual-quantized semantic IDs, codebook-aware reconstruction search.
        started = time.perf_counter_ns()
        rq_result = codebook_aware_lookup(
            residual_catalogue, query_vector, residual, k=K, eligible=eligible
        )
        record("F", [c.item_id for c in rq_result.candidates], other_ids, time.perf_counter_ns() - started)

        # G — relation-conditioned residual-quantized semantic IDs.
        started = time.perf_counter_ns()
        relation_result = codebook_aware_lookup(
            relation_catalogue,
            relation_test[query_pos],
            relation_codebook,
            k=K,
            eligible=eligible,
        )
        record("G", [c.item_id for c in relation_result.candidates], other_ids, time.perf_counter_ns() - started)

    summary_methods = {
        method: _round_metrics(_metrics(rankings[method], fixture, test_ids=test_ids, pools=pools[method]))
        for method in METHOD_ORDER
    }
    summary = {
        "benchmark_id": BENCHMARK_ID,
        "fixture_only": True,
        "warning": "Synthetic fixture. Do not cite as real-embedding retrieval utility, cold-start generalization or agent compatibility evidence.",
        "k": K,
        "prefix_depth": PREFIX_DEPTH,
        "test_queries": len(test_ids),
        "catalogue_size": len(test_ids),
        "methods": {
            method: {
                "label": METHOD_LABELS[method],
                "metrics": summary_methods[method],
            }
            for method in METHOD_ORDER
        },
    }
    provenance = {
        "benchmark_id": BENCHMARK_ID,
        "fixture_only": True,
        "seed": SEED,
        "source_space": source_space.to_dict(),
        "source_space_hash": source_space.space_hash,
        "split_manifest_sha256": split_manifest_hash,
        "train_corpus_id_sha256": train_corpus_hash,
        "train_embedding_array_sha256": _array_hash(train_vectors),
        "test_embedding_array_sha256": _array_hash(test_vectors),
        "relation_coordinates_sha256": _array_hash(relation_coordinates),
        "codebooks": {
            "hierarchical": {
                "representation_id": hierarchical.representation_id,
                "codebook_id": hierarchical.codebook_id,
                "profile": hierarchical.representation.profile.to_dict(),
                "artifact_bytes": len(canonical_json(hierarchical.to_dict()).encode("utf-8")),
            },
            "residual": {
                "representation_id": residual.representation_id,
                "codebook_id": residual.codebook_id,
                "profile": residual.representation.profile.to_dict(),
                "artifact_bytes": len(canonical_json(residual.to_dict()).encode("utf-8")),
            },
            "relation_residual": {
                "representation_id": relation_codebook.representation_id,
                "codebook_id": relation_codebook.codebook_id,
                "profile": relation_codebook.representation.profile.to_dict(),
                "relation_name": relation_codebook.representation.relation_name,
                "relation_projection_hash": relation_codebook.representation.relation_projection_hash,
                "artifact_bytes": len(canonical_json(relation_codebook.to_dict()).encode("utf-8")),
            },
        },
        "catalogues": {
            "hierarchical": {
                "catalogue_id": hierarchical_catalogue.catalogue_id,
                "entries": len(hierarchical_entries),
                "artifact_bytes": len(canonical_json(hierarchical_catalogue.to_dict()).encode("utf-8")),
            },
            "residual": {
                "catalogue_id": residual_catalogue.catalogue_id,
                "entries": len(residual_entries),
                "artifact_bytes": len(canonical_json(residual_catalogue.to_dict()).encode("utf-8")),
            },
            "relation": {
                "catalogue_id": relation_catalogue.catalogue_id,
                "entries": len(relation_entries),
                "artifact_bytes": len(canonical_json(relation_catalogue.to_dict()).encode("utf-8")),
            },
        },
        "pca": {
            "transformation_id": pca.transformation_id,
            "output_dimensions": pca.output_dimensions,
        },
        "relation_projection": {
            "relation_name": relation.name,
            "projection_hash": projection_hash,
            "relation_names": list(relation.projection.relation_names),
        },
        "metrics_definition": {
            "recall_at_k": "relevant hits in top k divided by min(k, number of relevant items)",
            "ndcg_at_10": "binary relevance (same latent fixture family), ideal ranking capped at available relevant items",
            "candidate_recall_at_10": "ideal relevant recall attainable from the candidate pool before reranking, capped at k=10",
            "candidate_reduction_ratio": "1 - mean candidate pool size / (test catalogue size - 1)",
        },
        "timing_measured_separately": True,
    }
    diagnostics = {
        "fit_ms": round(fit_ms, 3),
        "encode_ms": round(encode_ms, 3),
        "timing_ms": {
            method: {
                "mean": round(float(np.mean(timings[method])), 4),
                "p50": round(float(np.percentile(timings[method], 50)), 4),
                "p95": round(float(np.percentile(timings[method], 95)), 4),
            }
            for method in METHOD_ORDER
        },
        "codebook_fit": {
            "hierarchical": hierarchical.fit_summary,
            "residual": residual.fit_summary,
            "relation_residual": relation_codebook.fit_summary,
        },
    }
    return summary, provenance, manifest, diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify expected artifacts byte-for-byte")
    parser.add_argument("--diagnostics", type=Path, default=None, help="optionally write timing/fit diagnostics JSON")
    args = parser.parse_args(argv)
    summary, provenance, manifest, diagnostics = run()
    artifacts = {
        "summary.json": summary,
        "provenance.json": provenance,
        "manifest.json": manifest,
    }
    out_dir = HERE / "expected"
    if args.check:
        failures = []
        for name, payload in artifacts.items():
            path = out_dir / name
            if not path.exists() or path.read_text(encoding="utf-8") != _dump(payload):
                failures.append(name)
        if failures:
            print(f"{len(failures)} differing benchmark artifact(s): {failures}")
            return 1
        print("MATCH")
        return 0
    out_dir.mkdir(exist_ok=True)
    for name, payload in artifacts.items():
        (out_dir / name).write_text(_dump(payload), encoding="utf-8", newline="\n")
    if args.diagnostics is not None:
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
        args.diagnostics.write_text(_dump(diagnostics), encoding="utf-8", newline="\n")
    print(f"wrote {len(artifacts)} fixture benchmark artifacts -> {out_dir}")
    for method in METHOD_ORDER:
        metrics = summary["methods"][method]["metrics"]
        print(
            f"  {method}  ndcg@10={metrics['ndcg_at_10']:.3f} "
            f"mrr@10={metrics['mrr_at_10']:.3f} "
            f"recall@10={metrics['recall_at_10']:.3f} "
            f"cand_recall@10={metrics['candidate_recall_at_10']:.3f} "
            f"reduction={metrics['candidate_reduction_ratio']:.3f}"
        )
    print(f"  fit_ms={diagnostics['fit_ms']} encode_ms={diagnostics['encode_ms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
