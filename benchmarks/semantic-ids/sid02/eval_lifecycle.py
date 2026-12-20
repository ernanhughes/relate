"""RELATE-SID-02 codebook lifecycle and address stability experiments."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from common import EVIDENCE, dump_json, load_json
from eval_common import COHORTS_DIR, query_metrics, unit_rows
from eval_retrieval import (
    R_SIZES,
    _fit_or_load_codebook,
    build_cold_start_view,
    build_view,
)
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from relate.model import RelationProjection
from relate.semantic_ids import (
    CatalogueEntry,
    CatalogueNamespace,
    SemanticCatalogue,
    SemanticID,
    code_statistics,
    exact_lookup,
    prefix_lookup,
)


def _encode(book, vectors):
    return np.asarray([item.codes for item in book.encode(vectors)], dtype=np.int16)


def _decode(book, codes):
    return np.asarray(book.decode([SemanticID(tuple(int(v) for v in row)) for row in codes]), dtype=np.float32)


def _labels(sequences: np.ndarray) -> list[int]:
    mapping: dict[tuple[int, ...], int] = {}
    labels: list[int] = []
    for row in sequences:
        key = tuple(int(v) for v in row)
        if key not in mapping:
            mapping[key] = len(mapping)
        labels.append(mapping[key])
    return labels


def _partition_metrics(codes_a: np.ndarray, codes_b: np.ndarray, sizes: tuple[int, ...]) -> dict:
    del sizes
    payload = {
        "exact_address_match_rate": float(np.mean(np.all(codes_a == codes_b, axis=1))),
        "ari_full": float(adjusted_rand_score(_labels(codes_a), _labels(codes_b))),
        "prefix_match_rate": {},
        "prefix_ari": {},
    }
    for depth in range(1, codes_a.shape[1] + 1):
        payload["prefix_match_rate"][str(depth)] = float(np.mean(np.all(codes_a[:, :depth] == codes_b[:, :depth], axis=1)))
        payload["prefix_ari"][str(depth)] = float(adjusted_rand_score(
            _labels(codes_a[:, :depth]), _labels(codes_b[:, :depth])
        ))
    return payload


def _retrieval_ndcg(
    book,
    codes: np.ndarray,
    query_vectors: np.ndarray,
    qrels: list[dict],
    catalogue_ids: list[str],
    *,
    normalize_queries: bool = True,
) -> float:
    decoded = _decode(book, codes)
    queries = unit_rows(query_vectors) if normalize_queries else np.asarray(query_vectors, dtype=np.float32)
    distances = cdist(queries, decoded, metric="euclidean")
    values = []
    for q_index, row in enumerate(distances):
        top = np.argsort(row, kind="stable")[:10]
        ranked = [catalogue_ids[int(j)] for j in top]
        values.append(query_metrics(ranked, qrels[q_index], k=10)["ndcg"])
    return float(np.mean(values))


def _stats(codes: np.ndarray, sizes: tuple[int, ...]) -> dict:
    stats = code_statistics(codes.tolist(), sizes)
    return {
        "unique_addresses": stats["unique_addresses"],
        "collision_rate": stats["collision_rate"],
        "mean_utilization": stats["mean_utilization"],
        "min_utilization": stats["min_utilization"],
        "prefix_collision": {k: v["collision_rate"] for k, v in stats["prefixes"].items()},
    }


def seed_stability_scifact() -> dict:
    validation = build_view("scifact", "validation")
    catalogue_vectors = unit_rows(validation.catalogue_vectors)
    query_vectors = validation.query_vectors
    fit_vectors = unit_rows(validation.fit_vectors)
    result = {"cohort": "scifact", "queries": len(validation.query_ids), "catalogue": len(validation.catalogue_ids), "representations": {}}
    for kind, sizes, cache_prefix in (("H", (6, 6, 6), "H"), ("R", R_SIZES, "R")):
        codes_by_seed = {}
        books = {}
        fit_seconds = {}
        for seed in range(5):
            book, seconds, _ = _fit_or_load_codebook(
                kind,
                fit_vectors,
                name="scifact",
                seed=seed,
                cache_name=f"lifecycle_scifact_{cache_prefix}_seed{seed}",
            )
            codes = _encode(book, catalogue_vectors)
            codes_by_seed[seed] = codes
            books[seed] = book
            fit_seconds[seed] = seconds
        base_codes = codes_by_seed[0]
        per_seed = {}
        for seed in range(5):
            stability = _partition_metrics(base_codes, codes_by_seed[seed], sizes)
            stability.update(_stats(codes_by_seed[seed], sizes))
            stability["fit_seconds_cached_or_new"] = fit_seconds[seed]
            stability["validation_ndcg_at_10_recon_top10"] = _retrieval_ndcg(
                books[seed],
                codes_by_seed[seed],
                query_vectors,
                validation.qrels,
                validation.catalogue_ids,
            )
            per_seed[str(seed)] = stability
        ndcgs = [per_seed[str(seed)]["validation_ndcg_at_10_recon_top10"] for seed in range(5)]
        result["representations"][kind] = {
            "config": {"sizes": list(sizes), "seeds": list(range(5))},
            "per_seed": per_seed,
            "ndcg_summary": {
                "mean": float(np.mean(ndcgs)),
                "std": float(np.std(ndcgs)),
                "min": float(np.min(ndcgs)),
                "max": float(np.max(ndcgs)),
                "range": float(np.max(ndcgs) - np.min(ndcgs)),
            },
        }
    return result


def catalogue_growth_scifact() -> dict:
    view = build_view("scifact", "validation")
    fit_vectors = unit_rows(view.fit_vectors)
    book, _, _ = _fit_or_load_codebook("R", fit_vectors, name="scifact", seed=0, cache_name="scifact_R_seed0")
    catalogue_vectors = unit_rows(view.catalogue_vectors)
    codes = _encode(book, catalogue_vectors)
    # Query prefixes for validation queries under the same codebook.
    query_codes = _encode(book, view.query_vectors)
    id_order = sorted(
        range(len(view.catalogue_ids)),
        key=lambda i: hashlib.sha256(view.catalogue_ids[i].encode()).hexdigest(),
    )
    result = {"cohort": "scifact", "encoder": "R", "sizes": list(R_SIZES), "growth": []}
    for size in (100, 250, 500, 1000, 2000, 4516, len(id_order)):
        subset = np.asarray(id_order[:size], dtype=np.int64)
        subset_codes = codes[subset]
        stats = _stats(subset_codes, R_SIZES)
        prefix_counts: dict[tuple, int] = {}
        for row in subset_codes:
            key = tuple(int(v) for v in row[:2])
            prefix_counts[key] = prefix_counts.get(key, 0) + 1
        pools = [
            prefix_counts.get(tuple(int(v) for v in row[:2]), 0)
            for row in query_codes
        ]
        result["growth"].append(
            {
                "catalogue_size": size,
                "candidate_pool_fraction_d2": float(np.mean(pools) / size),
                "mean_candidate_pool_d2": float(np.mean(pools)),
                **stats,
            }
        )
    return result


def rebuild_and_unseen_scifact() -> dict:
    view = build_view("scifact", "validation")
    fit_vectors = unit_rows(view.fit_vectors)
    catalogue_vectors = unit_rows(view.catalogue_vectors)
    primary, _, _ = _fit_or_load_codebook("R", fit_vectors, name="scifact", seed=0, cache_name="scifact_R_seed0")
    codes_primary = _encode(primary, catalogue_vectors)
    # Rebuild on 80% of fit docs selected by stable hash.
    fit_ids = view.fit_ids
    order = sorted(
        range(len(fit_ids)),
        key=lambda i: hashlib.sha256(("rebuild|" + fit_ids[i]).encode()).hexdigest(),
    )
    subset = order[: int(0.8 * len(order))]
    rebuilt, build_seconds, _ = _fit_or_load_codebook(
        "R", fit_vectors[subset], name="scifact", seed=0, cache_name="lifecycle_scifact_R_rebuild80"
    )
    codes_rebuilt = _encode(rebuilt, catalogue_vectors)
    cold = build_cold_start_view("scifact", "test")
    assert cold is not None
    cold_vectors = unit_rows(cold.catalogue_vectors)
    started = time.perf_counter()
    cold_codes_a = _encode(primary, cold_vectors)
    encode_seconds = time.perf_counter() - started
    cold_codes_b = _encode(primary, cold_vectors)
    # Also verify train-fit codebook encodes non-train catalogue documents repeatedly.
    repeat_full = _encode(primary, catalogue_vectors)
    return {
        "cohort": "scifact",
        "rebuild_80_percent": {
            "fit_count": len(subset),
            "fit_seconds": build_seconds,
            "stability_vs_primary": _partition_metrics(codes_primary, codes_rebuilt, R_SIZES),
            "stats": _stats(codes_rebuilt, R_SIZES),
            "validation_ndcg_at_10_recon_top10": _retrieval_ndcg(
                rebuilt, codes_rebuilt, view.query_vectors, view.qrels, view.catalogue_ids
            ),
        },
        "unseen_items_without_refit": {
            "cold_doc_count": len(cold.catalogue_ids),
            "encode_seconds": round(encode_seconds, 6),
            "deterministic_repeat": bool(np.array_equal(cold_codes_a, cold_codes_b)),
            "full_catalogue_deterministic_repeat": bool(np.array_equal(codes_primary, repeat_full)),
            "cold_collision_rate": _stats(cold_codes_a, R_SIZES)["collision_rate"],
            "cold_unique_addresses": _stats(cold_codes_a, R_SIZES)["unique_addresses"],
        },
    }


def relation_projection_change_code() -> dict:
    view = build_view("code_ast", "test")
    cohort = view.cohort
    relation_names = tuple(cohort["relation_names"])
    fit_vectors = unit_rows(view.fit_vectors)
    cat_vectors = unit_rows(view.catalogue_vectors)
    query_vectors = view.query_vectors
    fit_coords = np.asarray(
        [[cohort["functions"][fid]["coords"][name] for name in relation_names] for fid in view.fit_ids],
        dtype=np.float64,
    )
    projection_full = RelationProjection.fit(fit_vectors, fit_coords, alpha=1.0, relation_names=relation_names)
    order = sorted(
        range(len(view.fit_ids)),
        key=lambda i: hashlib.sha256(("relproj|" + view.fit_ids[i]).encode()).hexdigest(),
    )
    subset = order[: int(0.8 * len(order))]
    projection_subset = RelationProjection.fit(
        fit_vectors[subset], fit_coords[subset], alpha=1.0, relation_names=relation_names
    )
    results = {}
    for label, projection in (("full", projection_full), ("subset80", projection_subset)):
        book, fit_seconds, _ = _fit_or_load_codebook(
            "R",
            projection.project(fit_vectors),
            name="code_ast",
            seed=0,
            cache_name=f"lifecycle_code_RP_{label}",
        )
        codes = _encode(book, projection.project(cat_vectors))
        ndcg = _retrieval_ndcg(
            book,
            codes,
            projection.project(query_vectors),
            view.qrels,
            view.catalogue_ids,
            normalize_queries=False,
        )
        results[label] = {"container": book, "codes": codes, "fit_seconds": fit_seconds, "ndcg": ndcg}
    stability = _partition_metrics(results["full"]["codes"], results["subset80"]["codes"], R_SIZES)
    return {
        "cohort": "code_ast",
        "scope_note": "post-test exploratory stability diagnostic on code_ast test view; not used for configuration selection",
        "projection_change": "RelationProjection fit on full train vs 80% train subset (same alpha=1.0)",
        "stability": stability,
        "full_ndcg_at_10": results["full"]["ndcg"],
        "subset80_ndcg_at_10": results["subset80"]["ndcg"],
        "full_stats": _stats(results["full"]["codes"], R_SIZES),
        "subset80_stats": _stats(results["subset80"]["codes"], R_SIZES),
    }


def operational_checks_scifact() -> dict:
    view = build_view("scifact", "test")
    fit_vectors = unit_rows(view.fit_vectors)
    cat_vectors = unit_rows(view.catalogue_vectors)
    book_a, _, _ = _fit_or_load_codebook("R", fit_vectors, name="scifact", seed=0, cache_name="scifact_R_seed0")
    book_b, _, _ = _fit_or_load_codebook("R", fit_vectors, name="scifact", seed=1, cache_name="lifecycle_scifact_R_seed1")
    codes_a = _encode(book_a, cat_vectors)
    codes_b = _encode(book_b, cat_vectors)
    sample_idxs = list(range(0, len(view.catalogue_ids), max(1, len(view.catalogue_ids) // 60)))[:60]
    entries_old = []
    entries_new = []
    for pos in sample_idxs:
        item_id = view.catalogue_ids[pos]
        entries_old.append(
            CatalogueEntry(
                item_id,
                book_a.representation.make_address(SemanticID(tuple(int(v) for v in codes_a[pos]))),
            )
        )
        entries_new.append(
            CatalogueEntry(
                item_id,
                book_b.representation.make_address(SemanticID(tuple(int(v) for v in codes_b[pos]))),
            )
        )
    # Retire an explicitly valid address that no active entry uses.
    retired_item = entries_old[0].item_id
    retired_address = book_a.representation.make_address(SemanticID((7, 7, 7)))
    entries_old.append(
        CatalogueEntry(retired_item, retired_address, state="retired")
    )
    started = time.perf_counter()
    catalogue = SemanticCatalogue(
        (
            CatalogueNamespace(book_a.representation, "sid02-v1", tuple(entries_old)),
            CatalogueNamespace(book_b.representation, "sid02-v2", tuple(entries_new)),
        )
    )
    build_ms = (time.perf_counter() - started) * 1000.0
    old_address = entries_old[0].address
    new_address = entries_new[0].address
    unknown_book, _, _ = _fit_or_load_codebook(
        "R", fit_vectors, name="scifact", seed=2, cache_name="lifecycle_scifact_R_unknown"
    )
    unknown_address = unknown_book.representation.make_address(SemanticID((0, 0, 0)))
    started = time.perf_counter()
    old_result = exact_lookup(catalogue, old_address)
    new_result = exact_lookup(catalogue, new_address, eligible={entries_new[0].item_id})
    retired_result = exact_lookup(catalogue, retired_address)
    unknown_result = exact_lookup(catalogue, unknown_address)
    lookup_ms = (time.perf_counter() - started) * 1000.0
    prefix = prefix_lookup(catalogue, old_address)
    return {
        "cohort": "scifact",
        "entries_per_namespace": len(entries_old),
        "catalogue_id": catalogue.catalogue_id,
        "catalogue_build_ms": round(build_ms, 3),
        "lookup_ms": round(lookup_ms, 3),
        "active_old_status": old_result.status,
        "new_version_status": new_result.status,
        "retired_entry_status": retired_result.status,
        "prefix_status": prefix.status,
        "unknown_representation_status": unknown_result.status,
        "version_coexistence_namespaces": len(catalogue.namespaces),
        "retired_item_preserved_canonical_id": retired_item in {e.item_id for e in entries_old},
        "note": "Duplicate raw code addresses across independent seeds are expected; canonical ids stay stable under versioned namespaces.",
    }


def relation_transfer_diagnostic() -> dict:
    """Explain why code relation transfer fails despite coordinate prediction."""
    cohort = load_json(COHORTS_DIR / "code_ast.json")
    names = tuple(cohort["relation_names"])
    fit_ids = list(cohort["fit_function_ids"])
    fit_vectors = None
    # Use the validation view for aligned fit embeddings/keys, then test view.
    val_view = build_view("code_ast", "validation")
    fit_vectors = unit_rows(val_view.fit_vectors)
    fit_coords = np.asarray(
        [[cohort["functions"][fid]["coords"][n] for n in names] for fid in fit_ids],
        dtype=np.float64,
    )
    projection = RelationProjection.fit(fit_vectors, fit_coords, alpha=1.0, relation_names=names)
    output = {"cohort": "code_ast", "splits": {}, "scope_note": "diagnostic only; not used for config selection"}
    for split, view in (("validation", val_view), ("test", build_view("code_ast", "test"))):
        ids = list(view.catalogue_ids)
        X = unit_rows(view.catalogue_vectors)
        Y = np.asarray([[cohort["functions"][fid]["coords"][n] for n in names] for fid in ids], dtype=np.float64)
        Y_scaled = (Y - projection.relation_median) / projection.relation_scale
        pred = projection.project(X)
        per_coord = {}
        for j, name in enumerate(names):
            corr = float(np.corrcoef(pred[:, j], Y_scaled[:, j])[0, 1])
            r2 = float(1.0 - np.sum((pred[:, j] - Y_scaled[:, j]) ** 2) / np.sum((Y_scaled[:, j] - Y_scaled[:, j].mean()) ** 2))
            base_scaled = (fit_coords[:, j].mean() - projection.relation_median[j]) / projection.relation_scale[j]
            per_coord[name] = {
                "correlation_pred_vs_scaled_target": corr,
                "r2_scaled": r2,
                "mae_pred_scaled": float(np.mean(np.abs(pred[:, j] - Y_scaled[:, j]))),
                "mae_train_mean_scaled": float(np.mean(np.abs(base_scaled - Y_scaled[:, j]))),
                "pred_std": float(pred[:, j].std()),
                "target_scaled_std": float(Y_scaled[:, j].std()),
            }
        pred_cheb = np.max(np.abs(pred[:, None, :] - pred[None, :, :]), axis=2)
        actual_cheb = np.max(np.abs(Y_scaled[:, None, :] - Y_scaled[None, :, :]), axis=2)
        n = len(ids)
        rng = np.random.default_rng(0)
        queries = range(n) if n <= 100 else rng.choice(n, 100, replace=False)
        overlaps = []
        for q in queries:
            a = actual_cheb[q].copy()
            a[q] = np.inf
            b = pred_cheb[q].copy()
            b[q] = np.inf
            overlaps.append(len(set(np.argsort(a)[:10]) & set(np.argsort(b)[:10])) / 10.0)
        # Label tie statistics (exact coordinate triples and 10th-neighbour boundary ties).
        triples = [tuple(row) for row in Y]
        zero_ties = []
        boundary_ties = []
        for q in range(n):
            distances = actual_cheb[q]
            other = [j for j in range(n) if j != q]
            zero_ties.append(sum(1 for j in other if distances[j] == 0.0))
            ordered = sorted(distances[j] for j in other)
            if len(ordered) >= 10:
                boundary = ordered[9]
                boundary_ties.append(sum(1 for d in ordered if d == boundary))
        output["splits"][split] = {
            "functions": n,
            "unique_coordinate_triples": len(set(triples)),
            "mean_zero_distance_other_items": float(np.mean(zero_ties)),
            "mean_ties_at_10th_neighbor_boundary": float(np.mean(boundary_ties)),
            "top10_overlap_predicted_vs_true_ast": float(np.mean(overlaps)),
            "per_coordinate": per_coord,
        }
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=EVIDENCE / "results" / "lifecycle.json")
    args = parser.parse_args(argv)
    output = {
        "seed_stability": seed_stability_scifact(),
        "catalogue_growth": catalogue_growth_scifact(),
        "rebuild_and_unseen": rebuild_and_unseen_scifact(),
        "relation_projection_change": relation_projection_change_code(),
        "relation_transfer_diagnostic": relation_transfer_diagnostic(),
        "operational_checks": operational_checks_scifact(),
    }
    dump_json(args.out, output)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
