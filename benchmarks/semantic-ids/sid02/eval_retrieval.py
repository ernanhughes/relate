"""RELATE-SID-02 real-embedding retrieval and adaptive candidate experiments.

Restrictions fixed in RELATE-SID-02-PROTOCOL.md:
- codebooks fit only on the cohort fit population;
- validation and test partitions are explicit;
- all pre-registered method families are reported, including negative results;
- no held-out tests are used for configuration selection.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from common import (
    EMBEDDINGS,
    EVIDENCE,
    ROOT,
    dump_json,
    json_sha256,
    load_json,
)
from eval_common import (
    COHORTS_DIR,
    bm25_score_matrix,
    bootstrap_ci,
    candidate_recall_at_k,
    cosine_scores,
    query_metrics,
    unit_rows,
)

from relate.model import RelateError, RelationProjection
from relate.semantic_ids import (
    HierarchicalCodebook,
    ResidualQuantizer,
    SemanticID,
    fit_hierarchical_codebook,
    fit_residual_quantizer,
)
from relate.transformations import fit_pca

BUDGET_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00)
ADAPTIVE_FRACTIONS = (0.02, 0.05, 0.10, 0.20)
H_SIZES = (6, 6, 6)
R_SIZES = (8, 8, 8)
A_CODE_CAP = 400


@dataclass
class View:
    name: str
    split: str
    cohort: dict
    fit_ids: list[str]
    fit_vectors: np.ndarray
    catalogue_ids: list[str]
    catalogue_vectors: np.ndarray
    query_ids: list[str]
    query_vectors: np.ndarray
    query_catalogue_indices: list[int | None]
    catalogue_texts: list[str]
    query_texts: list[str]
    qrels: list[dict[str, float]]
    metadata: dict
    fit_coords: np.ndarray | None = None
    catalogue_coords: np.ndarray | None = None


def _rows(ids: list[str], index: dict[str, int], matrix: np.ndarray) -> np.ndarray:
    return matrix[[index[item_id] for item_id in ids]]


def _norm_rows(matrix: np.ndarray) -> np.ndarray:
    return unit_rows(matrix)


def build_view(cohort_name: str, split: str) -> View:
    cohort = load_json(COHORTS_DIR / f"{cohort_name}.json")
    arrays, manifest = _load_embedding_arrays(cohort_name)
    keys = manifest["keys"]
    if cohort_name == "relate_diagnostic":
        item_ids = keys["items"]
        query_ids_all = keys["queries"]
        item_index = {item_id: i for i, item_id in enumerate(item_ids)}
        query_index = {query_id: i for i, query_id in enumerate(query_ids_all)}
        item_vectors = arrays["items"]
        query_vectors_all = arrays["queries"]
        fit_ids = list(cohort["fit_item_ids"])
        if split == "validation":
            catalogue_ids = list(cohort["validation_catalogue_item_ids"])
            queries = cohort["validation_queries"]
        elif split == "test":
            catalogue_ids = list(cohort["test_catalogue_item_ids"])
            queries = cohort["test_queries"]
        else:
            raise ValueError(split)
        query_ids = [q["query_id"] for q in queries]
        qrels = [dict(q["qrels"]) for q in queries]
        metadata = {
            "cohort": cohort_name,
            "split": split,
            "fit_count": len(fit_ids),
            "catalogue_count": len(catalogue_ids),
            "query_count": len(query_ids),
            "source_manifest_sha256": load_json(EVIDENCE / "manifests" / f"{cohort_name}.json")["manifest_sha256"],
        }
        return View(
            name=cohort_name,
            split=split,
            cohort=cohort,
            fit_ids=fit_ids,
            fit_vectors=_rows(fit_ids, item_index, item_vectors),
            catalogue_ids=catalogue_ids,
            catalogue_vectors=_rows(catalogue_ids, item_index, item_vectors),
            query_ids=query_ids,
            query_vectors=_rows(query_ids, query_index, query_vectors_all),
            query_catalogue_indices=[None] * len(query_ids),
            catalogue_texts=[cohort["items"][i]["text"] for i in catalogue_ids],
            query_texts=[
                next(q["text"] for q in queries if q["query_id"] == qid)
                for qid in query_ids
            ],
            qrels=qrels,
            metadata=metadata,
        )
    if cohort_name == "scifact":
        doc_ids = keys["docs"]
        query_ids_all = keys["queries"]
        doc_index = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        query_index = {query_id: i for i, query_id in enumerate(query_ids_all)}
        doc_vectors = arrays["docs"]
        query_vectors_all = arrays["queries"]
        fit_ids = list(cohort["fit_doc_ids"])
        catalogue_ids = list(cohort["catalogue_doc_ids"])
        query_ids = list(cohort["validation_query_ids"] if split == "validation" else cohort["test_query_ids"])
        qrels = [dict(cohort["qrels"]["train" if split == "validation" else "test"][qid]) for qid in query_ids]
        metadata = {
            "cohort": cohort_name,
            "split": split,
            "fit_count": len(fit_ids),
            "catalogue_count": len(catalogue_ids),
            "query_count": len(query_ids),
            "source_manifest_sha256": load_json(EVIDENCE / "manifests" / f"{cohort_name}.json")["manifest_sha256"],
        }
        return View(
            name=cohort_name,
            split=split,
            cohort=cohort,
            fit_ids=fit_ids,
            fit_vectors=_rows(fit_ids, doc_index, doc_vectors),
            catalogue_ids=catalogue_ids,
            catalogue_vectors=_rows(catalogue_ids, doc_index, doc_vectors),
            query_ids=query_ids,
            query_vectors=_rows(query_ids, query_index, query_vectors_all),
            query_catalogue_indices=[None] * len(query_ids),
            catalogue_texts=[cohort["docs"][i]["text"] for i in catalogue_ids],
            query_texts=[cohort["queries"][qid] for qid in query_ids],
            qrels=qrels,
            metadata=metadata,
        )
    if cohort_name == "code_ast":
        function_ids = keys["functions"]
        function_index = {fid: i for i, fid in enumerate(function_ids)}
        vectors = arrays["functions"]
        fit_ids = list(cohort["fit_function_ids"])
        if split == "validation":
            catalogue_ids = list(cohort["validation_function_ids"])
        elif split == "test":
            catalogue_ids = list(cohort["test_function_ids"])
        else:
            raise ValueError(split)
        query_ids = list(catalogue_ids)
        coords = np.asarray(
            [
                [cohort["functions"][fid]["coords"][name] for name in cohort["relation_names"]]
                for fid in function_ids
            ],
            dtype=np.float64,
        )
        fit_coords = _rows(fit_ids, function_index, coords)
        catalogue_coords = _rows(catalogue_ids, function_index, coords)
        # Robust AST scaling is fit on train functions only, as for RELATE.
        median = np.median(fit_coords, axis=0)
        q25, q75 = np.percentile(fit_coords, (25.0, 75.0), axis=0)
        scale = np.maximum(q75 - q25, 1.0)
        scaled = (catalogue_coords - median) / scale
        qrels = []
        n = len(catalogue_ids)
        for row in range(n):
            distances = np.max(np.abs(scaled - scaled[row]), axis=1)
            distances[row] = np.inf
            order = sorted(
                range(n),
                key=lambda j: (float(distances[j]), catalogue_ids[j]),
            )[:10]
            qrels.append({catalogue_ids[j]: 1.0 for j in order if j != row})
        metadata = {
            "cohort": cohort_name,
            "split": split,
            "fit_count": len(fit_ids),
            "catalogue_count": len(catalogue_ids),
            "query_count": len(query_ids),
            "relation_names": list(cohort["relation_names"]),
            "ast_qrels_sha256": json_sha256(
                {query_id: rel for query_id, rel in zip(query_ids, qrels, strict=True)}
            ),
            "source_manifest_sha256": load_json(EVIDENCE / "manifests" / f"{cohort_name}.json")["manifest_sha256"],
        }
        return View(
            name=cohort_name,
            split=split,
            cohort=cohort,
            fit_ids=fit_ids,
            fit_vectors=_rows(fit_ids, function_index, vectors),
            catalogue_ids=catalogue_ids,
            catalogue_vectors=_rows(catalogue_ids, function_index, vectors),
            query_ids=query_ids,
            query_vectors=_rows(query_ids, function_index, vectors),
            query_catalogue_indices=[
                catalogue_ids.index(qid) for qid in query_ids
            ],
            catalogue_texts=[cohort["functions"][fid]["text"] for fid in catalogue_ids],
            query_texts=[cohort["functions"][fid]["text"] for fid in query_ids],
            qrels=qrels,
            metadata=metadata,
            fit_coords=fit_coords,
            catalogue_coords=catalogue_coords,
        )
    raise ValueError(cohort_name)


def build_cold_start_view(cohort_name: str, split: str) -> View | None:
    if cohort_name != "scifact" or split != "test":
        return None
    base = build_view(cohort_name, split)
    cohort = base.cohort
    arrays, manifest = _load_embedding_arrays(cohort_name)
    doc_ids = manifest["keys"]["docs"]
    doc_index = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    query_ids_all = manifest["keys"]["queries"]
    query_index = {query_id: i for i, query_id in enumerate(query_ids_all)}
    cold = cohort["cold_start"]
    catalogue_ids = list(cold["catalogue_doc_ids"])
    query_ids = list(cold["query_ids"])
    metadata = {
        **base.metadata,
        "split": "test_cold_start",
        "catalogue_count": len(catalogue_ids),
        "query_count": len(query_ids),
        "cold_start_only_positive_docs": len(catalogue_ids),
    }
    return View(
        name="scifact_cold_start",
        split="test",
        cohort=cohort,
        fit_ids=base.fit_ids,
        fit_vectors=base.fit_vectors,
        catalogue_ids=catalogue_ids,
        catalogue_vectors=_rows(catalogue_ids, doc_index, arrays["docs"]),
        query_ids=query_ids,
        query_vectors=_rows(query_ids, query_index, arrays["queries"]),
        query_catalogue_indices=[None] * len(query_ids),
        catalogue_texts=[cohort["docs"][i]["text"] for i in catalogue_ids],
        query_texts=[cohort["queries"][qid] for qid in query_ids],
        qrels=[dict(cold["qrels"][qid]) for qid in query_ids],
        metadata=metadata,
    )


def _load_embedding_arrays(name: str):
    manifest = load_json(EMBEDDINGS / f"{name}.manifest.json")
    with np.load(EMBEDDINGS / f"{name}.npz") as archive:
        arrays = {key: np.asarray(archive[key], dtype=np.float32) for key in archive.files}
    return arrays, manifest


# ---------------------------------------------------------------------------
# Encoders / representations


def _fit_or_load_codebook(
    kind: str,
    fit_vectors: np.ndarray,
    *,
    name: str,
    seed: int = 0,
    cache_name: str | None = None,
    relation_name: str = "",
    relation_projection_hash: str = "",
) -> tuple[object, float, bool]:
    cache_dir = ROOT / ".writer" / "sid02" / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_name = cache_name or f"{name}_{kind}_seed{seed}"
    path = cache_dir / f"{cache_name}.json"
    if kind == "H":
        if path.exists():
            return HierarchicalCodebook.load(path), 0.0, True
        started = time.perf_counter()
        book = fit_hierarchical_codebook(
            fit_vectors,
            source_space_hash=f"sid02:{name}:space",
            training_corpus_fingerprint=f"sid02:{name}:fit:{len(fit_vectors)}",
            codebook_sizes=H_SIZES,
            codebook_version="sid02-v1",
            seed=seed,
        )
        book.save(path)
        return book, time.perf_counter() - started, False
    if kind == "R":
        if path.exists():
            return ResidualQuantizer.load(path), 0.0, True
        started = time.perf_counter()
        book = fit_residual_quantizer(
            fit_vectors,
            source_space_hash=f"sid02:{name}:space",
            training_corpus_fingerprint=f"sid02:{name}:fit:{len(fit_vectors)}",
            codebook_sizes=R_SIZES,
            codebook_version="sid02-v1",
            seed=seed,
            relation_name=relation_name,
            relation_projection_hash=relation_projection_hash,
        )
        book.save(path)
        return book, time.perf_counter() - started, False
    raise ValueError(kind)


def _decode_codes(codebook, codes: np.ndarray) -> np.ndarray:
    ids = [SemanticID(codes=tuple(int(v) for v in row)) for row in codes]
    return np.asarray(codebook.decode(ids), dtype=np.float32)


@dataclass
class CodeView:
    name: str
    codebook: object
    codes_cat: np.ndarray
    codes_query: np.ndarray
    decoded_cat: np.ndarray
    decoded_query: np.ndarray
    recon_scores: np.ndarray
    fit_seconds: float
    loaded_from_cache: bool

    @property
    def length(self) -> int:
        return int(self.codes_cat.shape[1])


def _make_code_view(
    name: str,
    kind: str,
    fit_vectors: np.ndarray,
    catalogue_vectors: np.ndarray,
    query_vectors: np.ndarray,
    *,
    seed: int = 0,
    cache_suffix: str = "",
    relation_name: str = "",
    relation_projection_hash: str = "",
    projection: RelationProjection | None = None,
) -> CodeView:
    fit_input = projection.project(fit_vectors) if projection is not None else fit_vectors
    cat_input = projection.project(catalogue_vectors) if projection is not None else catalogue_vectors
    query_input = projection.project(query_vectors) if projection is not None else query_vectors
    book, fit_seconds, cached = _fit_or_load_codebook(
        kind,
        fit_input,
        name=name,
        seed=seed,
        cache_name=f"{name}_{kind}{cache_suffix}_seed{seed}",
        relation_name=relation_name,
        relation_projection_hash=relation_projection_hash,
    )
    codes_cat = np.asarray([item.codes for item in book.encode(cat_input)], dtype=np.int16)
    codes_query = np.asarray([item.codes for item in book.encode(query_input)], dtype=np.int16)
    decoded_cat = _decode_codes(book, codes_cat)
    decoded_query = _decode_codes(book, codes_query)
    from scipy.spatial.distance import cdist

    recon_scores = (-cdist(query_input, decoded_cat, metric="euclidean")).astype(np.float32)
    return CodeView(
        name=name,
        codebook=book,
        codes_cat=codes_cat,
        codes_query=codes_query,
        decoded_cat=decoded_cat,
        decoded_query=decoded_query,
        recon_scores=recon_scores,
        fit_seconds=fit_seconds,
        loaded_from_cache=cached,
    )


def _prefix_mask_pool(codes_cat: np.ndarray, query_codes: np.ndarray, depth: int, exclude: int | None) -> np.ndarray:
    mask = np.all(codes_cat[:, :depth] == query_codes[None, :depth], axis=1)
    if exclude is not None:
        mask[exclude] = False
    return np.flatnonzero(mask)


def _zscore_rows(matrix: np.ndarray) -> np.ndarray:
    mean = matrix.mean(axis=1, keepdims=True)
    std = matrix.std(axis=1, keepdims=True)
    return (matrix - mean) / np.maximum(std, 1e-9)


def _final_rank(pool: np.ndarray, row_scores: np.ndarray, k: int = 10) -> list[int]:
    if pool.size == 0:
        return []
    order = np.lexsort((pool, -row_scores[pool]))
    return [int(index) for index in pool[order[:k]]]


@dataclass
class MethodQueryData:
    ndcg: list[float]
    recall: list[float]
    mrr: list[float]
    hit1: list[float]
    hit5: list[float]
    hit10: list[float]
    cand_recall: list[float]
    pool_size: list[int]
    latency_ms: list[float]
    fallback: list[float]
    empty: list[float]


class Evaluator:
    def __init__(self, view: View):
        self.view = view
        self.q_count = len(view.query_ids)
        self.n_cat = len(view.catalogue_ids)
        self.results: dict[str, dict] = {}
        self.arrays: dict[str, dict[str, np.ndarray]] = {}
        self.codebooks: dict[str, CodeView] = {}
        self.relation_projection: RelationProjection | None = None
        self.relation_scores: np.ndarray | None = None
        self.score_matrices: dict[str, np.ndarray] = {}
        self.fit_seconds: dict[str, float] = {}

    def prepare(self) -> None:
        view = self.view
        fit_vecs = _norm_rows(view.fit_vectors)
        cat_vecs = _norm_rows(view.catalogue_vectors)
        query_vecs = _norm_rows(view.query_vectors)
        self.cat_vecs = cat_vecs
        self.query_vecs = query_vecs

        cosine = cosine_scores(query_vecs, cat_vecs)
        self.score_matrices["cosine"] = cosine

        pca = fit_pca(
            fit_vecs,
            output_dimensions=min(64, fit_vecs.shape[1]),
            source_space_hash=f"sid02:{view.name}:space",
            fit_corpus_hash=f"sid02:{view.name}:fit",
        )
        pca_cat = _norm_rows(pca.transform(cat_vecs).astype(np.float32))
        pca_query = _norm_rows(pca.transform(query_vecs).astype(np.float32))
        self.score_matrices["pca"] = (pca_query @ pca_cat.T).astype(np.float32)

        bm25 = bm25_score_matrix(view.catalogue_texts, view.query_texts)
        self.score_matrices["bm25"] = bm25
        self.score_matrices["hybrid_lexical_dense"] = (
            _zscore_rows(cosine) + _zscore_rows(bm25)
        ).astype(np.float32)

        # Primary general SIDs.
        for kind, key in (("H", "H"), ("R", "R")):
            code_view = _make_code_view(
                view.name, kind, fit_vecs, cat_vecs, query_vecs
            )
            self.codebooks[key] = code_view
            self.fit_seconds[key] = code_view.fit_seconds
            self.score_matrices[f"{key}_recon"] = code_view.recon_scores

        # Second seeds for multi-codebook candidate union.
        for kind, key in (("H", "H_seed1"), ("R", "R_seed1")):
            try:
                code_view = _make_code_view(
                    view.name, kind, fit_vecs, cat_vecs, query_vecs, seed=1
                )
                self.codebooks[key] = code_view
                self.fit_seconds[key] = code_view.fit_seconds
            except (RelateError, ValueError, RuntimeError, KeyError) as error:
                # record unavailable secondary config honestly
                self.fit_seconds[key] = -1.0
                print(f"WARN secondary seed failed for {key}: {error}")

        if view.name == "code_ast":
            assert view.fit_coords is not None and view.catalogue_coords is not None
            # Dict order is deterministic; convert to matrix in relation order.
            relation_names = tuple(view.cohort["relation_names"])
            fit_coords = np.asarray(
                [[view.cohort["functions"][fid]["coords"][name] for name in relation_names] for fid in view.fit_ids],
                dtype=np.float64,
            )
            projection = RelationProjection.fit(
                fit_vecs,
                fit_coords,
                alpha=1.0,
                relation_names=relation_names,
            )
            self.relation_projection = projection
            proj_cat = projection.project(cat_vecs)
            proj_query = projection.project(query_vecs)
            cheb = np.max(
                np.abs(proj_query[:, None, :] - proj_cat[None, :, :]),
                axis=2,
            )
            self.score_matrices["relation"] = (-cheb).astype(np.float32)
            # Relation-projected SID representation.
            from relate.semantic_ids.relation import relation_projection_hash

            relation_view = _make_code_view(
                view.name,
                "R",
                fit_vecs,
                cat_vecs,
                query_vecs,
                cache_suffix="_RP",
                relation_name="ast_structure",
                relation_projection_hash=relation_projection_hash(projection),
                projection=projection,
            )
            self.codebooks["RP"] = relation_view
            self.fit_seconds["RP"] = relation_view.fit_seconds
            self.score_matrices["RP_recon"] = relation_view.recon_scores
            # Record relation projection identity hash for provenance.
            self.relation_projection_hash = relation_projection_hash(projection)

    def _exclude_for_query(self, q_index: int) -> int | None:
        return self.view.query_catalogue_indices[q_index]

    def _other_count(self, q_index: int) -> int:
        return self.n_cat - (1 if self._exclude_for_query(q_index) is not None else 0)

    def evaluate_pool_method(
        self,
        name: str,
        *,
        label: str,
        representation: str,
        budget_fraction: float | None,
        pool_generator,
        final_score_matrix: np.ndarray | None = None,
        extra: dict | None = None,
    ) -> None:
        data = MethodQueryData([], [], [], [], [], [], [], [], [], [], [])
        for q_index in range(self.q_count):
            exclude = self._exclude_for_query(q_index)
            started = time.perf_counter()
            pool, fallback = pool_generator(q_index, exclude)
            pool = np.asarray(pool, dtype=np.int64)
            if exclude is not None and pool.size:
                pool = pool[pool != exclude]
            pool = np.unique(pool)
            score_row = (
                self.score_matrices[final_score_matrix][q_index]
                if final_score_matrix is not None
                else self.score_matrices.get(
                    f"{representation}_recon", self.score_matrices["H_recon"]
                )[q_index]
            )
            ranked_indices = _final_rank(pool, score_row)
            latency_ms = (time.perf_counter() - started) * 1000.0
            ranked_ids = [self.view.catalogue_ids[j] for j in ranked_indices]
            pool_ids = [self.view.catalogue_ids[j] for j in pool]
            metrics = query_metrics(ranked_ids, self.view.qrels[q_index], k=10)
            data.ndcg.append(metrics["ndcg"])
            data.recall.append(metrics["recall"])
            data.mrr.append(metrics["mrr"])
            data.hit1.append(metrics["hit1"])
            data.hit5.append(metrics["hit5"])
            data.hit10.append(metrics["hit10"])
            data.cand_recall.append(candidate_recall_at_k(pool_ids, self.view.qrels[q_index], k=10))
            data.pool_size.append(len(pool))
            data.latency_ms.append(latency_ms)
            data.fallback.append(float(fallback))
            data.empty.append(1.0 if not ranked_indices else 0.0)
        self._store(name, label, representation, budget_fraction, data, extra)

    def evaluate_top_budget(
        self,
        name: str,
        *,
        label: str,
        representation: str,
        score_key: str,
        budget_fraction: float,
        final_score_key: str | None = None,
        extra: dict | None = None,
    ) -> None:
        scores = self.score_matrices[score_key]
        final_scores = self.score_matrices[final_score_key or score_key]
        data = MethodQueryData([], [], [], [], [], [], [], [], [], [], [])

        def pool_generator(q_index: int, exclude: int | None):
            budget = max(1, math.ceil(budget_fraction * self._other_count(q_index)))
            row = scores[q_index].copy()
            if exclude is not None:
                row[exclude] = -np.inf
            budget = min(budget, self._other_count(q_index))
            if budget >= row.size:
                pool = np.flatnonzero(np.isfinite(row))
            else:
                order = np.argpartition(-row, budget - 1)[:budget]
                order = order[np.isfinite(row[order])]
                pool = order
            return pool, 0

        # Reuse the common loop but final ranking uses specified score matrix.
        for q_index in range(self.q_count):
            exclude = self._exclude_for_query(q_index)
            started = time.perf_counter()
            pool, fallback = pool_generator(q_index, exclude)
            pool = np.asarray(pool, dtype=np.int64)
            if exclude is not None and pool.size:
                pool = pool[pool != exclude]
            ranked_indices = _final_rank(pool, final_scores[q_index])
            latency_ms = (time.perf_counter() - started) * 1000.0
            ranked_ids = [self.view.catalogue_ids[j] for j in ranked_indices]
            pool_ids = [self.view.catalogue_ids[j] for j in pool]
            metrics = query_metrics(ranked_ids, self.view.qrels[q_index], k=10)
            data.ndcg.append(metrics["ndcg"])
            data.recall.append(metrics["recall"])
            data.mrr.append(metrics["mrr"])
            data.hit1.append(metrics["hit1"])
            data.hit5.append(metrics["hit5"])
            data.hit10.append(metrics["hit10"])
            data.cand_recall.append(candidate_recall_at_k(pool_ids, self.view.qrels[q_index], k=10))
            data.pool_size.append(len(pool))
            data.latency_ms.append(latency_ms)
            data.fallback.append(float(fallback))
            data.empty.append(1.0 if not ranked_indices else 0.0)
        self._store(name, label, representation, budget_fraction, data, extra)

    def _store(
        self,
        name: str,
        label: str,
        representation: str,
        budget_fraction: float | None,
        data: MethodQueryData,
        extra: dict | None,
    ) -> None:
        arrays = {
            "ndcg": np.asarray(data.ndcg),
            "recall": np.asarray(data.recall),
            "mrr": np.asarray(data.mrr),
            "hit1": np.asarray(data.hit1),
            "hit5": np.asarray(data.hit5),
            "hit10": np.asarray(data.hit10),
            "candidate_recall": np.asarray(data.cand_recall),
            "pool_size": np.asarray(data.pool_size),
            "latency_ms": np.asarray(data.latency_ms),
            "fallback": np.asarray(data.fallback),
            "empty": np.asarray(data.empty),
        }
        self.arrays[name] = arrays
        mean_values = lambda key: float(arrays[key].mean())
        latency = arrays["latency_ms"]
        mean_other = float(
            np.mean(
                [
                    self.n_cat - (1 if item is not None else 0)
                    for item in self.view.query_catalogue_indices
                ]
            )
        )
        mean_pool = mean_values("pool_size")
        mean_fraction = mean_pool / max(1.0, mean_other)
        self.results[name] = {
            "label": label,
            "representation": representation,
            "budget_fraction_target": budget_fraction,
            "queries": self.q_count,
            "catalogue_size": self.n_cat,
            "metrics": {
                "ndcg_at_10": mean_values("ndcg"),
                "recall_at_10": mean_values("recall"),
                "mrr_at_10": mean_values("mrr"),
                "hit_at_1": mean_values("hit1"),
                "hit_at_5": mean_values("hit5"),
                "hit_at_10": mean_values("hit10"),
                "candidate_recall_at_10": mean_values("candidate_recall"),
                "mean_pool_size": mean_pool,
                "mean_candidate_fraction": mean_fraction,
                "candidate_reduction_ratio": 1.0 - mean_fraction,
                "empty_result_rate": mean_values("empty"),
                "mean_fallbacks": mean_values("fallback"),
                "fallback_rate": float(np.mean(arrays["fallback"] > 0)),
                "latency_ms_mean": float(latency.mean()),
                "latency_ms_p50": float(np.percentile(latency, 50)),
                "latency_ms_p95": float(np.percentile(latency, 95)),
            },
            "ndcg_ci": bootstrap_ci(arrays["ndcg"], n_boot=2000),
            "recall_ci": bootstrap_ci(arrays["recall"], n_boot=2000),
            "extra": extra or {},
        }

    def add_paired_batch(
        self,
        comparisons: list[tuple[str, str, str | None]],
        *,
        n_boot: int = 10_000,
    ) -> None:
        """Efficient paired query bootstrap shared across candidate methods."""
        valid = [
            (candidate, baseline, label or baseline)
            for candidate, baseline, label in comparisons
            if candidate in self.arrays
            and baseline in self.arrays
            and candidate in self.results
        ]
        if not valid or self.q_count == 0:
            return
        rng = np.random.default_rng(20261220)
        indices = rng.integers(
            0, self.q_count, size=(n_boot, self.q_count), dtype=np.int32
        )
        from scipy import sparse

        rows = np.repeat(np.arange(n_boot, dtype=np.int32), self.q_count)
        cols = indices.ravel()
        data = np.full(rows.size, 1.0 / float(self.q_count), dtype=np.float32)
        indicator = sparse.csr_matrix(
            (data, (rows, cols)), shape=(n_boot, self.q_count), dtype=np.float32
        )
        by_baseline: dict[str, list[tuple[str, str]]] = {}
        for candidate, baseline, label in valid:
            by_baseline.setdefault(baseline, []).append((candidate, label))
        for baseline, candidates in by_baseline.items():
            for metric in ("ndcg", "recall", "candidate_recall"):
                base = self.arrays[baseline][metric].astype(np.float32)
                diffs = np.vstack(
                    [
                        self.arrays[candidate][metric].astype(np.float32) - base
                        for candidate, _ in candidates
                    ]
                )
                # indicator (B, N) @ diffs.T (N, M) -> bootstrap mean differences (B, M)
                all_means = (indicator @ diffs.T).T.astype(np.float32)
                for row, (candidate, label) in enumerate(candidates):
                    entry = self.results[candidate].setdefault("paired", {}).setdefault(label, {
                        "candidate": candidate,
                        "baseline": baseline,
                    })
                    means = all_means[row]
                    diff = diffs[row]
                    entry[f"{metric}_at_10" if metric != "ndcg" else "ndcg_at_10"] = {
                        "n": self.q_count,
                        "mean": float(diff.mean()),
                        "ci_low": float(np.quantile(means, 0.025)),
                        "ci_high": float(np.quantile(means, 0.975)),
                        "candidate_mean": float(self.arrays[candidate][metric].mean()),
                        "baseline_mean": float(base.mean()),
                        "win_count": int(np.sum(diff > 0)),
                        "loss_count": int(np.sum(diff < 0)),
                        "tie_count": int(np.sum(diff == 0)),
                    }


def _rules_for_view(view: View) -> list[str]:
    # evaluation rules are fixed in protocol
    return ["main"]


def run_cohort_split(cohort: str, split: str, *, include_cold: bool = True) -> dict:
    view = build_view(cohort, split)
    evaluator = Evaluator(view)
    evaluator.prepare()
    eval_methods(evaluator)

    output = {
        "cohort": cohort,
        "split": split,
        "metadata": {
            **view.metadata,
            "codebook_fit_seconds": evaluator.fit_seconds,
            "encoder_configs": {
                "H": {"algorithm": "hierarchical_kmeans", "sizes": list(H_SIZES), "seed": 0},
                "R": {"algorithm": "residual_quantization", "sizes": list(R_SIZES), "seed": 0},
            },
        },
        "methods": evaluator.results,
    }
    if cohort == "code_ast":
        output["metadata"]["relation_projection_hash"] = evaluator.relation_projection_hash
        output["cold_start_note"] = "writer test repository is unseen by codebook and relation projection fit"
    if include_cold and cohort == "scifact" and split == "test":
        cold_view = build_cold_start_view(cohort, split)
        if cold_view is not None:
            cold_eval = Evaluator(cold_view)
            cold_eval.prepare()
            eval_methods(cold_eval, cold=True)
            output["cold_start"] = {
                "metadata": {
                    **cold_view.metadata,
                    "codebook_fit_seconds": cold_eval.fit_seconds,
                },
                "methods": cold_eval.results,
            }
            output["metadata"]["cold_start_note"] = "102 test-only docs excluded from codebook fit; distinct from main catalogue"
    return output


def eval_methods(e: Evaluator, *, cold: bool = False) -> None:
    view = e.view
    n = e.n_cat
    # --- Conventional baselines
    e.evaluate_top_budget("A_random_full", label="random hash baseline", representation="none", score_key="cosine", budget_fraction=1.0)
    # Replace random via direct evaluation for exact A baseline.
    e.results.pop("A_random_full")
    e.arrays.pop("A_random_full")
    data = MethodQueryData([], [], [], [], [], [], [], [], [], [], [])
    from eval_common import pseudo_random_scores

    for q_index in range(e.q_count):
        started = time.perf_counter()
        scores = pseudo_random_scores(view.query_ids[q_index], view.catalogue_ids)
        exclude = e._exclude_for_query(q_index)
        if exclude is not None:
            scores[exclude] = -np.inf
        indices = np.argsort(-scores, kind="stable")[:10]
        latency = (time.perf_counter() - started) * 1000.0
        ranked_ids = [view.catalogue_ids[int(j)] for j in indices]
        metrics = query_metrics(ranked_ids, view.qrels[q_index], k=10)
        for key, val in (("ndcg", metrics["ndcg"]), ("recall", metrics["recall"]), ("mrr", metrics["mrr"]), ("hit1", metrics["hit1"]), ("hit5", metrics["hit5"]), ("hit10", metrics["hit10"])):
            getattr(data, key).append(val)
        data.cand_recall.append(candidate_recall_at_k([view.catalogue_ids[j] for j in range(n)], view.qrels[q_index], k=10))
        data.pool_size.append(n - (1 if exclude is not None else 0))
        data.latency_ms.append(latency)
        data.fallback.append(0.0)
        data.empty.append(1.0 if len(ranked_ids) == 0 else 0.0)
    e._store("A_random_full", "deterministic pseudo-random baseline", "none", 1.0, data, {})

    e.evaluate_top_budget("B_cosine_100", label="exhaustive native cosine", representation="native", score_key="cosine", budget_fraction=1.0)
    e.evaluate_top_budget("D_pca_100", label="PCA-64 compression cosine", representation="pca64", score_key="pca", budget_fraction=1.0)
    e.evaluate_top_budget("BM25_100", label="BM25 lexical", representation="bm25", score_key="bm25", budget_fraction=1.0)
    e.evaluate_top_budget("HybridLexDense_100", label="z-scored BM25 + cosine fusion", representation="hybrid", score_key="hybrid_lexical_dense", budget_fraction=1.0)
    if view.name == "code_ast":
        e.evaluate_top_budget("C_relation_100", label="continuous RELATE relation projection (Chebyshev)", representation="relation", score_key="relation", budget_fraction=1.0)

    # --- Budget-controlled conventional baselines and semantic reconstruction
    for frac in (0.05, 0.10, 0.20, 0.30, 0.50, 0.75):
        tag = round(frac * 100)
        e.evaluate_top_budget(f"B_cosine_{tag}", label=f"cosine top {tag}%", representation="native", score_key="cosine", budget_fraction=frac)
        e.evaluate_top_budget(f"D_pca_{tag}", label=f"PCA-64 cosine top {tag}%", representation="pca64", score_key="pca", budget_fraction=frac)
        e.evaluate_top_budget(f"BM25_{tag}", label=f"BM25 top {tag}%", representation="bm25", score_key="bm25", budget_fraction=frac)
        e.evaluate_top_budget(f"HybridLexDense_{tag}", label=f"lexical+dense top {tag}%", representation="hybrid", score_key="hybrid_lexical_dense", budget_fraction=frac)
        for key in (["H", "R"] + (["RP"] if view.name == "code_ast" else [])):
            e.evaluate_top_budget(
                f"{key}_recon_top_{tag}",
                label=f"{key} codebook-aware reconstruction top {tag}%",
                representation=key,
                score_key=f"{key}_recon",
                budget_fraction=frac,
            )
        # Full-budget (100%) reconstruction ranking is part of the budget curve.
        # Conventional full-budget equivalents already exist as *_100 baselines.
    for key in (["H", "R"] + (["RP"] if view.name == "code_ast" else [])):
        e.evaluate_top_budget(
            f"{key}_recon_top_100",
            label=f"{key} codebook-aware reconstruction over full catalogue",
            representation=key,
            score_key=f"{key}_recon",
            budget_fraction=1.0,
        )

    # --- Semantic prefix and adaptive methods
    def prefix_pool_generator(cv: CodeView, depth: int):
        def generator(q_index: int, exclude: int | None):
            qcodes = cv.codes_query[q_index]
            return _prefix_mask_pool(cv.codes_cat, qcodes, depth, exclude), 0
        return generator

    def adaptive_generator(cv: CodeView, fraction: float):
        def generator(q_index: int, exclude: int | None):
            qcodes = cv.codes_query[q_index]
            other = e._other_count(q_index)
            target = max(1, math.ceil(fraction * other))
            depth = cv.length
            fallbacks = 0
            pool = _prefix_mask_pool(cv.codes_cat, qcodes, depth, exclude)
            while len(pool) < target and depth > 1:
                depth -= 1
                fallbacks += 1
                pool = _prefix_mask_pool(cv.codes_cat, qcodes, depth, exclude)
            return pool, fallbacks
        return generator

    def exact_generator(cv: CodeView):
        return prefix_pool_generator(cv, cv.length)

    def longest_prefix_generator(cv: CodeView):
        def generator(q_index: int, exclude: int | None):
            qcodes = cv.codes_query[q_index]
            depth = cv.length
            pool = _prefix_mask_pool(cv.codes_cat, qcodes, depth, exclude)
            fallbacks = 0
            while pool.size == 0 and depth > 1:
                depth -= 1
                fallbacks += 1
                pool = _prefix_mask_pool(cv.codes_cat, qcodes, depth, exclude)
            return pool, fallbacks
        return generator

    def multi_codebook_generator(cv0: CodeView, cv1: CodeView, depth: int):
        def generator(q_index: int, exclude: int | None):
            pool0 = _prefix_mask_pool(cv0.codes_cat, cv0.codes_query[q_index], depth, exclude)
            pool1 = _prefix_mask_pool(cv1.codes_cat, cv1.codes_query[q_index], depth, exclude)
            return np.union1d(pool0, pool1), 1
        return generator

    def multi_prefix_generator(cv: CodeView):
        def generator(q_index: int, exclude: int | None):
            book = cv.codebook
            qcodes = cv.codes_query[q_index]
            if isinstance(book, HierarchicalCodebook):
                centroids = book.levels[0][0][1]
            else:
                centroids = book.stages[0]
            qvec = e.query_vecs[q_index]
            dist = np.linalg.norm(centroids - qvec[None, :], axis=1)
            top2 = np.argsort(dist, kind="stable")[:2]
            first = top2[0]
            second = top2[1]
            mask = (
                ((cv.codes_cat[:, 0] == first) | (cv.codes_cat[:, 0] == second))
                & (cv.codes_cat[:, 1] == qcodes[1])
            )
            if exclude is not None:
                mask[exclude] = False
            return np.flatnonzero(mask), 1
        return generator

    def neighbor_generator(cv: CodeView, fraction: float):
        def generator(q_index: int, exclude: int | None):
            qcodes = cv.codes_query[q_index]
            other = e._other_count(q_index)
            target = max(1, math.ceil(fraction * other))
            own = _prefix_mask_pool(cv.codes_cat, qcodes, 2, exclude)
            pool = own
            fallbacks = 0
            if len(pool) < target and cv.length >= 2:
                parent_mask = cv.codes_cat[:, 0] == qcodes[0]
                if exclude is not None:
                    parent_mask[exclude] = False
                parent_indices = np.flatnonzero(parent_mask)
                siblings = []
                for sibling_code in np.unique(cv.codes_cat[parent_indices, 1]):
                    if sibling_code == qcodes[1]:
                        continue
                    idx = parent_indices[cv.codes_cat[parent_indices, 1] == sibling_code]
                    if idx.size:
                        centroid = cv.decoded_cat[idx].mean(axis=0)
                        distance = float(np.linalg.norm(centroid - e.query_vecs[q_index]))
                        siblings.append((distance, int(sibling_code), idx))
                siblings.sort(key=lambda item: (item[0], item[1]))
                added = {int(v) for v in pool}
                for _, _, idx in siblings:
                    if len(pool) >= target:
                        break
                    new = [int(v) for v in idx if int(v) not in added]
                    if new:
                        pool = np.concatenate([pool, np.asarray(new, dtype=np.int64)])
                        added.update(new)
                        fallbacks += 1
            return pool, fallbacks
        return generator

    def recon_expand_generator(cv: CodeView, fraction: float, base_depth: int | None = None):
        def generator(q_index: int, exclude: int | None):
            qcodes = cv.codes_query[q_index]
            other = e._other_count(q_index)
            target = max(1, math.ceil(fraction * other))
            depth = cv.length if base_depth is None else base_depth
            pool = _prefix_mask_pool(cv.codes_cat, qcodes, depth, exclude)
            fallbacks = 0
            if len(pool) < target:
                in_pool = np.zeros(n, dtype=bool)
                in_pool[pool] = True
                if exclude is not None:
                    in_pool[exclude] = True
                score = cv.recon_scores[q_index].copy()
                score[in_pool] = -np.inf
                need = target - len(pool)
                if need > 0:
                    order = np.argpartition(-score, min(need, n - 1) - 1)[:need]
                    order = order[np.isfinite(score[order])]
                    pool = np.concatenate([pool, order])
                    fallbacks = 1
            return pool, fallbacks
        return generator

    def union_cosine_generator(cv: CodeView, fraction: float):
        def generator(q_index: int, exclude: int | None):
            qcodes = cv.codes_query[q_index]
            semantic = _prefix_mask_pool(cv.codes_cat, qcodes, 2, exclude)
            other = e._other_count(q_index)
            budget = max(1, math.ceil(fraction * other))
            row = e.score_matrices["cosine"][q_index].copy()
            if exclude is not None:
                row[exclude] = -np.inf
            if budget >= row.size:
                cosine_pool = np.flatnonzero(np.isfinite(row))
            else:
                cosine_pool = np.argpartition(-row, budget - 1)[:budget]
                cosine_pool = cosine_pool[np.isfinite(row[cosine_pool])]
            return np.union1d(semantic, cosine_pool), 1
        return generator

    for key in (["H", "R"] + (["RP"] if view.name == "code_ast" else [])):
        cv = e.codebooks[key]
        code_len = cv.length
        e.evaluate_pool_method(f"{key}_exact", label=f"{key} exact semantic address", representation=key, budget_fraction=None, pool_generator=exact_generator(cv))
        e.evaluate_pool_method(
            f"{key}_longest_prefix",
            label=f"{key} longest existing prefix",
            representation=key,
            budget_fraction=None,
            pool_generator=longest_prefix_generator(cv),
        )
        for depth in range(1, code_len + 1):
            e.evaluate_pool_method(
                f"{key}_prefix_d{depth}",
                label=f"{key} fixed prefix depth {depth}",
                representation=key,
                budget_fraction=None,
                pool_generator=prefix_pool_generator(cv, depth),
            )
        for frac in ADAPTIVE_FRACTIONS:
            tag = round(frac * 100)
            e.evaluate_pool_method(
                f"{key}_adaptive_f{tag}",
                label=f"{key} adaptive prefix target {tag}%",
                representation=key,
                budget_fraction=frac,
                pool_generator=adaptive_generator(cv, frac),
            )
            e.evaluate_pool_method(
                f"{key}_recon_expand_f{tag}",
                label=f"{key} exact bucket + reconstruction expansion target {tag}%",
                representation=key,
                budget_fraction=frac,
                pool_generator=recon_expand_generator(cv, frac),
                extra={"full_candidate_scan_for_expansion": True},
            )
            if key in ("H", "R"):
                e.evaluate_pool_method(
                    f"{key}_neighbor_f{tag}",
                    label=f"{key} neighbor branch expansion target {tag}%",
                    representation=key,
                    budget_fraction=frac,
                    pool_generator=neighbor_generator(cv, frac),
                )
        if key in ("H", "R"):
            e.evaluate_pool_method(
                f"{key}_multi_prefix",
                label=f"{key} top-2 first-code prefixes",
                representation=key,
                budget_fraction=None,
                pool_generator=multi_prefix_generator(cv),
            )
            second = e.codebooks.get(f"{key}_seed1")
            if second is not None:
                e.evaluate_pool_method(
                    f"{key}_multi_codebook_d2",
                    label=f"{key} union of seed-0 and seed-1 depth-2 prefixes",
                    representation=key,
                    budget_fraction=None,
                    pool_generator=multi_codebook_generator(cv, second, 2),
                )
        for frac in (0.05, 0.10, 0.20, 0.30, 0.50, 0.75):
            tag = round(frac * 100)
            e.evaluate_pool_method(
                f"{key}_hybrid_union_{tag}",
                label=f"{key} depth-2 prefix union cosine top {tag}%, ranked by cosine",
                representation=key,
                budget_fraction=frac,
                pool_generator=union_cosine_generator(cv, frac),
                final_score_matrix="cosine",
            )
        # Rerank variants: fixed depth-2 prefix and adaptive 5% prefix.
        for base_name, generator_fn, extra in (
            ("prefix_d2", prefix_pool_generator(cv, 2), {}),
            ("adaptive_f5", adaptive_generator(cv, 0.05), {}),
        ):
            e.evaluate_pool_method(
                f"{key}_{base_name}_rerank_cosine",
                label=f"{key} {base_name} + cosine rerank",
                representation=key,
                budget_fraction=0.05 if base_name == "adaptive_f5" else None,
                pool_generator=generator_fn,
                final_score_matrix="cosine",
            )
            if view.name == "code_ast":
                e.evaluate_pool_method(
                    f"{key}_{base_name}_rerank_relation",
                    label=f"{key} {base_name} + continuous RELATE rerank",
                    representation=key,
                    budget_fraction=0.05 if base_name == "adaptive_f5" else None,
                    pool_generator=generator_fn,
                    final_score_matrix="relation",
                )

    # Paired comparisons against quality reference and key semantic baselines.
    comparisons = [(name, "B_cosine_100", None) for name in e.results]
    if view.name == "code_ast":
        comparisons.extend((name, "C_relation_100", None) for name in e.results)
        comparisons.extend(
            [
                ("RP_adaptive_f5", "R_adaptive_f5", None),
                ("RP_adaptive_f10", "R_adaptive_f10", None),
                ("RP_adaptive_f20", "R_adaptive_f20", None),
                ("RP_prefix_d1", "R_prefix_d1", None),
                ("RP_prefix_d2", "R_prefix_d2", None),
                ("RP_recon_expand_f5", "R_recon_expand_f5", None),
                ("RP_recon_top_10", "R_recon_top_10", None),
                ("RP_recon_top_100", "R_recon_top_100", None),
                ("R_adaptive_f10_rerank_relation", "R_adaptive_f10", None),
                ("RP_adaptive_f5_rerank_relation", "RP_adaptive_f5", None),
                ("RP_adaptive_f10_rerank_relation", "RP_adaptive_f10", None),
                ("RP_adaptive_f5_rerank_relation", "R_adaptive_f5_rerank_relation", None),
                ("RP_adaptive_f10_rerank_relation", "R_adaptive_f10_rerank_relation", None),
                ("RP_adaptive_f10_rerank_relation", "C_relation_100", None),
            ]
        )
    # Encoder comparison RQ vs hierarchical at matched method names.
    for suffix in (
        "prefix_d1",
        "prefix_d2",
        "prefix_d3",
        "adaptive_f5",
        "adaptive_f10",
        "recon_expand_f5",
        "recon_top_10",
        "recon_top_100",
        "hybrid_union_10",
        "prefix_d2_rerank_cosine",
        "adaptive_f5_rerank_cosine",
    ):
        comparisons.append((f"R_{suffix}", f"H_{suffix}", "R_vs_H"))
    # Adaptive recovery comparisons.
    for key in (["H", "R"] + (["RP"] if view.name == "code_ast" else [])):
        for frac in (5, 10, 20):
            comparisons.append((f"{key}_adaptive_f{frac}", f"{key}_prefix_d1", "adaptive_vs_prefix_d1"))
            comparisons.append((f"{key}_adaptive_f{frac}", f"{key}_prefix_d2", "adaptive_vs_prefix_d2"))
            comparisons.append((f"{key}_recon_expand_f{frac}", f"{key}_prefix_d2", "recon_expand_vs_prefix_d2"))
        comparisons.append((f"{key}_prefix_d2_rerank_cosine", f"{key}_prefix_d2", "rerank_vs_prefix_d2"))
        if view.name == "code_ast":
            comparisons.append((f"{key}_prefix_d2_rerank_relation", f"{key}_prefix_d2", "rerank_vs_prefix_d2"))
            comparisons.append((f"{key}_prefix_d2_rerank_relation", f"{key}_prefix_d2_rerank_cosine", "relation_vs_cosine_rerank"))
    e.add_paired_batch(comparisons)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["relate_diagnostic", "scifact", "code_ast", "all"], default="all")
    parser.add_argument("--split", choices=["validation", "test", "both"], default="both")
    args = parser.parse_args(argv)
    cohorts = ["relate_diagnostic", "scifact", "code_ast"] if args.cohort == "all" else [args.cohort]
    splits = ["validation", "test"] if args.split == "both" else [args.split]
    out_dir = EVIDENCE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cohort in cohorts:
        for split in splits:
            print(f"=== {cohort} / {split} ===", flush=True)
            output = run_cohort_split(cohort, split)
            path = out_dir / f"{cohort}_{split}.json"
            dump_json(path, output)
            print(f"wrote {path} methods={len(output['methods'])}", flush=True)
            if "cold_start" in output:
                cold = output["cold_start"]
                dump_json(out_dir / f"{cohort}_cold_start.json", {"cohort": cohort, "split": "cold_start", **cold})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
