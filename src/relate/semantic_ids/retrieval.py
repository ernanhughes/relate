"""Catalogue resolution and candidate retrieval strategies.

The catalogue and codebook are caller-supplied artifacts. Eligibility is
supplied by the caller and is never inferred here. A retrieval result contains
candidate references only: no acceptance, compatibility verdict or permission.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

import numpy as np
import numpy.typing as npt

from relate.model import RelateError, RelationProjection
from relate.relations.base import Relation
from relate.semantic_ids.catalogue import (
    CatalogueNamespace,
    PrefixTrie,
    SemanticCatalogue,
    validate_query_codes,
)
from relate.semantic_ids.contracts import (
    SemanticAddress,
    SemanticIDError,
    SemanticRetrievalCandidate,
    SemanticRetrievalResult,
)

Eligibility = Collection[str] | Callable[[str], bool] | None
RerankScoreFn = Callable[[SemanticRetrievalCandidate], "float | None"]


def _is_eligible(item_id: str, eligible: Eligibility) -> bool:
    if eligible is None:
        return True
    if callable(eligible):
        return bool(eligible(item_id))
    if isinstance(eligible, (str, bytes)):
        raise SemanticIDError("eligibility must be a collection of ids or a predicate")
    try:
        return item_id in eligible
    except TypeError:
        raise SemanticIDError(
            "eligibility must be a collection of ids or a predicate"
        ) from None


def _base_result(
    *,
    strategy: str,
    status: str,
    representation_id: str,
    codebook_id: str = "",
    codebook_version: str = "",
    catalogue: SemanticCatalogue | None = None,
    namespace: CatalogueNamespace | None = None,
    reason: str = "",
    metadata: dict | None = None,
) -> SemanticRetrievalResult:
    return SemanticRetrievalResult(
        strategy=strategy,
        status=status,
        representation_id=representation_id,
        codebook_id=codebook_id,
        codebook_version=codebook_version,
        catalogue_id=catalogue.catalogue_id if catalogue is not None else "",
        catalogue_version=(
            namespace.catalogue_version if namespace is not None else ""
        ),
        reason=reason,
        metadata=dict(metadata or {}),
    )


def _resolve_namespace(
    catalogue: SemanticCatalogue,
    *,
    representation_id: str,
    codebook_id: str,
    codebook_version: str,
    strategy: str,
    metadata: dict | None = None,
) -> tuple[CatalogueNamespace | None, SemanticRetrievalResult | None]:
    namespace = catalogue.namespace(representation_id)
    if namespace is None:
        return None, _base_result(
            strategy=strategy,
            status="unknown_representation",
            representation_id=representation_id,
            codebook_id=codebook_id,
            codebook_version=codebook_version,
            catalogue=catalogue,
            reason="no catalogue namespace for this representation identity",
            metadata=metadata,
        )
    representation = namespace.representation
    if (
        codebook_id != representation.codebook_id
        or codebook_version != representation.codebook_version
    ):
        return None, _base_result(
            strategy=strategy,
            status="incompatible_codebook",
            representation_id=representation_id,
            codebook_id=codebook_id,
            codebook_version=codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="address codebook identity/version does not match catalogue namespace",
            metadata=metadata,
        )
    if namespace.status != "active":
        return None, _base_result(
            strategy=strategy,
            status="retired_codebook",
            representation_id=representation_id,
            codebook_id=codebook_id,
            codebook_version=codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="catalogue namespace is retired",
            metadata=metadata,
        )
    return namespace, None


def _candidate_from_entry(
    entry: Any,
    *,
    rank: int,
    score: float | None = None,
    matched_prefix_length: int | None = None,
) -> SemanticRetrievalCandidate:
    return SemanticRetrievalCandidate(
        item_id=entry.item_id,
        address=entry.address,
        rank=rank,
        score=score,
        matched_prefix_length=matched_prefix_length,
        metadata=dict(entry.metadata),
    )


def _public_candidate(candidate: SemanticRetrievalCandidate, *, rank: int, score: float | None = None) -> SemanticRetrievalCandidate:
    return SemanticRetrievalCandidate(
        item_id=candidate.item_id,
        address=candidate.address,
        rank=rank,
        score=candidate.score if score is None else score,
        matched_prefix_length=candidate.matched_prefix_length,
        metadata=dict(candidate.metadata),
    )


def exact_lookup(
    catalogue: SemanticCatalogue,
    address: SemanticAddress,
    *,
    eligible: Eligibility = None,
    strategy: str = "exact",
) -> SemanticRetrievalResult:
    """Resolve one full address. Collisions are returned as explicit ambiguity."""
    if not isinstance(catalogue, SemanticCatalogue):
        raise SemanticIDError("catalogue must be a SemanticCatalogue")
    if not isinstance(address, SemanticAddress):
        raise SemanticIDError("address must be a SemanticAddress")
    metadata = {"lookup": "exact"}
    namespace, error = _resolve_namespace(
        catalogue,
        representation_id=address.representation_id,
        codebook_id=address.codebook_id,
        codebook_version=address.codebook_version,
        strategy=strategy,
        metadata=metadata,
    )
    if error is not None:
        return error
    assert namespace is not None
    try:
        validate_query_codes(namespace, address.codes, require_full=True)
    except SemanticIDError as issue:
        return _base_result(
            strategy=strategy,
            status="invalid_address",
            representation_id=address.representation_id,
            codebook_id=address.codebook_id,
            codebook_version=address.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason=str(issue),
            metadata=metadata,
        )
    if not namespace.entries:
        return _base_result(
            strategy=strategy,
            status="empty_catalogue",
            representation_id=address.representation_id,
            codebook_id=address.codebook_id,
            codebook_version=address.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="catalogue namespace has no entries",
            metadata=metadata,
        )

    exact = [
        entry
        for entry in namespace.entries
        if entry.address.codes == address.codes
    ]
    active = [entry for entry in exact if entry.state == "active"]
    if not active:
        if exact:
            return _base_result(
                strategy=strategy,
                status="retired_entry",
                representation_id=address.representation_id,
                codebook_id=address.codebook_id,
                codebook_version=address.codebook_version,
                catalogue=catalogue,
                namespace=namespace,
                reason="all catalogue entries at this address are retired",
                metadata=metadata,
            )
        return _base_result(
            strategy=strategy,
            status="unknown_address",
            representation_id=address.representation_id,
            codebook_id=address.codebook_id,
            codebook_version=address.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="no catalogue entry has this address",
            metadata=metadata,
        )

    matched = len(active)
    eligible_entries = [
        entry for entry in active if _is_eligible(entry.item_id, eligible)
    ]
    filtered = matched - len(eligible_entries)
    if not eligible_entries:
        return SemanticRetrievalResult(
            strategy=strategy,
            status="no_eligible_candidates",
            representation_id=address.representation_id,
            codebook_id=address.codebook_id,
            codebook_version=address.codebook_version,
            catalogue_id=catalogue.catalogue_id,
            catalogue_version=namespace.catalogue_version,
            matched_before_eligibility=matched,
            filtered_ineligible=filtered,
            reason="matching items exist but none satisfies caller eligibility",
            metadata=metadata,
        )

    eligible_entries.sort(key=lambda entry: entry.item_id)
    candidates = tuple(
        _candidate_from_entry(
            entry,
            rank=index,
            matched_prefix_length=len(address.codes),
        )
        for index, entry in enumerate(eligible_entries, start=1)
    )
    ambiguous = len(candidates) > 1
    return SemanticRetrievalResult(
        strategy=strategy,
        status="ambiguous" if ambiguous else "resolved",
        representation_id=address.representation_id,
        codebook_id=address.codebook_id,
        codebook_version=address.codebook_version,
        catalogue_id=catalogue.catalogue_id,
        catalogue_version=namespace.catalogue_version,
        candidates=candidates,
        matched_before_eligibility=matched,
        filtered_ineligible=filtered,
        ambiguous=ambiguous,
        reason=(
            f"address resolves to {len(candidates)} eligible canonical items"
            if ambiguous
            else ""
        ),
        metadata=metadata,
    )


def prefix_lookup(
    catalogue: SemanticCatalogue,
    query: SemanticAddress,
    *,
    eligible: Eligibility = None,
    min_prefix_length: int = 1,
    strategy: str = "longest_prefix",
) -> SemanticRetrievalResult:
    """Return active entries sharing the longest existing prefix with query."""
    if not isinstance(catalogue, SemanticCatalogue):
        raise SemanticIDError("catalogue must be a SemanticCatalogue")
    if not isinstance(query, SemanticAddress):
        raise SemanticIDError("query must be a SemanticAddress")
    if (
        not isinstance(min_prefix_length, int)
        or isinstance(min_prefix_length, bool)
        or min_prefix_length <= 0
    ):
        raise SemanticIDError("min_prefix_length must be a positive integer")
    metadata = {
        "lookup": "longest_prefix",
        "min_prefix_length": min_prefix_length,
        "query_code_length": len(query.codes),
    }
    namespace, error = _resolve_namespace(
        catalogue,
        representation_id=query.representation_id,
        codebook_id=query.codebook_id,
        codebook_version=query.codebook_version,
        strategy=strategy,
        metadata=metadata,
    )
    if error is not None:
        return error
    assert namespace is not None
    try:
        validate_query_codes(namespace, query.codes, require_full=False)
    except SemanticIDError as issue:
        return _base_result(
            strategy=strategy,
            status="invalid_address",
            representation_id=query.representation_id,
            codebook_id=query.codebook_id,
            codebook_version=query.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason=str(issue),
            metadata=metadata,
        )
    if not namespace.entries:
        return _base_result(
            strategy=strategy,
            status="empty_catalogue",
            representation_id=query.representation_id,
            codebook_id=query.codebook_id,
            codebook_version=query.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="catalogue namespace has no entries",
            metadata=metadata,
        )

    matched_length, indices = PrefixTrie(namespace).deepest_prefix(query.codes)
    if matched_length < min_prefix_length:
        return _base_result(
            strategy=strategy,
            status="unknown_prefix",
            representation_id=query.representation_id,
            codebook_id=query.codebook_id,
            codebook_version=query.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason=(
                "no catalogue entry shares a prefix of at least "
                f"{min_prefix_length} code(s); deepest match was {matched_length}"
            ),
            metadata=metadata,
        )
    if matched_length == 0:
        return _base_result(
            strategy=strategy,
            status="unknown_prefix",
            representation_id=query.representation_id,
            codebook_id=query.codebook_id,
            codebook_version=query.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="no catalogue entry shares the first code",
            metadata=metadata,
        )

    matched_entries = [namespace.entries[index] for index in indices]
    active = [entry for entry in matched_entries if entry.state == "active"]
    if not active:
        return _base_result(
            strategy=strategy,
            status="retired_entry",
            representation_id=query.representation_id,
            codebook_id=query.codebook_id,
            codebook_version=query.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="all entries sharing the longest prefix are retired",
            metadata=metadata,
        )

    matched = len(active)
    eligible_entries = [
        entry for entry in active if _is_eligible(entry.item_id, eligible)
    ]
    filtered = matched - len(eligible_entries)
    if not eligible_entries:
        return SemanticRetrievalResult(
            strategy=strategy,
            status="no_eligible_candidates",
            representation_id=query.representation_id,
            codebook_id=query.codebook_id,
            codebook_version=query.codebook_version,
            catalogue_id=catalogue.catalogue_id,
            catalogue_version=namespace.catalogue_version,
            matched_before_eligibility=matched,
            filtered_ineligible=filtered,
            reason="prefix matches exist but none satisfies caller eligibility",
            metadata=metadata,
        )

    eligible_entries.sort(key=lambda entry: (entry.item_id, entry.address.codes))
    candidates = tuple(
        _candidate_from_entry(
            entry,
            rank=index,
            matched_prefix_length=matched_length,
        )
        for index, entry in enumerate(eligible_entries, start=1)
    )
    return SemanticRetrievalResult(
        strategy=strategy,
        status="resolved",
        representation_id=query.representation_id,
        codebook_id=query.codebook_id,
        codebook_version=query.codebook_version,
        catalogue_id=catalogue.catalogue_id,
        catalogue_version=namespace.catalogue_version,
        candidates=candidates,
        matched_before_eligibility=matched,
        filtered_ineligible=filtered,
        metadata={**metadata, "matched_prefix_length": matched_length},
    )


def codebook_aware_lookup(
    catalogue: SemanticCatalogue,
    query_embedding: npt.ArrayLike,
    codebook: Any,
    *,
    k: int = 10,
    eligible: Eligibility = None,
) -> SemanticRetrievalResult:
    """Rank active entries by distance between reconstruction and query vector."""
    if not isinstance(catalogue, SemanticCatalogue):
        raise SemanticIDError("catalogue must be a SemanticCatalogue")
    if not hasattr(codebook, "representation"):
        raise SemanticIDError("codebook must expose a semantic representation identity")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise SemanticIDError("k must be a positive integer")
    representation = codebook.representation
    metadata = {"lookup": "codebook_aware", "distance": "euclidean_reconstruction", "k": k}
    namespace, error = _resolve_namespace(
        catalogue,
        representation_id=representation.representation_id,
        codebook_id=representation.codebook_id,
        codebook_version=representation.codebook_version,
        strategy="codebook_aware",
        metadata=metadata,
    )
    if error is not None:
        return error
    assert namespace is not None
    if namespace.representation != representation:
        return _base_result(
            strategy="codebook_aware",
            status="incompatible_codebook",
            representation_id=representation.representation_id,
            codebook_id=representation.codebook_id,
            codebook_version=representation.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="codebook representation identity differs from catalogue namespace",
            metadata=metadata,
        )
    query = np.asarray(query_embedding, dtype=np.float64)
    if query.ndim != 1 or query.shape[0] != codebook.dimensions:
        raise SemanticIDError("query embedding dimensions do not match codebook")
    if not np.isfinite(query).all():
        raise SemanticIDError("query embedding must contain only finite values")

    active = [entry for entry in namespace.entries if entry.state == "active"]
    if not namespace.entries:
        return _base_result(
            strategy="codebook_aware",
            status="empty_catalogue",
            representation_id=representation.representation_id,
            codebook_id=representation.codebook_id,
            codebook_version=representation.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="catalogue namespace has no entries",
            metadata=metadata,
        )
    if not active:
        return _base_result(
            strategy="codebook_aware",
            status="no_candidates",
            representation_id=representation.representation_id,
            codebook_id=representation.codebook_id,
            codebook_version=representation.codebook_version,
            catalogue=catalogue,
            namespace=namespace,
            reason="catalogue namespace has no active entries",
            metadata=metadata,
        )

    matched = len(active)
    eligible_entries = [
        entry for entry in active if _is_eligible(entry.item_id, eligible)
    ]
    filtered = matched - len(eligible_entries)
    if not eligible_entries:
        return SemanticRetrievalResult(
            strategy="codebook_aware",
            status="no_eligible_candidates",
            representation_id=representation.representation_id,
            codebook_id=representation.codebook_id,
            codebook_version=representation.codebook_version,
            catalogue_id=catalogue.catalogue_id,
            catalogue_version=namespace.catalogue_version,
            matched_before_eligibility=matched,
            filtered_ineligible=filtered,
            reason="active entries exist but none satisfies caller eligibility",
            metadata=metadata,
        )

    reconstructed = codebook.decode([entry.address.semantic_id for entry in eligible_entries])
    distances = np.linalg.norm(reconstructed - query[None, :], axis=1)
    order = sorted(
        range(len(eligible_entries)),
        key=lambda index: (
            float(distances[index]),
            eligible_entries[index].item_id,
            eligible_entries[index].address.codes,
        ),
    )[:k]
    candidates = tuple(
        _candidate_from_entry(
            eligible_entries[index],
            rank=rank,
            score=float(-distances[index]) if distances[index] != 0.0 else 0.0,
        )
        for rank, index in enumerate(order, start=1)
    )
    return SemanticRetrievalResult(
        strategy="codebook_aware",
        status="resolved",
        representation_id=representation.representation_id,
        codebook_id=representation.codebook_id,
        codebook_version=representation.codebook_version,
        catalogue_id=catalogue.catalogue_id,
        catalogue_version=namespace.catalogue_version,
        candidates=candidates,
        matched_before_eligibility=matched,
        filtered_ineligible=filtered,
        metadata={**metadata, "candidate_pool": len(active)},
    )


def rerank_result(
    result: SemanticRetrievalResult,
    score_fn: RerankScoreFn,
    *,
    strategy: str | None = None,
    k: int | None = None,
) -> SemanticRetrievalResult:
    """Reorder only the candidates already returned; never adds new candidates.

    ``score_fn`` returns a finite higher-is-better score, or ``None`` to exclude
    that candidate from this rerank. Exclusion is counted in metadata.
    """
    if not isinstance(result, SemanticRetrievalResult):
        raise SemanticIDError("result must be a SemanticRetrievalResult")
    if not callable(score_fn):
        raise SemanticIDError("score_fn must be callable")
    if k is not None and (
        not isinstance(k, int) or isinstance(k, bool) or k <= 0
    ):
        raise SemanticIDError("k must be a positive integer or None")
    resolved_strategy = strategy or f"{result.strategy}+rerank"
    base_metadata = {
        **result.metadata,
        "reranked_from": len(result.candidates),
        "reranker": str(getattr(score_fn, "scorer_id", "")),
    }
    if not result.candidates:
        return SemanticRetrievalResult(
            strategy=resolved_strategy,
            status=result.status,
            representation_id=result.representation_id,
            codebook_id=result.codebook_id,
            codebook_version=result.codebook_version,
            catalogue_id=result.catalogue_id,
            catalogue_version=result.catalogue_version,
            candidates=(),
            matched_before_eligibility=result.matched_before_eligibility,
            filtered_ineligible=result.filtered_ineligible,
            ambiguous=result.ambiguous,
            reason=result.reason,
            metadata={**base_metadata, "rerank_skipped": 0},
        )

    scored: list[tuple[float, SemanticRetrievalCandidate]] = []
    skipped = 0
    for candidate in result.candidates:
        value = score_fn(candidate)
        if value is None:
            skipped += 1
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SemanticIDError("reranker returned a non-numeric score")
        score = float(value)
        if not np.isfinite(score):
            raise SemanticIDError("reranker returned a non-finite score")
        scored.append((score, candidate))
    if not scored:
        return SemanticRetrievalResult(
            strategy=resolved_strategy,
            status="no_candidates",
            representation_id=result.representation_id,
            codebook_id=result.codebook_id,
            codebook_version=result.codebook_version,
            catalogue_id=result.catalogue_id,
            catalogue_version=result.catalogue_version,
            candidates=(),
            matched_before_eligibility=result.matched_before_eligibility,
            filtered_ineligible=result.filtered_ineligible,
            ambiguous=False,
            reason="reranker produced no usable candidate scores",
            metadata={**base_metadata, "rerank_skipped": skipped},
        )

    scored.sort(
        key=lambda item: (
            -item[0],
            item[1].item_id,
            item[1].address.codes,
            item[1].matched_prefix_length or 0,
        )
    )
    limit = len(scored) if k is None else min(k, len(scored))
    candidates = tuple(
        _public_candidate(candidate, rank=rank, score=score)
        for rank, (score, candidate) in enumerate(scored[:limit], start=1)
    )
    return SemanticRetrievalResult(
        strategy=resolved_strategy,
        status=result.status if result.status in ("resolved", "ambiguous") else "resolved",
        representation_id=result.representation_id,
        codebook_id=result.codebook_id,
        codebook_version=result.codebook_version,
        catalogue_id=result.catalogue_id,
        catalogue_version=result.catalogue_version,
        candidates=candidates,
        matched_before_eligibility=result.matched_before_eligibility,
        filtered_ineligible=result.filtered_ineligible,
        ambiguous=result.ambiguous,
        reason=result.reason if result.ambiguous else "",
        metadata={**base_metadata, "rerank_skipped": skipped},
    )


def prefix_then_rerank(
    catalogue: SemanticCatalogue,
    query: SemanticAddress,
    *,
    score_fn: RerankScoreFn,
    eligible: Eligibility = None,
    min_prefix_length: int = 1,
    k: int | None = None,
    strategy: str = "prefix+rerank",
) -> SemanticRetrievalResult:
    """Longest-prefix candidate generation followed by caller-supplied reranking."""
    candidate_result = prefix_lookup(
        catalogue,
        query,
        eligible=eligible,
        min_prefix_length=min_prefix_length,
        strategy="longest_prefix",
    )
    return rerank_result(candidate_result, score_fn, strategy=strategy, k=k)


def _validate_embedding_map(
    query_embedding: npt.ArrayLike,
    vectors_by_item: dict[str, npt.ArrayLike] | Collection[str],
) -> tuple[np.ndarray, dict[str, npt.ArrayLike]]:
    query = np.asarray(query_embedding, dtype=np.float64)
    if query.ndim != 1 or query.shape[0] == 0:
        raise RelateError("query embedding must be a non-empty vector")
    if not np.isfinite(query).all():
        raise RelateError("query embedding must contain only finite values")
    if not isinstance(vectors_by_item, dict):
        raise SemanticIDError("vectors_by_item must map canonical item ids to embeddings")
    return query, vectors_by_item


def cosine_reranker(
    query_embedding: npt.ArrayLike,
    vectors_by_item: dict[str, npt.ArrayLike],
):
    """Create a cosine-similarity scorer over canonical item embeddings."""
    query, vectors = _validate_embedding_map(query_embedding, vectors_by_item)
    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        raise RelateError("cosine reranking needs a non-zero query embedding")

    def score(candidate: SemanticRetrievalCandidate) -> float | None:
        raw = vectors.get(candidate.item_id)
        if raw is None:
            return None
        vector = np.asarray(raw, dtype=np.float64)
        if vector.shape != query.shape or not np.isfinite(vector).all():
            raise RelateError("candidate embedding shape/finiteness does not match query")
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return None
        return float(np.clip(np.dot(query, vector) / (query_norm * norm), -1.0, 1.0))

    score.scorer_id = "cosine_reranker"  # type: ignore[attr-defined]
    return score


def relation_reranker(
    relation: Relation | RelationProjection,
    query_embedding: npt.ArrayLike,
    vectors_by_item: dict[str, npt.ArrayLike],
):
    """RELATE Chebyshev preference over caller-supplied canonical embeddings."""
    query, vectors = _validate_embedding_map(query_embedding, vectors_by_item)
    projection = relation.projection if isinstance(relation, Relation) else relation
    if not isinstance(projection, RelationProjection):
        raise SemanticIDError("relation reranking needs a Relation or RelationProjection")
    source = projection.project(query)

    def score(candidate: SemanticRetrievalCandidate) -> float | None:
        raw = vectors.get(candidate.item_id)
        if raw is None:
            return None
        target = projection.project(np.asarray(raw, dtype=np.float64))
        return float(-np.max(np.abs(target - source)))

    score.scorer_id = "relation_chebyshev"  # type: ignore[attr-defined]
    return score


def evaluation_adapter(result: SemanticRetrievalResult) -> dict:
    """Stable JSON representation for evaluation manifests."""
    return {
        "result": result.to_dict(),
        "candidate_ids": [candidate.item_id for candidate in result.candidates],
        "candidate_count": len(result.candidates),
    }
