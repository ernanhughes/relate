"""Relation-projected codebooks over RELATE's existing linear projections."""

from __future__ import annotations

import numpy.typing as npt

from relate.model import RelateError, RelationProjection
from relate.relations.base import Relation
from relate.semantic_ids.contracts import SemanticIDError, canonical_json, hash_text
from relate.semantic_ids.hierarchical import (
    HierarchicalCodebook,
    fit_hierarchical_codebook,
)
from relate.semantic_ids.residual_quantization import (
    ResidualQuantizer,
    fit_residual_quantizer,
)


def relation_projection_hash(
    relation: Relation | RelationProjection,
) -> str:
    """Deterministic hash of the fitted projection parameters, excluding labels.

    ``RelationProjection`` does not persist its fit corpus fingerprint. The
    caller must still supply ``training_corpus_fingerprint`` to the codebook fit;
    this hash binds the fitted geometry, not the training data provenance.
    """
    if isinstance(relation, Relation):
        projection = relation.projection
    elif isinstance(relation, RelationProjection):
        projection = relation
    else:
        raise SemanticIDError("expected a Relation or RelationProjection")
    payload = {
        "coefficients": projection.coefficients.tolist(),
        "intercept": projection.intercept.tolist(),
        "relation_median": projection.relation_median.tolist(),
        "relation_scale": projection.relation_scale.tolist(),
        "embedding_mean": projection.embedding_mean.tolist(),
        "alpha": projection.alpha,
        "relation_names": list(projection.relation_names),
        "embedding_dimensions": projection.embedding_dimensions,
        "relation_dimensions": projection.relation_dimensions,
    }
    return hash_text(canonical_json(payload))


def fit_relation_codebook(
    relation: Relation | RelationProjection,
    embeddings: npt.ArrayLike,
    *,
    source_space_hash: str = "",
    relation_name: str = "",
    training_corpus_fingerprint: str,
    codebook_sizes: tuple[int, ...] | list[int],
    codebook_version: str,
    algorithm: str = "residual_quantization",
    seed: int = 0,
    max_iter: int = 100,
    tolerance: float = 1e-6,
    calibration_ref: str = "",
    preservation_ref: str = "",
) -> ResidualQuantizer | HierarchicalCodebook:
    """Fit a codebook on RELATE's relation-projected coordinates.

    ``source_space_hash`` identifies the native embedding space the projection
    consumes (not a fake hash of projected vectors). The relation name and
    fitted projection parameter hash are bound into the codebook identity.
    """
    if isinstance(relation, Relation):
        resolved_name = relation_name or relation.name
        resolved_space = source_space_hash or relation.space_hash
        projection = relation.projection
    elif isinstance(relation, RelationProjection):
        resolved_name = relation_name
        resolved_space = source_space_hash
        projection = relation
    else:
        raise SemanticIDError("expected a Relation or RelationProjection")
    if not resolved_name:
        raise SemanticIDError("relation_name is required for a bare RelationProjection")
    if not resolved_space:
        raise SemanticIDError("source_space_hash is required")
    projected = projection.project(embeddings)
    projection_hash = relation_projection_hash(relation)
    common = {
        "source_space_hash": resolved_space,
        "training_corpus_fingerprint": training_corpus_fingerprint,
        "codebook_sizes": codebook_sizes,
        "codebook_version": codebook_version,
        "seed": seed,
        "relation_name": resolved_name,
        "relation_projection_hash": projection_hash,
        "max_iter": max_iter,
        "tolerance": tolerance,
        "calibration_ref": calibration_ref,
        "preservation_ref": preservation_ref,
    }
    if algorithm == "residual_quantization":
        return fit_residual_quantizer(projected, **common)
    if algorithm == "hierarchical_kmeans":
        return fit_hierarchical_codebook(projected, **common)
    raise RelateError(f"unknown relation codebook algorithm: {algorithm}")
