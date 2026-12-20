"""Experimental discrete semantic representations and relation-aware addressing.

This package owns codebooks, semantic addresses, catalogue resolution and
discrete preservation measurement. It does not own canonical item identity,
continuous embedding spaces, permissions or execution authority.
"""

from relate.semantic_ids.catalogue import (
    CatalogueNamespace,
    PrefixTrie,
    SemanticCatalogue,
)
from relate.semantic_ids.contracts import (
    CatalogueEntry,
    SemanticAddress,
    SemanticCodebook,
    SemanticEncodingProfile,
    SemanticID,
    SemanticIDError,
    SemanticRepresentationIdentity,
    SemanticRetrievalCandidate,
    SemanticRetrievalResult,
)
from relate.semantic_ids.evaluation import (
    DiscretePreservationProfile,
    DiscreteScopeVerdict,
    DiscreteVerdict,
    build_discrete_preservation_profile,
    code_statistics,
    direct_discrete_results,
    prefix_neighbor_recall,
    reconstructed_geometry,
    reconstructed_vector_results,
    reconstruction_metrics,
)
from relate.semantic_ids.hierarchical import (
    HierarchicalCodebook,
    fit_hierarchical_codebook,
)
from relate.semantic_ids.relation import (
    fit_relation_codebook,
    relation_projection_hash,
)
from relate.semantic_ids.residual_quantization import (
    ResidualQuantizer,
    fit_residual_quantizer,
)
from relate.semantic_ids.retrieval import (
    codebook_aware_lookup,
    cosine_reranker,
    evaluation_adapter,
    exact_lookup,
    prefix_lookup,
    prefix_then_rerank,
    relation_reranker,
    rerank_result,
)

__all__ = [
    "CatalogueEntry",
    "CatalogueNamespace",
    "DiscretePreservationProfile",
    "DiscreteScopeVerdict",
    "DiscreteVerdict",
    "HierarchicalCodebook",
    "PrefixTrie",
    "ResidualQuantizer",
    "SemanticAddress",
    "SemanticCatalogue",
    "SemanticCodebook",
    "SemanticEncodingProfile",
    "SemanticID",
    "SemanticIDError",
    "SemanticRepresentationIdentity",
    "SemanticRetrievalCandidate",
    "SemanticRetrievalResult",
    "build_discrete_preservation_profile",
    "code_statistics",
    "codebook_aware_lookup",
    "cosine_reranker",
    "direct_discrete_results",
    "evaluation_adapter",
    "exact_lookup",
    "fit_hierarchical_codebook",
    "fit_relation_codebook",
    "fit_residual_quantizer",
    "prefix_lookup",
    "prefix_neighbor_recall",
    "prefix_then_rerank",
    "reconstructed_geometry",
    "reconstructed_vector_results",
    "reconstruction_metrics",
    "relation_projection_hash",
    "relation_reranker",
    "rerank_result",
]
