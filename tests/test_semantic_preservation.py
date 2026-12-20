from __future__ import annotations

import json

import numpy as np
import pytest

from relate import Observatory, RelateError, SpaceIdentity
from relate.evaluation import PreservationPolicy, Requirement
from relate.semantic_ids import (
    DiscreteVerdict,
    SemanticIDError,
    build_discrete_preservation_profile,
    code_statistics,
    direct_discrete_results,
    fit_hierarchical_codebook,
    fit_residual_quantizer,
    prefix_neighbor_recall,
    reconstructed_vector_results,
    reconstruction_metrics,
)


def _vectors() -> np.ndarray:
    rng = np.random.default_rng(7)
    centers = np.asarray(
        [[4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 4]],
        dtype=np.float64,
    )
    return np.vstack(
        [center + rng.normal(scale=0.15, size=(12, 4)) for center in centers]
    )


def _ids(count: int) -> list[str]:
    return [f"item-{index}" for index in range(count)]


def test_code_statistics_counts_collisions_utilisation_and_prefixes() -> None:
    codes = [(0, 0), (0, 1), (1, 0), (1, 0)]
    stats = code_statistics(codes, (2, 2))
    assert stats["n_items"] == 4
    assert stats["unique_addresses"] == 3
    assert stats["collision_count"] == 1
    assert stats["collision_rate"] == pytest.approx(0.25)
    assert stats["mean_utilization"] == pytest.approx(1.0)
    assert stats["by_position"][0]["used_codes"] == 2
    assert stats["by_position"][0]["normalized_entropy"] == pytest.approx(1.0)
    assert stats["by_position"][1]["used_codes"] == 2
    assert stats["by_position"][1]["max_bucket_fraction"] == pytest.approx(0.75)
    assert stats["prefixes"]["1"]["unique_prefixes"] == 2
    assert stats["prefixes"]["1"]["collision_rate"] == pytest.approx(0.5)
    assert stats["prefixes"]["1"]["max_bucket_size"] == 2
    assert stats["prefixes"]["2"]["unique_prefixes"] == 3
    assert stats["prefixes"]["2"]["max_bucket_size"] == 2

    single = code_statistics([(0,)], (4,))
    assert single["by_position"][0]["utilization"] == pytest.approx(0.25)
    assert single["by_position"][0]["normalized_entropy"] == pytest.approx(0.0)

    with pytest.raises(SemanticIDError, match="code sequence length"):
        code_statistics([(0,)], (2, 2))
    with pytest.raises(SemanticIDError, match="outside"):
        code_statistics([(0, 2)], (2, 2))
    with pytest.raises(SemanticIDError, match="non-negative"):
        code_statistics([(-1, 0)], (2, 2))
    with pytest.raises(SemanticIDError, match="at least one"):
        code_statistics([], (2, 2))
    with pytest.raises(SemanticIDError, match="non-empty two-dimensional"):
        code_statistics([0, 0], (2,))


def test_reconstruction_metrics_and_validation() -> None:
    original = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    same = reconstruction_metrics(original, original.copy())
    assert same["mse"] == 0.0
    assert same["rmse"] == 0.0
    assert same["mean_cosine_similarity"] == pytest.approx(1.0)
    zero = reconstruction_metrics(original, np.zeros_like(original))
    assert zero["mean_l2_distance"] == pytest.approx(1.0)
    assert zero["mean_cosine_similarity"] is None
    with pytest.raises(RelateError, match="equal-shape"):
        reconstruction_metrics(original, np.ones((2, 3)))
    with pytest.raises(RelateError, match="finite"):
        reconstruction_metrics(original, np.full_like(original, np.inf))
    with pytest.raises(RelateError, match="non-empty"):
        reconstruction_metrics(np.empty((0, 2)), np.empty((0, 2)))


def test_prefix_neighbor_recall_measures_prefix_alignment() -> None:
    vectors = np.asarray(
        [[1.0, 0.0], [1.0, 0.01], [0.0, 1.0], [0.01, 1.0]]
    )
    aligned = [(0, 1), (0, 1), (1, 0), (1, 0)]
    recall = prefix_neighbor_recall(vectors, aligned, k=1)
    assert recall == {1: 1.0, 2: 1.0}
    assert prefix_neighbor_recall(vectors, aligned, k=1, depths=[1]) == {1: 1.0}
    cross_aligned = [(0, 1), (1, 0), (0, 1), (1, 0)]
    assert prefix_neighbor_recall(vectors, cross_aligned, k=1) == {1: 0.0, 2: 0.0}

    twice = prefix_neighbor_recall(vectors, aligned, k=10)
    # k is bounded by n-1: one of the three neighbors shares the prefix.
    assert twice == {1: pytest.approx(1 / 3), 2: pytest.approx(1 / 3)}
    with pytest.raises(RelateError, match="same number of rows"):
        prefix_neighbor_recall(vectors, aligned[:3], k=1)
    with pytest.raises(RelateError, match="non-zero"):
        prefix_neighbor_recall(np.zeros((4, 2)), aligned, k=1)
    with pytest.raises(RelateError, match="out of range"):
        prefix_neighbor_recall(vectors, aligned, k=1, depths=[3])
    with pytest.raises(RelateError, match="unique"):
        prefix_neighbor_recall(vectors, aligned, k=1, depths=[1, 1])


def test_direct_discrete_profile_pass_fail_warn_and_insufficient() -> None:
    vectors = _vectors()
    book = fit_hierarchical_codebook(
        vectors,
        source_space_hash="space-v1",
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(4, 4, 2),
        codebook_version="v1",
        seed=5,
    )
    codes = book.encode(vectors)
    recall = prefix_neighbor_recall(vectors, codes, k=5)
    results = direct_discrete_results(codes, book.representation.codebook_sizes, prefix_recall=recall)
    assert any(r.capability == "codebook_utilization" for r in results)
    assert any(r.metric == "prefix_recall_mean" for r in results)
    assert any(r.metric == "collision_rate" for r in results)

    passing = PreservationPolicy(
        scope="direct_discrete_retrieval",
        requirements=(
            Requirement("codebook_utilization", "mean_utilization", "min_value", 0.5),
            Requirement("discrete_neighborhood", "prefix_recall_at_1", "min_value", 0.5),
            Requirement("discrete_identity", "collision_rate", "max_value", 1.0),
        ),
    )
    passing_profile = build_discrete_preservation_profile(
        representation_id=book.representation_id,
        source_space_hash="space-v1",
        reference_space_hash="space-v1",
        evaluation_kind="direct_discrete",
        encoder_id=book.representation.profile.encoder_id,
        results=results,
        policies=[passing],
        codebook_id=book.codebook_id,
        corpus_fingerprint="fit-v1",
    )
    assert passing_profile.usable_for("direct_discrete_retrieval")
    assert passing_profile.verdict_for("direct_discrete_retrieval").verdict == DiscreteVerdict.PASS
    assert "PASS" in passing_profile.explain("direct_discrete_retrieval")
    assert passing_profile.verdict_for("other") is None
    assert not passing_profile.usable_for("other")
    assert "INSUFFICIENT_EVIDENCE" in passing_profile.explain("other")

    failing = PreservationPolicy(
        scope="strict_discrete",
        requirements=(
            Requirement("discrete_identity", "collision_rate", "max_value", 0.1),
        ),
    )
    failing_profile = build_discrete_preservation_profile(
        representation_id=book.representation_id,
        source_space_hash="space-v1",
        reference_space_hash="space-v1",
        evaluation_kind="direct_discrete",
        encoder_id=book.representation.profile.encoder_id,
        results=results,
        policies=[failing],
    )
    assert not failing_profile.usable_for("strict_discrete")
    assert failing_profile.verdict_for("strict_discrete").verdict == DiscreteVerdict.FAIL
    assert failing_profile.verdict_for("strict_discrete").failed_capabilities == (
        "discrete_identity/collision_rate",
    )

    warning = PreservationPolicy(
        scope="advisory_only",
        requirements=(
            Requirement("discrete_identity", "collision_rate", "max_value", 1.0),
            Requirement("missing_capability", "metric", "min_value", 0.5, advisory=True),
        ),
    )
    warn_profile = build_discrete_preservation_profile(
        representation_id=book.representation_id,
        source_space_hash="space-v1",
        reference_space_hash="space-v1",
        evaluation_kind="direct_discrete",
        encoder_id=book.representation.profile.encoder_id,
        results=results,
        policies=[warning],
    )
    assert warn_profile.verdict_for("advisory_only").verdict == DiscreteVerdict.WARN
    assert not warn_profile.usable_for("advisory_only")

    missing = PreservationPolicy(
        scope="needs_measurement",
        requirements=(
            Requirement("discrete_neighborhood", "prefix_recall_at_9", "min_value", 0.5),
        ),
    )
    missing_profile = build_discrete_preservation_profile(
        representation_id=book.representation_id,
        source_space_hash="space-v1",
        reference_space_hash="space-v1",
        evaluation_kind="direct_discrete",
        encoder_id=book.representation.profile.encoder_id,
        results=results,
        policies=[missing],
    )
    verdict = missing_profile.verdict_for("needs_measurement")
    assert verdict.verdict == DiscreteVerdict.INSUFFICIENT_EVIDENCE
    assert verdict.missing_capabilities == ("discrete_neighborhood/prefix_recall_at_9",)

    serialized = json.loads(json.dumps(passing_profile.to_dict()))
    assert serialized["evaluation_kind"] == "direct_discrete"
    assert serialized["verdicts"][0]["verdict"] == "PASS"

    with pytest.raises(SemanticIDError, match="duplicate preservation result"):
        build_discrete_preservation_profile(
            representation_id="r", source_space_hash="s", reference_space_hash="s",
            evaluation_kind="direct_discrete", encoder_id="e",
            results=results + results[:1], policies=[passing],
        )
    with pytest.raises(SemanticIDError, match="at least one preservation policy"):
        build_discrete_preservation_profile(
            representation_id="r", source_space_hash="s", reference_space_hash="s",
            evaluation_kind="direct_discrete", encoder_id="e",
            results=results, policies=[],
        )
    with pytest.raises(SemanticIDError, match="unknown evaluation_kind"):
        build_discrete_preservation_profile(
            representation_id="r", source_space_hash="s", reference_space_hash="s",
            evaluation_kind="mixed", encoder_id="e",
            results=results, policies=[passing],
        )


def test_reconstructed_vector_profile_does_not_qualify_direct_discrete_retrieval() -> None:
    vectors = _vectors()
    ids = _ids(vectors.shape[0])
    quantizer = fit_residual_quantizer(
        vectors,
        source_space_hash="space-v1",
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(4, 4, 4),
        codebook_version="v1",
        seed=9,
    )
    codes = quantizer.encode(vectors)
    reconstructed = quantizer.decode(codes)
    metrics = reconstruction_metrics(vectors, reconstructed)
    assert metrics["mse"] > 0.0
    vector_results = reconstructed_vector_results(vectors, reconstructed, ids, k=5)
    vector_policy = PreservationPolicy(
        scope="reconstructed_vector_retrieval",
        requirements=(
            Requirement("reconstruction", "rmse", "max_value", 100.0),
            Requirement("representation_similarity", "cka", "min_value", -1.0),
            Requirement("neighborhood_structure", "overlap_at_5", "min_value", 0.0),
        ),
    )
    vector_profile = build_discrete_preservation_profile(
        representation_id=quantizer.representation_id,
        source_space_hash="space-v1",
        reference_space_hash="space-v1",
        evaluation_kind="reconstructed_vector",
        encoder_id=quantizer.representation.profile.encoder_id,
        results=vector_results,
        policies=[vector_policy],
        codebook_id=quantizer.codebook_id,
    )
    assert vector_profile.usable_for("reconstructed_vector_retrieval")
    # A reconstruction verdict is not a direct discrete-code verdict.
    assert not vector_profile.usable_for("direct_discrete_retrieval")
    assert vector_profile.verdict_for("direct_discrete_retrieval") is None

    # Direct discrete profile is built from its own categorical measurements.
    direct_results = direct_discrete_results(
        codes,
        quantizer.representation.codebook_sizes,
        prefix_recall=prefix_neighbor_recall(vectors, codes, k=5),
    )
    direct_policy = PreservationPolicy(
        scope="direct_discrete_retrieval",
        requirements=(
            Requirement("discrete_identity", "collision_rate", "max_value", 1.0),
            Requirement("discrete_neighborhood", "prefix_recall_at_1", "min_value", 0.0),
        ),
    )
    direct_profile = build_discrete_preservation_profile(
        representation_id=quantizer.representation_id,
        source_space_hash="space-v1",
        reference_space_hash="space-v1",
        evaluation_kind="direct_discrete",
        encoder_id=quantizer.representation.profile.encoder_id,
        results=direct_results,
        policies=[direct_policy],
    )
    assert direct_profile.usable_for("direct_discrete_retrieval")
    assert direct_profile.evaluation_kind == "direct_discrete"
    assert vector_profile.evaluation_kind == "reconstructed_vector"

    # A bad reconstruction can fail a reconstructed-vector policy; nothing here
    # turns that into a direct-discrete success or failure automatically.
    shuffled = vectors.copy()
    rng = np.random.default_rng(3)
    rng.shuffle(shuffled)
    bad_results = reconstructed_vector_results(vectors, shuffled, ids, k=5)
    strict_vector = PreservationPolicy(
        scope="strict_reconstruction",
        requirements=(
            Requirement("representation_similarity", "cka", "min_value", 0.95),
        ),
    )
    bad_profile = build_discrete_preservation_profile(
        representation_id=quantizer.representation_id,
        source_space_hash="space-v1",
        reference_space_hash="space-v1",
        evaluation_kind="reconstructed_vector",
        encoder_id=quantizer.representation.profile.encoder_id,
        results=bad_results,
        policies=[strict_vector],
    )
    assert not bad_profile.usable_for("strict_reconstruction")
    assert bad_profile.verdict_for("strict_reconstruction").verdict in (
        DiscreteVerdict.FAIL,
        DiscreteVerdict.INSUFFICIENT_EVIDENCE,
    )
    assert bad_profile.usable_scopes == ()
    assert "strict_reconstruction" in bad_profile.not_usable_for


def test_observatory_registers_semantic_lineage_and_evaluates_without_permission_transfer() -> None:
    vectors = _vectors()
    runtime = Observatory()
    native = runtime.register_space(SpaceIdentity(model="synthetic-sid", dimensions=4))
    derived = runtime.derive_transformation_space(
        parent=native,
        transformation_id="fixture-transform-1",
        parameters={"dimensions": 4},
        dimensions=4,
    )
    codebook = fit_hierarchical_codebook(
        vectors,
        source_space_hash=derived.space_hash,
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(4, 4),
        codebook_version="v1",
        seed=3,
    )
    registered = runtime.register_semantic_representation(codebook.representation)
    assert registered == codebook.representation
    assert runtime.semantic_representation(codebook.representation_id) == codebook.representation
    chain = runtime.lineage(codebook.representation_id)
    assert [record.kind for record in chain] == ["semantic_encoding", "transformation"]
    assert chain[0].parent_hash == derived.space_hash
    assert chain[0].transformation_id == codebook.codebook_id
    assert chain[1].space_hash == derived.space_hash
    assert chain[1].parent_hash == native.space_hash
    # Lineage carries no verdicts or authorization fields.
    assert not hasattr(chain[0], "usable_for")
    assert runtime.lineage("unknown") == ()

    codes = codebook.encode(vectors)
    results = direct_discrete_results(codes, codebook.representation.codebook_sizes)
    policy = PreservationPolicy(
        scope="direct_discrete_retrieval",
        requirements=(
            Requirement("discrete_identity", "collision_rate", "max_value", 1.0),
        ),
    )
    profile = runtime.evaluate_semantic_encoding(
        codebook.representation,
        evaluation_kind="direct_discrete",
        results=results,
        policies=[policy],
    )
    assert profile.usable_for("direct_discrete_retrieval")
    assert not profile.usable_for("reconstructed_vector_retrieval")
    assert profile.source_space_hash == derived.space_hash

    with pytest.raises(RelateError, match="unknown space_hash"):
        runtime.evaluate_semantic_encoding(
            codebook.representation,
            evaluation_kind="reconstructed_vector",
            results=results,
            policies=[policy],
            reference_space_hash="missing-space",
        )
    unregistered = fit_hierarchical_codebook(
        vectors,
        source_space_hash=derived.space_hash,
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(4, 4),
        codebook_version="v2",
        seed=4,
    )
    with pytest.raises(RelateError, match="registered before evaluation"):
        runtime.evaluate_semantic_encoding(
            unregistered.representation,
            evaluation_kind="direct_discrete",
            results=results,
            policies=[policy],
        )
    missing_source = fit_hierarchical_codebook(
        vectors,
        source_space_hash="missing-source-space",
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(4, 4),
        codebook_version="v1",
        seed=3,
    )
    with pytest.raises(RelateError, match="unknown space_hash"):
        runtime.register_semantic_representation(missing_source.representation)
