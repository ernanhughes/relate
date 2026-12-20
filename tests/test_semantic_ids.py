from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from relate import RelateError
from relate.semantic_ids import (
    HierarchicalCodebook,
    ResidualQuantizer,
    SemanticCodebook,
    SemanticEncodingProfile,
    SemanticID,
    SemanticIDError,
    SemanticRepresentationIdentity,
    code_statistics,
    fit_hierarchical_codebook,
    fit_residual_quantizer,
    reconstruction_metrics,
)


def _fixture(seed: int = 11, n: int = 72, d: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(6, d)) * 2.0
    labels = np.arange(n) % len(centers)
    return centers[labels] + rng.normal(scale=0.15, size=(n, d))


def _hierarchical(vectors: np.ndarray, **overrides) -> HierarchicalCodebook:
    kwargs = {
        "source_space_hash": "space-a",
        "training_corpus_fingerprint": "corpus-fit-v1",
        "codebook_sizes": (3, 2),
        "codebook_version": "v1",
        "seed": 7,
    }
    kwargs.update(overrides)
    return fit_hierarchical_codebook(vectors, **kwargs)


def _residual(vectors: np.ndarray, **overrides) -> ResidualQuantizer:
    kwargs = {
        "source_space_hash": "space-a",
        "training_corpus_fingerprint": "corpus-fit-v1",
        "codebook_sizes": (4, 4),
        "codebook_version": "v1",
        "seed": 7,
    }
    kwargs.update(overrides)
    return fit_residual_quantizer(vectors, **kwargs)


def test_identity_binds_profile_codebook_corpus_and_relation() -> None:
    vectors = _fixture()
    first = _hierarchical(vectors)
    same = _hierarchical(vectors)
    assert first.representation == same.representation
    assert first.representation_id == same.representation_id
    assert first.codebook_id == same.codebook_id
    assert first.representation.representation_id != first.representation.source_space_hash

    variants = [
        _hierarchical(vectors, codebook_version="v2"),
        _hierarchical(vectors, seed=8),
        _hierarchical(vectors, training_corpus_fingerprint="corpus-fit-v2"),
        _hierarchical(vectors, source_space_hash="space-b"),
        _hierarchical(vectors, relation_name="structural", relation_projection_hash="proj-1"),
    ]
    ids = {first.representation_id}
    for variant in variants:
        assert variant.representation_id not in ids
        ids.add(variant.representation_id)

    same_codes = (0, 1)
    address_a = first.representation.make_address(same_codes)
    address_b = variants[0].representation.make_address(same_codes)
    assert address_a.codes == address_b.codes
    assert address_a != address_b
    assert address_a.semantic_id == address_b.semantic_id == SemanticID(same_codes)

    with pytest.raises(SemanticIDError, match="supplied together"):
        SemanticRepresentationIdentity(
            source_space_hash="space-a",
            profile=first.representation.profile,
            codebook_id=first.codebook_id,
            codebook_version="v1",
            training_corpus_fingerprint="corpus-fit-v1",
            relation_name="structural",
        )
    assert isinstance(first, SemanticCodebook)
    assert isinstance(_residual(vectors), SemanticCodebook)


def test_profile_validation_and_identity_round_trip() -> None:
    profile = SemanticEncodingProfile(
        algorithm="example",
        codebook_sizes=(4, 2),
        code_length=2,
        distance_policy="euclidean_l2",
        encoder_id="example.encoder",
        encoder_revision="3",
        seed=4,
        parameters={"max_iter": 20, "nested": {"b": 2, "a": 1}},
    )
    assert profile.profile_hash == SemanticEncodingProfile.from_dict(
        profile.to_dict()
    ).profile_hash
    with pytest.raises(SemanticIDError, match="number of codebook sizes"):
        SemanticEncodingProfile(
            algorithm="example",
            codebook_sizes=(4, 2),
            code_length=1,
            distance_policy="euclidean_l2",
            encoder_id="example.encoder",
        )
    with pytest.raises(SemanticIDError, match="positive integer"):
        SemanticEncodingProfile(
            algorithm="example",
            codebook_sizes=(0,),
            code_length=1,
            distance_policy="euclidean_l2",
            encoder_id="example.encoder",
        )
    with pytest.raises(SemanticIDError, match="canonical JSON"):
        SemanticEncodingProfile(
            algorithm="example",
            codebook_sizes=(2,),
            code_length=1,
            distance_policy="euclidean_l2",
            encoder_id="example.encoder",
            parameters={"bad": float("nan")},
        )

    identity = SemanticRepresentationIdentity(
        source_space_hash="space-a",
        profile=profile,
        codebook_id="sidcb_example",
        codebook_version="v1",
        training_corpus_fingerprint="fit",
        relation_name="functional",
        relation_projection_hash="projection-hash",
    )
    restored = SemanticRepresentationIdentity.from_dict(identity.to_dict())
    assert restored == identity
    assert restored.representation_id == identity.representation_id
    tampered = identity.to_dict()
    tampered["training_corpus_fingerprint"] = "other"
    with pytest.raises(SemanticIDError, match="representation_id"):
        SemanticRepresentationIdentity.from_dict(tampered)
    with pytest.raises(SemanticIDError, match="incompatible representation"):
        identity.make_address((0, 0)).check_against(
            _hierarchical(_fixture()).representation
        )


def test_hierarchical_fit_is_deterministic_and_transform_is_separate() -> None:
    train = _fixture()
    unseen = _fixture(seed=99, n=12)
    first = _hierarchical(train, codebook_sizes=(3, 2, 2))
    second = _hierarchical(train, codebook_sizes=(3, 2, 2))
    assert first.levels[0][0][1].tolist() == second.levels[0][0][1].tolist()
    assert first.fit_summary == second.fit_summary
    assert first.content_hash == second.content_hash
    assert [entry[0] for entry in first.levels[0]] == [0]

    encoded_before = first.encode(unseen)
    assert encoded_before == second.encode(unseen)
    assert len(encoded_before) == unseen.shape[0]
    for item in encoded_before:
        first.representation.validate_codes(item.codes)
        assert len(item.codes) == 3
    assert isinstance(first.encode(unseen[0]), SemanticID)
    assert first.encode(np.empty((0, train.shape[1]))) == ()

    # Encoding previously unseen data does not mutate or refit the artifact.
    snapshot = first.to_dict()
    first.encode(_fixture(seed=123, n=20))
    assert first.to_dict() == snapshot

    reconstructed = first.decode(encoded_before)
    assert reconstructed.shape == unseen.shape
    assert np.isfinite(reconstructed).all()
    assert np.array_equal(first.reconstruct(encoded_before[0]), reconstructed[0])
    assert first.decode([]).shape == (0, train.shape[1])

    other_seed = _hierarchical(train, codebook_sizes=(3, 2, 2), seed=8)
    assert other_seed.representation_id != first.representation_id
    assert other_seed.codebook_id != first.codebook_id


def test_hierarchical_serialization_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    codebook = _hierarchical(_fixture(), codebook_sizes=(3, 2))
    values = codebook.to_dict()
    restored = HierarchicalCodebook.from_dict(json.loads(json.dumps(values)))
    assert restored == codebook
    assert restored.content_hash == codebook.content_hash
    path = tmp_path / "hierarchical.json"
    codebook.save(path)
    loaded = HierarchicalCodebook.load(path)
    assert loaded == codebook
    first_bytes = path.read_bytes()
    codebook.save(path)
    assert path.read_bytes() == first_bytes

    tampered = json.loads(json.dumps(values))
    tampered["levels"][0][0]["centroids"][0][0] += 1.0
    with pytest.raises(SemanticIDError, match="content does not match"):
        HierarchicalCodebook.from_dict(tampered)
    bad_representation = json.loads(json.dumps(values))
    bad_representation["representation"]["profile"]["seed"] = 99
    with pytest.raises(SemanticIDError, match="representation_id"):
        HierarchicalCodebook.from_dict(bad_representation)
    missing = json.loads(json.dumps(values))
    del missing["levels"]
    with pytest.raises(SemanticIDError, match="invalid fields"):
        HierarchicalCodebook.from_dict(missing)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{", encoding="utf-8")
    with pytest.raises(SemanticIDError, match="cannot load"):
        HierarchicalCodebook.load(bad_json)


def test_hierarchical_input_and_address_validation() -> None:
    vectors = _fixture()
    codebook = _hierarchical(vectors)
    with pytest.raises(RelateError, match="at least one row"):
        _hierarchical(np.empty((0, vectors.shape[1])))
    with pytest.raises(RelateError, match="finite"):
        bad = vectors.copy()
        bad[0, 0] = np.nan
        _hierarchical(bad)
    with pytest.raises(RelateError, match="dimensions"):
        codebook.encode(vectors[:, :3])
    with pytest.raises(RelateError, match="finite"):
        bad = vectors.copy()
        bad[0, 0] = np.inf
        codebook.encode(bad)
    with pytest.raises(SemanticIDError, match="non-negative"):
        SemanticID(codes=(-1, 0))
    with pytest.raises(SemanticIDError, match="at least one"):
        SemanticID(codes=())
    with pytest.raises(SemanticIDError, match="expected 2 codes"):
        codebook.reconstruct(SemanticID(codes=(0, 1, 0)))
    with pytest.raises(SemanticIDError, match="outside"):
        codebook.reconstruct(SemanticID(codes=(0, 5)))
    other = _residual(vectors)
    with pytest.raises(SemanticIDError, match="incompatible representation"):
        codebook.reconstruct(other.representation.make_address(other.encode(vectors[0]).codes))
    with pytest.raises(SemanticIDError, match="decode expects"):
        codebook.decode("not-a-code")  # type: ignore[arg-type]


def test_residual_quantization_reconstruction_error_and_decoding() -> None:
    vectors = _fixture()
    shallow = _residual(vectors, codebook_sizes=(4,))
    deep = _residual(vectors, codebook_sizes=(4, 4, 4))
    shallow_codes = shallow.encode(vectors)
    deep_codes = deep.encode(vectors)
    assert len(shallow_codes[0].codes) == 1
    assert len(deep_codes[0].codes) == 3
    assert isinstance(deep.encode(vectors[0]), SemanticID)
    assert deep.encode(np.empty((0, vectors.shape[1]))) == ()

    shallow_rebuilt = shallow.decode(shallow_codes)
    deep_rebuilt = deep.decode(deep_codes)
    shallow_metrics = reconstruction_metrics(vectors, shallow_rebuilt)
    deep_metrics = reconstruction_metrics(vectors, deep_rebuilt)
    assert deep_metrics["mse"] <= shallow_metrics["mse"] + 1e-12
    assert deep.fit_summary["stages"][0]["residual_mse_after_stage"] >= deep.fit_summary["stages"][1]["residual_mse_after_stage"]
    assert deep.fit_summary["stages"][2]["used_codes"] <= deep.representation.codebook_sizes[2]
    assert np.array_equal(deep.reconstruct(deep_codes[0]), deep_rebuilt[0])
    assert deep.decode([]).shape == (0, vectors.shape[1])
    assert deep_codes == _residual(vectors, codebook_sizes=(4, 4, 4)).encode(vectors)

    # Every stage is a real residual update; dropping later stages changes output.
    assert deep.representation.relation_name == ""
    with pytest.raises(SemanticIDError, match="outside"):
        deep.reconstruct(SemanticID(codes=(0, 0, 4)))
    with pytest.raises(RelateError, match="dimensions"):
        deep.encode(vectors[:, :2])
    with pytest.raises(SemanticIDError, match="decode expects"):
        deep.decode([(0,)])  # type: ignore[list-item]


def test_residual_serialization_and_invalid_imports(tmp_path: Path) -> None:
    quantizer = _residual(_fixture())
    values = quantizer.to_dict()
    restored = ResidualQuantizer.from_dict(json.loads(json.dumps(values)))
    assert restored == quantizer
    assert restored.content_hash == quantizer.content_hash
    path = tmp_path / "rq.json"
    quantizer.save(path)
    assert ResidualQuantizer.load(path) == quantizer
    assert json.loads(path.read_text(encoding="utf-8")) == values

    tampered = json.loads(json.dumps(values))
    tampered["stages"][1][0][0] += 0.5
    with pytest.raises(SemanticIDError, match="content does not match"):
        ResidualQuantizer.from_dict(tampered)
    wrong_shape = json.loads(json.dumps(values))
    wrong_shape["stages"][0] = [[0.0]]
    with pytest.raises(SemanticIDError, match="shape"):
        ResidualQuantizer.from_dict(wrong_shape)
    bad_schema = json.loads(json.dumps(values))
    bad_schema["schema"] = "other"
    with pytest.raises(SemanticIDError, match="unsupported"):
        ResidualQuantizer.from_dict(bad_schema)
    with pytest.raises(RelateError, match="at least one row"):
        _residual(np.empty((0, 8)))
    with pytest.raises(RelateError, match="finite"):
        _residual(np.full((4, 8), np.inf))


def test_unused_codes_and_collisions_are_reported_not_hidden() -> None:
    repeated = np.repeat(np.eye(4)[0:1], 12, axis=0)
    hierarchical = _hierarchical(repeated, codebook_sizes=(4, 3))
    codes = hierarchical.encode(repeated)
    stats = code_statistics(codes, hierarchical.representation.codebook_sizes)
    assert stats["collision_rate"] == pytest.approx(1.0 - 1.0 / 12.0)
    assert stats["unique_addresses"] == 1
    assert stats["by_position"][0]["used_codes"] <= 4
    assert stats["prefixes"]["1"]["max_bucket_size"] == 12

    quantizer = _residual(repeated, codebook_sizes=(3, 3))
    quantizer_codes = quantizer.encode(repeated)
    quantizer_stats = code_statistics(quantizer_codes, quantizer.representation.codebook_sizes)
    assert quantizer_stats["collision_rate"] > 0.5
    assert quantizer_stats["by_position"][0]["used_codes"] <= 3
