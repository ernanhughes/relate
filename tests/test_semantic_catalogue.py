from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from relate import RelateError
from relate.relations.base import fit_relation
from relate.semantic_ids import (
    CatalogueEntry,
    CatalogueNamespace,
    HierarchicalCodebook,
    ResidualQuantizer,
    SemanticAddress,
    SemanticCatalogue,
    SemanticIDError,
    codebook_aware_lookup,
    cosine_reranker,
    exact_lookup,
    fit_hierarchical_codebook,
    fit_relation_codebook,
    fit_residual_quantizer,
    prefix_lookup,
    prefix_then_rerank,
    relation_projection_hash,
    relation_reranker,
    rerank_result,
)


def _vectors(seed: int = 21, n: int = 24, d: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, d)) * 2.5
    labels = np.arange(n) % len(centers)
    return centers[labels] + rng.normal(scale=0.1, size=(n, d))


def _codebook(vectors: np.ndarray, **overrides):
    kwargs = {
        "source_space_hash": "space-v1",
        "training_corpus_fingerprint": "fit-corpus-v1",
        "codebook_sizes": (3, 2, 3),
        "codebook_version": "v1",
        "seed": 13,
    }
    kwargs.update(overrides)
    return fit_hierarchical_codebook(vectors, **kwargs)


def _entries_for(codebook, vectors, prefix: str = "item") -> tuple[CatalogueEntry, ...]:
    codes = codebook.encode(vectors)
    return tuple(
        CatalogueEntry(item_id=f"{prefix}-{index}", address=codebook.representation.make_address(code))
        for index, code in enumerate(codes)
    )


def _catalogue(codebook, entries, *, version: str = "cat-v1", status: str = "active") -> SemanticCatalogue:
    return SemanticCatalogue(
        namespaces=(
            CatalogueNamespace(
                representation=codebook.representation,
                catalogue_version=version,
                entries=tuple(entries),
                status=status,
            ),
        )
    )


def _manual_address(codebook, codes: tuple[int, ...]) -> SemanticAddress:
    representation = codebook.representation
    return SemanticAddress(
        representation_id=representation.representation_id,
        codebook_id=representation.codebook_id,
        codebook_version=representation.codebook_version,
        codes=codes,
    )


def test_exact_lookup_many_to_many_and_eligibility() -> None:
    vectors = _vectors()
    book = _codebook(vectors)
    addr_a = _manual_address(book, (0, 0, 0))
    addr_b = _manual_address(book, (0, 0, 1))
    entries = (
        CatalogueEntry("item-a", addr_a, metadata={"source": "a"}),
        CatalogueEntry("item-b", addr_a, metadata={"source": "b"}),
        CatalogueEntry("item-c", addr_b),
        CatalogueEntry("item-a", addr_b, metadata={"source": "a-second-address"}),
    )
    catalogue = _catalogue(book, entries)

    ambiguous = exact_lookup(catalogue, addr_a)
    assert ambiguous.status == "ambiguous"
    assert ambiguous.ambiguous is True
    assert [c.item_id for c in ambiguous.candidates] == ["item-a", "item-b"]
    assert [c.rank for c in ambiguous.candidates] == [1, 2]
    assert ambiguous.candidates[0].metadata == {"source": "a"}
    assert ambiguous.matched_before_eligibility == 2
    assert ambiguous.filtered_ineligible == 0
    assert ambiguous.matched_before_eligibility == 2
    assert ambiguous.candidates[0].matched_prefix_length == 3

    filtered = exact_lookup(catalogue, addr_a, eligible={"item-b"})
    assert filtered.status == "resolved"
    assert filtered.ambiguous is False
    assert [c.item_id for c in filtered.candidates] == ["item-b"]
    assert filtered.matched_before_eligibility == 2
    assert filtered.filtered_ineligible == 1

    predicate = exact_lookup(catalogue, addr_b, eligible=lambda item_id: item_id == "item-a")
    assert predicate.status == "resolved"
    assert [c.item_id for c in predicate.candidates] == ["item-a"]
    assert predicate.filtered_ineligible == 1

    none_eligible = exact_lookup(catalogue, addr_a, eligible={"nobody"})
    assert none_eligible.status == "no_eligible_candidates"
    assert none_eligible.candidates == ()
    assert none_eligible.matched_before_eligibility == 2
    assert none_eligible.filtered_ineligible == 2
    assert "eligibility" in none_eligible.reason

    unknown = exact_lookup(catalogue, _manual_address(book, (2, 1, 2)))
    assert unknown.status == "unknown_address"
    assert unknown.candidates == ()
    assert "substitut" not in unknown.reason
    assert unknown.matched_before_eligibility == 0


def test_catalogue_versions_lifecycle_and_rejection_outcomes() -> None:
    vectors = _vectors()
    book_v1 = _codebook(vectors, codebook_version="v1")
    book_v2 = _codebook(vectors, codebook_version="v2", seed=14)
    book_other = _codebook(vectors, codebook_version="v1", source_space_hash="space-other")
    entries_v1 = _entries_for(book_v1, vectors, "v1-item")
    entries_v2 = _entries_for(book_v2, vectors, "v2-item")
    catalogue = SemanticCatalogue(
        namespaces=(
            CatalogueNamespace(book_v1.representation, "cat-v1", entries_v1),
            CatalogueNamespace(book_v2.representation, "cat-v2", entries_v2),
        )
    )
    v1_address = entries_v1[0].address
    v2_address = entries_v2[0].address
    assert v1_address != v2_address
    assert v1_address.codes == v2_address.codes  # same raw codes, incompatible namespaces
    resolved_v1 = exact_lookup(catalogue, v1_address)
    resolved_v2 = exact_lookup(catalogue, v2_address)
    assert resolved_v1.status in ("resolved", "ambiguous")
    assert resolved_v2.status in ("resolved", "ambiguous")
    assert all(c.item_id.startswith("v1-") for c in resolved_v1.candidates)
    assert all(c.item_id.startswith("v2-") for c in resolved_v2.candidates)
    assert resolved_v1.representation_id != resolved_v2.representation_id
    assert resolved_v1.catalogue_version == "cat-v1"
    assert resolved_v2.catalogue_version == "cat-v2"

    unknown_rep = exact_lookup(catalogue, book_other.representation.make_address((0, 0, 0)))
    assert unknown_rep.status == "unknown_representation"
    assert unknown_rep.candidates == ()

    wrong_version = SemanticAddress(
        representation_id=book_v1.representation.representation_id,
        codebook_id=book_v1.codebook_id,
        codebook_version="v9",
        codes=v1_address.codes,
    )
    incompatible = exact_lookup(catalogue, wrong_version)
    assert incompatible.status == "incompatible_codebook"
    assert incompatible.candidates == ()

    invalid_range = _manual_address(book_v1, (0, 0, 3))
    invalid = exact_lookup(catalogue, invalid_range)
    assert invalid.status == "invalid_address"
    short = _manual_address(book_v1, (0, 0))
    assert exact_lookup(catalogue, short).status == "invalid_address"

    retired_namespace = SemanticCatalogue(
        (
            CatalogueNamespace(
                book_v1.representation, "cat-retired", entries_v1, status="retired"
            ),
        )
    )
    retired = exact_lookup(retired_namespace, v1_address)
    assert retired.status == "retired_codebook"
    assert retired.candidates == ()

    retired_entry_catalogue = _catalogue(
        book_v1,
        (
            CatalogueEntry("retired-item", v1_address, state="retired"),
            CatalogueEntry("active-item", _manual_address(book_v1, (2, 1, 2))),
        ),
    )
    retired_entry = exact_lookup(retired_entry_catalogue, v1_address)
    assert retired_entry.status == "retired_entry"
    assert retired_entry.candidates == ()
    # A different valid address still resolves; retirement is per entry.
    assert exact_lookup(
        retired_entry_catalogue, _manual_address(book_v1, (2, 1, 2))
    ).status == "resolved"


def test_prefix_lookup_longest_prefix_and_failures() -> None:
    vectors = _vectors()
    book = _codebook(vectors, codebook_sizes=(3, 2, 3))
    entries = (
        CatalogueEntry("a", _manual_address(book, (1, 0, 0))),
        CatalogueEntry("b", _manual_address(book, (1, 0, 1))),
        CatalogueEntry("c", _manual_address(book, (1, 1, 0))),
        CatalogueEntry("d", _manual_address(book, (2, 0, 0))),
    )
    catalogue = _catalogue(book, entries)

    # No exact entry has (1,0,2), so the longest shared prefix is (1,0).
    result = prefix_lookup(catalogue, _manual_address(book, (1, 0, 2)))
    assert result.status == "resolved"
    assert [c.item_id for c in result.candidates] == ["a", "b"]
    assert {c.matched_prefix_length for c in result.candidates} == {2}
    assert result.metadata["matched_prefix_length"] == 2
    assert result.matched_before_eligibility == 2

    # A short query is a legitimate prefix request.
    short = prefix_lookup(catalogue, _manual_address(book, (1, 0)))
    assert short.status == "resolved"
    assert [c.item_id for c in short.candidates] == ["a", "b"]

    # Exact address returns the exact entry under longest-prefix semantics.
    exact = prefix_lookup(catalogue, _manual_address(book, (1, 1, 0)))
    assert [c.item_id for c in exact.candidates] == ["c"]

    deeper_absent = prefix_lookup(catalogue, _manual_address(book, (2, 1, 0)))
    assert [c.item_id for c in deeper_absent.candidates] == ["d"]
    assert deeper_absent.metadata["matched_prefix_length"] == 1

    unknown = prefix_lookup(catalogue, _manual_address(book, (0, 0, 0)))
    assert unknown.status == "unknown_prefix"
    assert unknown.candidates == ()
    too_deep = prefix_lookup(
        catalogue, _manual_address(book, (1, 0, 2)), min_prefix_length=3
    )
    assert too_deep.status == "unknown_prefix"

    eligible = prefix_lookup(
        catalogue, _manual_address(book, (1, 0, 2)), eligible={"b"}
    )
    assert [c.item_id for c in eligible.candidates] == ["b"]
    assert eligible.filtered_ineligible == 1
    none_eligible = prefix_lookup(
        catalogue, _manual_address(book, (1, 0, 2)), eligible={"d"}
    )
    assert none_eligible.status == "no_eligible_candidates"
    assert none_eligible.filtered_ineligible == 2

    retired = _catalogue(
        book,
        (
            CatalogueEntry("a", _manual_address(book, (1, 0, 0)), state="retired"),
            CatalogueEntry("b", _manual_address(book, (1, 0, 1)), state="retired"),
        ),
    )
    assert prefix_lookup(retired, _manual_address(book, (1, 0, 2))).status == "retired_entry"

    too_long = prefix_lookup(catalogue, _manual_address(book, (1, 0, 0, 0)))
    assert too_long.status == "invalid_address"
    assert "more codes" in too_long.reason
    with pytest.raises(SemanticIDError, match="positive integer"):
        prefix_lookup(catalogue, _manual_address(book, (1, 0, 2)), min_prefix_length=0)


def test_catalogue_serialization_is_deterministic_and_validated(tmp_path: Path) -> None:
    vectors = _vectors()
    book = _codebook(vectors)
    entries = list(_entries_for(book, vectors))
    first = SemanticCatalogue(
        (
            CatalogueNamespace(book.representation, "cat-v1", tuple(entries)),
        ),
        metadata={"origin": "fixture"},
    )
    second = SemanticCatalogue(
        (
            CatalogueNamespace(book.representation, "cat-v1", tuple(reversed(entries))),
        ),
        metadata={"origin": "fixture"},
    )
    assert first.catalogue_id == second.catalogue_id
    assert first.to_dict() == second.to_dict()
    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    first.save(path_a)
    second.save(path_b)
    assert path_a.read_bytes() == path_b.read_bytes()
    loaded = SemanticCatalogue.load(path_a)
    assert loaded == first
    assert loaded.to_dict() == first.to_dict()
    assert exact_lookup(loaded, entries[0].address).status == "resolved"

    data = first.to_dict()
    tampered = copy.deepcopy(data)
    tampered["metadata"]["origin"] = "changed"
    with pytest.raises(SemanticIDError, match="catalogue_id"):
        SemanticCatalogue.from_dict(tampered)
    bad_schema = copy.deepcopy(data)
    bad_schema["schema"] = "future"
    with pytest.raises(SemanticIDError, match="unsupported catalogue schema"):
        SemanticCatalogue.from_dict(bad_schema)
    bad_entries = copy.deepcopy(data)
    bad_entries["namespaces"][0]["entries"][0]["address"]["codes"] = [0, 0, 9]
    # The embedded representation identity check catches this range problem.
    with pytest.raises(SemanticIDError):
        SemanticCatalogue.from_dict(bad_entries)
    bad_type = copy.deepcopy(data)
    bad_type["namespaces"] = {}
    with pytest.raises(SemanticIDError, match="namespaces must be an array"):
        SemanticCatalogue.from_dict(bad_type)

    with pytest.raises(SemanticIDError, match="duplicate catalogue entry"):
        _catalogue(book, (entries[0], entries[0]))
    wrong_rep = CatalogueEntry("wrong", _manual_address(_codebook(vectors, seed=99), (0, 0, 0)))
    with pytest.raises(SemanticIDError, match="incompatible"):
        _catalogue(book, (wrong_rep,))
    with pytest.raises(SemanticIDError, match="duplicate catalogue namespace"):
        SemanticCatalogue(
            (
                CatalogueNamespace(book.representation, "v1", tuple(entries)),
                CatalogueNamespace(book.representation, "v2", tuple(entries)),
            )
        )
    with pytest.raises(SemanticIDError, match="duplicate"):
        _catalogue(
            book,
            (CatalogueEntry("a", entries[0].address), CatalogueEntry("a", entries[0].address)),
        )

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("not json", encoding="utf-8")
    with pytest.raises(SemanticIDError, match="cannot load"):
        SemanticCatalogue.load(bad_json)


def test_codebook_aware_lookup_uses_reconstruction_and_eligibility() -> None:
    vectors = _vectors()
    book = _codebook(vectors)
    entries = _entries_for(book, vectors)
    catalogue = _catalogue(book, entries)
    query = vectors[0] + 0.01
    result = codebook_aware_lookup(catalogue, query, book, k=7)
    assert result.status == "resolved"
    assert len(result.candidates) == 7
    assert [c.rank for c in result.candidates] == list(range(1, 8))
    assert all(c.score is not None for c in result.candidates)
    assert [c.score for c in result.candidates] == sorted(
        [c.score for c in result.candidates], reverse=True
    )
    assert result.metadata["candidate_pool"] == len(entries)

    # Directly verify distances on the returned top-k candidates.
    decoded = book.decode([c.address.semantic_id for c in result.candidates])
    distances = np.linalg.norm(decoded - query[None, :], axis=1)
    assert np.all(np.diff(distances) >= -1e-12)
    assert result.candidates[0].score == pytest.approx(-float(distances[0])) or distances[0] == 0.0

    eligible_result = codebook_aware_lookup(
        catalogue, query, book, k=100, eligible={"item-1", "item-4"}
    )
    assert {c.item_id for c in eligible_result.candidates} == {"item-1", "item-4"}
    assert eligible_result.matched_before_eligibility == len(entries)
    assert eligible_result.filtered_ineligible == len(entries) - 2

    none = codebook_aware_lookup(catalogue, query, book, eligible={"missing"})
    assert none.status == "no_eligible_candidates"
    assert none.filtered_ineligible == len(entries)

    with pytest.raises(SemanticIDError, match="positive integer"):
        codebook_aware_lookup(catalogue, query, book, k=0)
    with pytest.raises(SemanticIDError, match="dimensions"):
        codebook_aware_lookup(catalogue, np.ones(3), book)
    with pytest.raises(SemanticIDError, match="finite"):
        codebook_aware_lookup(catalogue, np.full(vectors.shape[1], np.nan), book)

    other = _codebook(vectors, codebook_version="v2", seed=5)
    assert codebook_aware_lookup(catalogue, query, other).status == "unknown_representation"

    empty = SemanticCatalogue((CatalogueNamespace(book.representation, "cat-empty", ()),))
    assert codebook_aware_lookup(empty, query, book).status == "empty_catalogue"
    all_retired = _catalogue(
        book,
        (CatalogueEntry("retired", entries[0].address, state="retired"),),
    )
    assert codebook_aware_lookup(all_retired, query, book).status == "no_candidates"


def test_rerank_only_reorders_existing_eligible_candidates() -> None:
    vectors = _vectors()
    book = _codebook(vectors)
    address = _manual_address(book, (1, 0, 2))
    entries = (
        CatalogueEntry("a", _manual_address(book, (1, 0, 0))),
        CatalogueEntry("b", _manual_address(book, (1, 0, 1))),
        CatalogueEntry("c", _manual_address(book, (1, 1, 0))),
        CatalogueEntry("d", _manual_address(book, (2, 0, 0))),
    )
    catalogue = _catalogue(book, entries)
    candidate_result = prefix_lookup(catalogue, address, eligible={"a", "b"})
    assert [c.item_id for c in candidate_result.candidates] == ["a", "b"]
    scores = {"a": 0.2, "b": 0.9}
    reranked = rerank_result(
        candidate_result,
        lambda candidate: scores.get(candidate.item_id),
        strategy="prefix+probe",
    )
    assert reranked.strategy == "prefix+probe"
    assert [c.item_id for c in reranked.candidates] == ["b", "a"]
    assert [c.rank for c in reranked.candidates] == [1, 2]
    assert [c.score for c in reranked.candidates] == [0.9, 0.2]
    assert reranked.matched_before_eligibility == candidate_result.matched_before_eligibility
    assert reranked.filtered_ineligible == candidate_result.filtered_ineligible
    assert reranked.metadata["reranked_from"] == 2
    assert reranked.metadata["rerank_skipped"] == 0
    assert {c.item_id for c in reranked.candidates} <= {"a", "b"}

    skipped = rerank_result(
        candidate_result, lambda candidate: None if candidate.item_id == "a" else 1.0
    )
    assert [c.item_id for c in skipped.candidates] == ["b"]
    assert skipped.metadata["rerank_skipped"] == 1
    none_score = rerank_result(candidate_result, lambda candidate: None)
    assert none_score.status == "no_candidates"
    assert none_score.candidates == ()
    assert none_score.metadata["rerank_skipped"] == 2

    empty = exact_lookup(catalogue, _manual_address(book, (0, 0, 0)))
    untouched = rerank_result(empty, lambda candidate: 1.0)
    assert untouched.status == "unknown_address"
    assert untouched.candidates == ()

    with pytest.raises(SemanticIDError, match="non-finite"):
        rerank_result(candidate_result, lambda candidate: float("nan"))
    with pytest.raises(SemanticIDError, match="positive integer"):
        rerank_result(candidate_result, lambda candidate: 1.0, k=0)


def test_prefix_candidate_generation_with_cosine_and_relation_rerankers() -> None:
    vectors = _vectors()
    book = _codebook(vectors, codebook_sizes=(4, 2, 2))
    entries = _entries_for(book, vectors)
    catalogue = _catalogue(book, entries)
    query_codes = book.encode(vectors[0]).codes
    prefix_address = _manual_address(book, (query_codes[0],))
    vectors_by_item = {entry.item_id: vectors[index] for index, entry in enumerate(entries)}

    prefix = prefix_lookup(catalogue, prefix_address)
    assert len(prefix.candidates) > 1
    cosine = cosine_reranker(vectors[0], vectors_by_item)
    reranked = prefix_then_rerank(
        catalogue, prefix_address, score_fn=cosine, strategy="prefix+cosine", k=5
    )
    assert reranked.status == "resolved"
    assert len(reranked.candidates) <= 5
    assert reranked.candidates[0].item_id == "item-0"
    assert reranked.candidates[0].score == pytest.approx(1.0, abs=1e-6)
    assert reranked.metadata["reranker"] == "cosine_reranker"

    # Ineligible candidates are removed before reranking and cannot be added back.
    without_best = prefix_then_rerank(
        catalogue,
        prefix_address,
        score_fn=cosine,
        eligible={c.item_id for c in prefix.candidates if c.item_id != "item-0"},
        strategy="prefix+cosine",
    )
    assert all(c.item_id != "item-0" for c in without_best.candidates)

    relation = fit_relation(
        "probe",
        vectors,
        vectors[:, :2],
        space_hash="space-v1",
        relation_names=("first", "second"),
    )
    relation_score = relation_reranker(relation, vectors[0], vectors_by_item)
    relation_result = prefix_then_rerank(
        catalogue,
        prefix_address,
        score_fn=relation_score,
        strategy="prefix+relation",
    )
    assert relation_result.status == "resolved"
    assert len(relation_result.candidates) == len(prefix.candidates)
    assert relation_result.candidates[0].score is not None
    projection = relation.projection
    expected = {}
    source = projection.project(vectors[0])
    for entry in entries:
        target = projection.project(vectors_by_item[entry.item_id])
        expected[entry.item_id] = -float(np.max(np.abs(target - source)))
    for candidate in relation_result.candidates:
        assert candidate.score == pytest.approx(expected[candidate.item_id])

    # Missing vectors are skipped, zero vectors are unusable, wrong shape fails.
    missing_score = cosine_reranker(vectors[0], {})
    assert rerank_result(prefix, missing_score).status == "no_candidates"
    zero_map = {entry.item_id: np.zeros(vectors.shape[1]) for entry in entries}
    assert rerank_result(prefix, cosine_reranker(vectors[0], zero_map)).status == "no_candidates"
    with pytest.raises(RelateError, match="shape"):
        rerank_result(prefix, cosine_reranker(vectors[0], {"item-0": np.ones(2)}))
    with pytest.raises(SemanticIDError, match="Relation or RelationProjection"):
        relation_reranker("not-a-relation", vectors[0], vectors_by_item)  # type: ignore[arg-type]


def test_relation_conditioned_codebooks_have_separate_address_spaces() -> None:
    vectors = _vectors()
    native = fit_residual_quantizer(
        vectors,
        source_space_hash="space-v1",
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(3, 3),
        codebook_version="rq-v1",
        seed=3,
    )
    # Relation-specific input representation: first two coordinates as a simple
    # qualified relation projection stand-in, fitted as its own codebook.
    projected = vectors[:, :2]
    relation = fit_relation(
        "structural", vectors, projected, space_hash="space-v1",
        relation_names=("a", "b"),
    )
    relation_space_hash = f"relation:{relation.space_hash}:projection"
    relation_book = fit_residual_quantizer(
        relation.project(vectors),
        source_space_hash=relation_space_hash,
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(3, 3),
        codebook_version="rq-rel-v1",
        seed=3,
        relation_name="structural",
        relation_projection_hash="relation-projection-v1",
    )
    assert native.representation_id != relation_book.representation_id
    native_codes = native.encode(vectors)
    relation_codes = relation_book.encode(relation.project(vectors))
    # Same integer tuple (when it occurs) is never the same address.
    same_raw = next(
        ((a, b) for a in native_codes for b in relation_codes if a.codes == b.codes),
        None,
    )
    assert same_raw is not None
    native_address = native.representation.make_address(same_raw[0])
    relation_address = relation_book.representation.make_address(same_raw[1])
    assert native_address.codes == relation_address.codes
    assert native_address != relation_address

    catalogue = SemanticCatalogue(
        (
            CatalogueNamespace(native.representation, "cat-native", (
                CatalogueEntry("native-0", native.representation.make_address(native_codes[0])),
            )),
            CatalogueNamespace(relation_book.representation, "cat-relation", (
                CatalogueEntry("relation-0", relation_book.representation.make_address(relation_codes[0])),
            )),
        )
    )
    native_result = exact_lookup(catalogue, native_address)
    relation_result = exact_lookup(catalogue, relation_address)
    assert native_result.representation_id == native.representation_id
    assert relation_result.representation_id == relation_book.representation_id
    assert native_result.representation_id != relation_result.representation_id


def test_relation_codebook_helper_binds_projection_and_projects_inputs() -> None:
    vectors = _vectors()
    relation = fit_relation(
        "structural",
        vectors,
        vectors[:, :2],
        space_hash="space-v1",
        relation_names=("first", "second"),
    )
    projection_hash = relation_projection_hash(relation)
    assert projection_hash == relation_projection_hash(relation.projection)

    quantizer = fit_relation_codebook(
        relation,
        vectors,
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(3, 3),
        codebook_version="rel-v1",
        seed=5,
    )
    assert isinstance(quantizer, ResidualQuantizer)
    assert quantizer.representation.source_space_hash == "space-v1"
    assert quantizer.representation.relation_name == "structural"
    assert quantizer.representation.relation_projection_hash == projection_hash
    assert quantizer.dimensions == 2
    codes = quantizer.encode(relation.project(vectors))
    assert len(codes) == vectors.shape[0]
    assert quantizer.representation.validate_codes(codes[0].codes) == codes[0].codes

    direct = fit_residual_quantizer(
        relation.project(vectors),
        source_space_hash="space-v1",
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(3, 3),
        codebook_version="rel-v1",
        seed=5,
        relation_name="structural",
        relation_projection_hash=projection_hash,
    )
    assert direct.representation_id == quantizer.representation_id
    assert direct.codebook_id == quantizer.codebook_id
    assert direct.encode(relation.project(vectors)) == codes

    hierarchical = fit_relation_codebook(
        relation,
        vectors,
        training_corpus_fingerprint="fit-v1",
        codebook_sizes=(3, 2),
        codebook_version="rel-h1",
        algorithm="hierarchical_kmeans",
        seed=5,
    )
    assert isinstance(hierarchical, HierarchicalCodebook)
    assert hierarchical.representation.relation_projection_hash == projection_hash
    assert hierarchical.dimensions == 2

    with pytest.raises(RelateError, match="unknown relation codebook algorithm"):
        fit_relation_codebook(
            relation, vectors, training_corpus_fingerprint="fit-v1",
            codebook_sizes=(3,), codebook_version="v1", algorithm="other",
        )
    with pytest.raises(SemanticIDError, match="source_space_hash is required"):
        fit_relation_codebook(
            relation.projection, vectors, relation_name="structural",
            training_corpus_fingerprint="fit-v1", codebook_sizes=(3,),
            codebook_version="v1",
        )
    with pytest.raises(SemanticIDError, match="relation_name is required"):
        fit_relation_codebook(
            relation.projection, vectors, source_space_hash="space-v1",
            training_corpus_fingerprint="fit-v1", codebook_sizes=(3,),
            codebook_version="v1",
        )
    with pytest.raises(SemanticIDError, match="Relation or RelationProjection"):
        relation_projection_hash("not-a-projection")  # type: ignore[arg-type]
