"""Typed contracts for discrete semantic representations and addressing.

Semantic addresses are categorical, replaceable derived metadata. They are not
canonical item identities, vector coordinates, compatibility evidence or
permission. Every identity here is bound to the full encoding provenance so
the same integer sequence produced by incompatible codebooks is never equal.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy.typing as npt

from relate.model import RelateError


class SemanticIDError(RelateError):
    """Invalid or incompatible discrete semantic representation data."""


def canonical_json(value: object) -> str:
    """Strict deterministic JSON used for identities and portable artifacts."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise SemanticIDError(f"value is not canonical JSON: {error}") from None


def hash_text(text: str, *, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticIDError(f"{name} must be a non-empty string")
    return value


def _optional_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise SemanticIDError(f"{name} must be a string")
    return value


def _positive_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SemanticIDError(f"{name} must be a positive integer")
    return value


def _json_mapping(name: str, value: object) -> dict:
    if not isinstance(value, dict):
        raise SemanticIDError(f"{name} must be a mapping")
    # Normalize through JSON so stored metadata cannot contain tuples, custom
    # objects, NaN/Infinity or non-string keys and round-trips deterministically.
    normalized = json.loads(canonical_json(value))
    if not isinstance(normalized, dict):
        raise SemanticIDError(f"{name} must be a mapping")
    return normalized


def _object(value: object, *, required: set[str], where: str) -> dict:
    if not isinstance(value, dict):
        raise SemanticIDError(f"{where} must be an object")
    keys = set(value)
    if keys != required:
        missing = sorted(required - keys)
        extra = sorted(keys - required)
        raise SemanticIDError(
            f"{where} has invalid fields (missing={missing}, extra={extra})"
        )
    return value


def validate_codes(codes: object, *, name: str = "codes") -> tuple[int, ...]:
    if not isinstance(codes, (tuple, list)):
        raise SemanticIDError(f"{name} must be a sequence of integer codes")
    normalized: list[int] = []
    for code in codes:
        if not isinstance(code, int) or isinstance(code, bool) or code < 0:
            raise SemanticIDError(f"{name} must contain non-negative integers")
        normalized.append(code)
    if not normalized:
        raise SemanticIDError(f"{name} must contain at least one code")
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class SemanticID:
    """One raw discrete code sequence. Not self-identifying: bind it in an address."""

    codes: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "codes", validate_codes(self.codes))

    def __len__(self) -> int:
        return len(self.codes)

    def prefix(self, length: int) -> SemanticID:
        if not isinstance(length, int) or isinstance(length, bool):
            raise SemanticIDError("prefix length must be an integer")
        if not 1 <= length <= len(self.codes):
            raise SemanticIDError("prefix length is out of range")
        return SemanticID(codes=self.codes[:length])

    def to_dict(self) -> dict:
        return {"codes": list(self.codes)}

    @classmethod
    def from_dict(cls, values: object) -> SemanticID:
        data = _object(values, required={"codes"}, where="SemanticID")
        return cls(codes=validate_codes(data["codes"]))


@dataclass(frozen=True, slots=True)
class SemanticEncodingProfile:
    """Complete encoder specification: algorithm, geometry policy and fit parameters."""

    algorithm: str
    codebook_sizes: tuple[int, ...]
    code_length: int
    distance_policy: str
    encoder_id: str
    encoder_revision: str = "1"
    seed: int | None = 0
    parameters: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("algorithm", self.algorithm)
        _require_text("distance_policy", self.distance_policy)
        _require_text("encoder_id", self.encoder_id)
        _require_text("encoder_revision", self.encoder_revision)
        sizes = tuple(self.codebook_sizes)
        if not sizes:
            raise SemanticIDError("codebook_sizes must contain at least one size")
        object.__setattr__(
            self,
            "codebook_sizes",
            tuple(
                _positive_int(f"codebook_sizes[{index}]", size)
                for index, size in enumerate(sizes)
            ),
        )
        length = _positive_int("code_length", self.code_length)
        if length != len(self.codebook_sizes):
            raise SemanticIDError("code_length must equal the number of codebook sizes")
        if self.seed is not None and (
            not isinstance(self.seed, int) or isinstance(self.seed, bool)
        ):
            raise SemanticIDError("seed must be an integer or None")
        object.__setattr__(
            self, "parameters", _json_mapping("parameters", self.parameters)
        )

    @property
    def profile_hash(self) -> str:
        return hash_text(canonical_json(self.to_dict()))

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "codebook_sizes": list(self.codebook_sizes),
            "code_length": self.code_length,
            "distance_policy": self.distance_policy,
            "encoder_id": self.encoder_id,
            "encoder_revision": self.encoder_revision,
            "seed": self.seed,
            "parameters": self.parameters,
        }

    @classmethod
    def from_dict(cls, values: object) -> SemanticEncodingProfile:
        data = _object(
            values,
            required={
                "algorithm",
                "codebook_sizes",
                "code_length",
                "distance_policy",
                "encoder_id",
                "encoder_revision",
                "seed",
                "parameters",
            },
            where="SemanticEncodingProfile",
        )
        sizes = data["codebook_sizes"]
        if not isinstance(sizes, list) or not sizes:
            raise SemanticIDError("codebook_sizes must be a non-empty array")
        return cls(
            algorithm=data["algorithm"],
            codebook_sizes=tuple(sizes),
            code_length=data["code_length"],
            distance_policy=data["distance_policy"],
            encoder_id=data["encoder_id"],
            encoder_revision=data["encoder_revision"],
            seed=data["seed"],
            parameters=data["parameters"],
        )


@dataclass(frozen=True, slots=True)
class SemanticRepresentationIdentity:
    """Identity of one discrete representation, never merely its code sequence."""

    source_space_hash: str
    profile: SemanticEncodingProfile
    codebook_id: str
    codebook_version: str
    training_corpus_fingerprint: str
    relation_name: str = ""
    relation_projection_hash: str = ""
    calibration_ref: str = ""
    preservation_ref: str = ""

    def __post_init__(self) -> None:
        _require_text("source_space_hash", self.source_space_hash)
        if not isinstance(self.profile, SemanticEncodingProfile):
            raise SemanticIDError("profile must be a SemanticEncodingProfile")
        _require_text("codebook_id", self.codebook_id)
        _require_text("codebook_version", self.codebook_version)
        _require_text(
            "training_corpus_fingerprint", self.training_corpus_fingerprint
        )
        _optional_text("relation_name", self.relation_name)
        _optional_text("relation_projection_hash", self.relation_projection_hash)
        _optional_text("calibration_ref", self.calibration_ref)
        _optional_text("preservation_ref", self.preservation_ref)
        if bool(self.relation_name) != bool(self.relation_projection_hash):
            raise SemanticIDError(
                "relation_name and relation_projection_hash must be supplied together"
            )

    def _body(self) -> dict:
        return {
            "source_space_hash": self.source_space_hash,
            "profile": self.profile.to_dict(),
            "codebook_id": self.codebook_id,
            "codebook_version": self.codebook_version,
            "training_corpus_fingerprint": self.training_corpus_fingerprint,
            "relation_name": self.relation_name,
            "relation_projection_hash": self.relation_projection_hash,
            "calibration_ref": self.calibration_ref,
            "preservation_ref": self.preservation_ref,
        }

    @property
    def representation_id(self) -> str:
        return hash_text(canonical_json(self._body()))

    @property
    def codebook_sizes(self) -> tuple[int, ...]:
        return self.profile.codebook_sizes

    @property
    def code_length(self) -> int:
        return self.profile.code_length

    def validate_codes(self, codes: tuple[int, ...]) -> tuple[int, ...]:
        normalized = validate_codes(codes)
        if len(normalized) != self.code_length:
            raise SemanticIDError(
                f"expected {self.code_length} codes, received {len(normalized)}"
            )
        for position, (code, size) in enumerate(
            zip(normalized, self.codebook_sizes, strict=True)
        ):
            if code >= size:
                raise SemanticIDError(
                    f"code at position {position} is {code}, outside [0, {size})"
                )
        return normalized

    def make_address(self, semantic_id: SemanticID | tuple[int, ...]) -> SemanticAddress:
        codes = (
            semantic_id.codes
            if isinstance(semantic_id, SemanticID)
            else validate_codes(semantic_id)
        )
        normalized = self.validate_codes(codes)
        return SemanticAddress(
            representation_id=self.representation_id,
            codebook_id=self.codebook_id,
            codebook_version=self.codebook_version,
            codes=normalized,
        )

    def to_dict(self) -> dict:
        return {**self._body(), "representation_id": self.representation_id}

    @classmethod
    def from_dict(cls, values: object) -> SemanticRepresentationIdentity:
        data = _object(
            values,
            required={
                "source_space_hash",
                "profile",
                "codebook_id",
                "codebook_version",
                "training_corpus_fingerprint",
                "relation_name",
                "relation_projection_hash",
                "calibration_ref",
                "preservation_ref",
                "representation_id",
            },
            where="SemanticRepresentationIdentity",
        )
        identity = cls(
            source_space_hash=data["source_space_hash"],
            profile=SemanticEncodingProfile.from_dict(data["profile"]),
            codebook_id=data["codebook_id"],
            codebook_version=data["codebook_version"],
            training_corpus_fingerprint=data["training_corpus_fingerprint"],
            relation_name=data["relation_name"],
            relation_projection_hash=data["relation_projection_hash"],
            calibration_ref=data["calibration_ref"],
            preservation_ref=data["preservation_ref"],
        )
        if data["representation_id"] != identity.representation_id:
            raise SemanticIDError("representation_id does not match representation identity")
        return identity


@dataclass(frozen=True, slots=True)
class SemanticAddress:
    """A code sequence namespaced by its representation and codebook identity."""

    representation_id: str
    codebook_id: str
    codebook_version: str
    codes: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_text("representation_id", self.representation_id)
        _require_text("codebook_id", self.codebook_id)
        _require_text("codebook_version", self.codebook_version)
        object.__setattr__(self, "codes", validate_codes(self.codes))

    @property
    def semantic_id(self) -> SemanticID:
        return SemanticID(codes=self.codes)

    def check_against(self, identity: SemanticRepresentationIdentity) -> None:
        if self.representation_id != identity.representation_id:
            raise SemanticIDError("address belongs to an incompatible representation")
        if (
            self.codebook_id != identity.codebook_id
            or self.codebook_version != identity.codebook_version
        ):
            raise SemanticIDError("address belongs to an incompatible codebook")
        identity.validate_codes(self.codes)

    def to_dict(self) -> dict:
        return {
            "representation_id": self.representation_id,
            "codebook_id": self.codebook_id,
            "codebook_version": self.codebook_version,
            "codes": list(self.codes),
        }

    @classmethod
    def from_dict(cls, values: object) -> SemanticAddress:
        data = _object(
            values,
            required={
                "representation_id",
                "codebook_id",
                "codebook_version",
                "codes",
            },
            where="SemanticAddress",
        )
        return cls(
            representation_id=data["representation_id"],
            codebook_id=data["codebook_id"],
            codebook_version=data["codebook_version"],
            codes=validate_codes(data["codes"]),
        )


@runtime_checkable
class SemanticCodebook(Protocol):
    """Structural contract shared by fitted discrete codebook artifacts."""

    representation: SemanticRepresentationIdentity

    @property
    def codebook_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def encode(self, vectors: npt.ArrayLike) -> SemanticID | tuple[SemanticID, ...]: ...

    def decode(self, semantic_ids: Any) -> Any: ...

    def reconstruct(self, semantic_id: SemanticID | SemanticAddress) -> Any: ...


CATALOGUE_ENTRY_STATES = ("active", "retired")
CATALOGUE_NAMESPACE_STATES = ("active", "retired")


@dataclass(frozen=True, slots=True)
class CatalogueEntry:
    """One canonical item under one semantic address; many-to-many is allowed."""

    item_id: str
    address: SemanticAddress
    state: str = "active"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("item_id", self.item_id)
        if not isinstance(self.address, SemanticAddress):
            raise SemanticIDError("address must be a SemanticAddress")
        if self.state not in CATALOGUE_ENTRY_STATES:
            raise SemanticIDError(f"unknown catalogue entry state: {self.state}")
        object.__setattr__(self, "metadata", _json_mapping("metadata", self.metadata))

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "address": self.address.to_dict(),
            "state": self.state,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, values: object) -> CatalogueEntry:
        data = _object(
            values,
            required={"item_id", "address", "state", "metadata"},
            where="CatalogueEntry",
        )
        return cls(
            item_id=data["item_id"],
            address=SemanticAddress.from_dict(data["address"]),
            state=data["state"],
            metadata=data["metadata"],
        )


RETRIEVAL_STATUSES = (
    "resolved",
    "ambiguous",
    "empty_catalogue",
    "unknown_representation",
    "incompatible_codebook",
    "retired_codebook",
    "invalid_address",
    "unknown_address",
    "unknown_prefix",
    "retired_entry",
    "no_eligible_candidates",
    "no_candidates",
)


@dataclass(frozen=True, slots=True)
class SemanticRetrievalCandidate:
    item_id: str
    address: SemanticAddress
    rank: int = 0
    score: float | None = None
    matched_prefix_length: int | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("item_id", self.item_id)
        if not isinstance(self.address, SemanticAddress):
            raise SemanticIDError("address must be a SemanticAddress")
        if not isinstance(self.rank, int) or isinstance(self.rank, bool) or self.rank < 0:
            raise SemanticIDError("rank must be a non-negative integer")
        if self.score is not None and (
            not isinstance(self.score, (int, float))
            or isinstance(self.score, bool)
            or self.score != self.score
            or abs(float(self.score)) == float("inf")
        ):
            raise SemanticIDError("score must be finite or None")
        if self.matched_prefix_length is not None and (
            not isinstance(self.matched_prefix_length, int)
            or isinstance(self.matched_prefix_length, bool)
            or self.matched_prefix_length <= 0
        ):
            raise SemanticIDError("matched_prefix_length must be a positive integer or None")
        object.__setattr__(self, "metadata", _json_mapping("metadata", self.metadata))

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "address": self.address.to_dict(),
            "rank": self.rank,
            "score": self.score,
            "matched_prefix_length": self.matched_prefix_length,
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class SemanticRetrievalResult:
    """Candidates, never truth, acceptance or execution permission."""

    strategy: str
    status: str
    representation_id: str
    codebook_id: str = ""
    codebook_version: str = ""
    catalogue_id: str = ""
    catalogue_version: str = ""
    candidates: tuple[SemanticRetrievalCandidate, ...] = ()
    matched_before_eligibility: int = 0
    filtered_ineligible: int = 0
    ambiguous: bool = False
    reason: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("strategy", self.strategy)
        if self.status not in RETRIEVAL_STATUSES:
            raise SemanticIDError(f"unknown retrieval status: {self.status}")
        _require_text("representation_id", self.representation_id)
        _optional_text("codebook_id", self.codebook_id)
        _optional_text("codebook_version", self.codebook_version)
        _optional_text("catalogue_id", self.catalogue_id)
        _optional_text("catalogue_version", self.catalogue_version)
        candidates = tuple(self.candidates)
        if any(not isinstance(c, SemanticRetrievalCandidate) for c in candidates):
            raise SemanticIDError("candidates must contain retrieval candidates")
        object.__setattr__(self, "candidates", candidates)
        for name in (
            "matched_before_eligibility",
            "filtered_ineligible",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise SemanticIDError(f"{name} must be a non-negative integer")
        if not isinstance(self.ambiguous, bool):
            raise SemanticIDError("ambiguous must be a boolean")
        _optional_text("reason", self.reason)
        object.__setattr__(self, "metadata", _json_mapping("metadata", self.metadata))

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "status": self.status,
            "representation_id": self.representation_id,
            "codebook_id": self.codebook_id,
            "codebook_version": self.codebook_version,
            "catalogue_id": self.catalogue_id,
            "catalogue_version": self.catalogue_version,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "matched_before_eligibility": self.matched_before_eligibility,
            "filtered_ineligible": self.filtered_ineligible,
            "ambiguous": self.ambiguous,
            "reason": self.reason,
            "metadata": self.metadata,
        }
