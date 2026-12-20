"""Versioned semantic catalogue: many-to-many address resolution, no database."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from relate.semantic_ids.contracts import (
    CATALOGUE_NAMESPACE_STATES,
    CatalogueEntry,
    SemanticIDError,
    SemanticRepresentationIdentity,
    _json_mapping,
    _object,
    _require_text,
    canonical_json,
    hash_text,
    validate_codes,
)

SCHEMA = "relate.semantic-catalogue.v1"


@dataclass(frozen=True, slots=True)
class CatalogueNamespace:
    """One codebook-version namespace with its own catalogue version and entries."""

    representation: SemanticRepresentationIdentity
    catalogue_version: str
    entries: tuple[CatalogueEntry, ...] = ()
    status: str = "active"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.representation, SemanticRepresentationIdentity):
            raise SemanticIDError("namespace representation must be a representation identity")
        _require_text("catalogue_version", self.catalogue_version)
        if self.status not in CATALOGUE_NAMESPACE_STATES:
            raise SemanticIDError(f"unknown catalogue namespace status: {self.status}")
        object.__setattr__(self, "metadata", _json_mapping("metadata", self.metadata))
        if not isinstance(self.entries, (tuple, list)):
            raise SemanticIDError("entries must be a sequence of CatalogueEntry")
        normalized: list[CatalogueEntry] = []
        seen: set[tuple[str, tuple[int, ...]]] = set()
        for entry in self.entries:
            if not isinstance(entry, CatalogueEntry):
                raise SemanticIDError("entries must contain CatalogueEntry values")
            try:
                entry.address.check_against(self.representation)
            except SemanticIDError as error:
                raise SemanticIDError(f"catalogue entry is incompatible: {error}") from None
            key = (entry.item_id, entry.address.codes)
            if key in seen:
                raise SemanticIDError(
                    "duplicate catalogue entry for item "
                    f"{entry.item_id!r} and code sequence {list(entry.address.codes)}"
                )
            seen.add(key)
            normalized.append(entry)
        normalized.sort(
            key=lambda entry: (
                entry.item_id,
                entry.address.codes,
                entry.state,
                canonical_json(entry.metadata),
            )
        )
        object.__setattr__(self, "entries", tuple(normalized))

    def to_dict(self) -> dict:
        return {
            "representation": self.representation.to_dict(),
            "catalogue_version": self.catalogue_version,
            "entries": [entry.to_dict() for entry in self.entries],
            "status": self.status,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, values: object) -> CatalogueNamespace:
        data = _object(
            values,
            required={
                "representation",
                "catalogue_version",
                "entries",
                "status",
                "metadata",
            },
            where="CatalogueNamespace",
        )
        if not isinstance(data["entries"], list):
            raise SemanticIDError("entries must be an array")
        return cls(
            representation=SemanticRepresentationIdentity.from_dict(
                data["representation"]
            ),
            catalogue_version=data["catalogue_version"],
            entries=tuple(CatalogueEntry.from_dict(item) for item in data["entries"]),
            status=data["status"],
            metadata=data["metadata"],
        )


@dataclass(frozen=True, slots=True)
class SemanticCatalogue:
    """Portable collection of codebook-version namespaces.

    Coexistence is explicit: one namespace per representation identity.
    Addresses remain derived metadata; canonical item IDs live only on entries.
    """

    namespaces: tuple[CatalogueNamespace, ...] = ()
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.namespaces, (tuple, list)):
            raise SemanticIDError("namespaces must be a sequence")
        normalized: list[CatalogueNamespace] = []
        seen: set[str] = set()
        for namespace in self.namespaces:
            if not isinstance(namespace, CatalogueNamespace):
                raise SemanticIDError("namespaces must contain CatalogueNamespace values")
            representation_id = namespace.representation.representation_id
            if representation_id in seen:
                raise SemanticIDError(
                    f"duplicate catalogue namespace for representation {representation_id}"
                )
            seen.add(representation_id)
            normalized.append(namespace)
        normalized.sort(key=lambda item: item.representation.representation_id)
        object.__setattr__(self, "namespaces", tuple(normalized))
        object.__setattr__(self, "metadata", _json_mapping("metadata", self.metadata))

    @property
    def catalogue_id(self) -> str:
        body = {
            "namespaces": [namespace.to_dict() for namespace in self.namespaces],
            "metadata": self.metadata,
        }
        return hash_text(canonical_json(body))

    def namespace(self, representation_id: str) -> CatalogueNamespace | None:
        for namespace in self.namespaces:
            if namespace.representation.representation_id == representation_id:
                return namespace
        return None

    @property
    def total_entries(self) -> int:
        return sum(len(namespace.entries) for namespace in self.namespaces)

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "catalogue_id": self.catalogue_id,
            "namespaces": [namespace.to_dict() for namespace in self.namespaces],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, values: object) -> SemanticCatalogue:
        data = _object(
            values,
            required={"schema", "catalogue_id", "namespaces", "metadata"},
            where="SemanticCatalogue",
        )
        if data["schema"] != SCHEMA:
            raise SemanticIDError(f"unsupported catalogue schema: {data['schema']}")
        if not isinstance(data["namespaces"], list):
            raise SemanticIDError("namespaces must be an array")
        catalogue = cls(
            namespaces=tuple(
                CatalogueNamespace.from_dict(namespace)
                for namespace in data["namespaces"]
            ),
            metadata=data["metadata"],
        )
        if data["catalogue_id"] != catalogue.catalogue_id:
            raise SemanticIDError("catalogue_id does not match catalogue content")
        return catalogue

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            canonical_json(self.to_dict()) + "\n", encoding="utf-8", newline="\n"
        )

    @classmethod
    def load(cls, path: str | Path) -> SemanticCatalogue:
        try:
            values = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SemanticIDError(f"cannot load semantic catalogue: {error}") from None
        return cls.from_dict(values)


class _TrieNode:
    __slots__ = ("children", "entry_indices")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.entry_indices: list[int] = []


class PrefixTrie:
    """Deterministic integer-code prefix trie over one namespace's entries."""

    def __init__(self, namespace: CatalogueNamespace) -> None:
        self._root = _TrieNode()
        for index, entry in enumerate(namespace.entries):
            node = self._root
            for code in entry.address.codes:
                node = node.children.setdefault(code, _TrieNode())
                node.entry_indices.append(index)

    def deepest_prefix(
        self, codes: tuple[int, ...]
    ) -> tuple[int, tuple[int, ...]]:
        """Return (matched_length, entry_indices) at the deepest existing node."""
        node = self._root
        matched = 0
        entry_indices: list[int] = []
        for depth, code in enumerate(codes, start=1):
            child = node.children.get(code)
            if child is None:
                break
            node = child
            matched = depth
            entry_indices = node.entry_indices
        return matched, tuple(entry_indices)


def validate_query_codes(
    namespace: CatalogueNamespace, codes: object, *, require_full: bool = False
) -> tuple[int, ...]:
    """Validate a query against a namespace's codebook range without mutating it."""
    representation = namespace.representation
    normalized = validate_codes(codes)
    if len(normalized) > representation.code_length:
        raise SemanticIDError("query has more codes than the namespace codebook")
    if require_full and len(normalized) != representation.code_length:
        raise SemanticIDError(
            f"exact lookup requires {representation.code_length} codes"
        )
    for position, (code, size) in enumerate(
        zip(normalized, representation.codebook_sizes[: len(normalized)])
    ):
        if code >= size:
            raise SemanticIDError(
                f"query code at position {position} is {code}, outside [0, {size})"
            )
    return normalized
