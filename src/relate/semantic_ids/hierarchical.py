"""Hierarchical k-means semantic codebook with deterministic traversal."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from relate.semantic_ids._kmeans import _sq_distances, fit_kmeans
from relate.semantic_ids._util import as_matrix, read_only, vector_or_matrix
from relate.semantic_ids.contracts import (
    SemanticAddress,
    SemanticEncodingProfile,
    SemanticID,
    SemanticIDError,
    SemanticRepresentationIdentity,
    canonical_json,
    hash_text,
)

SCHEMA = "relate.semantic-codebook.hierarchical.v1"
ALGORITHM = "hierarchical_kmeans"
ENCODER_ID = "relate.semantic_ids.hierarchical_kmeans"


def _derived_seed(base: int, depth: int, node: int) -> int:
    mixed = (int(base) * 1_000_003 + depth * 1_009 + node * 97) % (2**32)
    return int(mixed)


def _codebook_identity_hash(
    *,
    source_space_hash: str,
    training_corpus_fingerprint: str,
    profile: SemanticEncodingProfile,
    relation_name: str,
    relation_projection_hash: str,
    root_mean: np.ndarray,
    levels: list[dict] | tuple,
) -> str:
    body = {
        "algorithm": ALGORITHM,
        "source_space_hash": source_space_hash,
        "training_corpus_fingerprint": training_corpus_fingerprint,
        "profile": profile.to_dict(),
        "relation_name": relation_name,
        "relation_projection_hash": relation_projection_hash,
        "root_mean": root_mean.tolist(),
        "levels": levels,
    }
    return "sidcb_" + hash_text(canonical_json(body))


@dataclass(frozen=True, slots=True, eq=False)
class HierarchicalCodebook:
    """Recursive k-means tree: each depth partitions the parent node's items."""

    representation: SemanticRepresentationIdentity
    levels: tuple[tuple[tuple[int, np.ndarray], ...], ...] = field(repr=False)
    root_mean: np.ndarray = field(repr=False)
    fit_summary: dict = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HierarchicalCodebook):
            return NotImplemented
        if (
            self.representation != other.representation
            or self.fit_summary != other.fit_summary
            or not np.array_equal(self.root_mean, other.root_mean)
            or len(self.levels) != len(other.levels)
        ):
            return False
        for left_level, right_level in zip(self.levels, other.levels, strict=True):
            if len(left_level) != len(right_level):
                return False
            for (left_node, left_centroids), (right_node, right_centroids) in zip(
                left_level, right_level, strict=True
            ):
                if left_node != right_node or not np.array_equal(
                    left_centroids, right_centroids
                ):
                    return False
        return True

    def __post_init__(self) -> None:
        if not isinstance(
            self.representation, SemanticRepresentationIdentity
        ):
            raise SemanticIDError("representation must be a SemanticRepresentationIdentity")
        representation = self.representation
        if representation.profile.algorithm != ALGORITHM:
            raise SemanticIDError("hierarchical codebook needs a hierarchical profile")
        if representation.profile.encoder_id != ENCODER_ID:
            raise SemanticIDError("unexpected hierarchical encoder identity")

        root = read_only(np.asarray(self.root_mean, dtype=np.float64))
        if root.ndim != 1 or root.shape[0] == 0:
            raise SemanticIDError("root_mean must be a non-empty vector")
        if not np.isfinite(root).all():
            raise SemanticIDError("root_mean must contain only finite values")
        dimensions = int(root.shape[0])

        raw_levels = tuple(self.levels)
        if len(raw_levels) != representation.code_length:
            raise SemanticIDError("levels must match the representation code length")
        normalized_levels: list[tuple[tuple[int, np.ndarray], ...]] = []
        nodes_at_depth = 1
        for depth, (raw_nodes, branching) in enumerate(
            zip(raw_levels, representation.codebook_sizes, strict=True)
        ):
            seen: set[int] = set()
            nodes: list[tuple[int, np.ndarray]] = []
            for raw in raw_nodes:
                if not isinstance(raw, (tuple, list)) or len(raw) != 2:
                    raise SemanticIDError(f"level {depth} node must be (node_id, centroids)")
                node, raw_centroids = raw
                if not isinstance(node, int) or isinstance(node, bool) or node < 0:
                    raise SemanticIDError(f"level {depth} node id must be a non-negative integer")
                if node >= nodes_at_depth:
                    raise SemanticIDError(f"level {depth} node id is out of range")
                if node in seen:
                    raise SemanticIDError(f"level {depth} contains duplicate node {node}")
                seen.add(node)
                centroids = read_only(np.asarray(raw_centroids, dtype=np.float64))
                if centroids.shape != (branching, dimensions):
                    raise SemanticIDError(
                        f"level {depth} node {node} centroids must have shape "
                        f"({branching}, {dimensions})"
                    )
                if not np.isfinite(centroids).all():
                    raise SemanticIDError("codebook centroids must be finite")
                nodes.append((node, centroids))
            nodes.sort(key=lambda item: item[0])
            normalized_levels.append(tuple(nodes))
            nodes_at_depth *= branching

        object.__setattr__(self, "root_mean", root)
        object.__setattr__(self, "levels", tuple(normalized_levels))
        normalized_summary = json.loads(canonical_json(self.fit_summary))
        if not isinstance(normalized_summary, dict):
            raise SemanticIDError("fit_summary must be a mapping")
        object.__setattr__(self, "fit_summary", normalized_summary)

    @property
    def dimensions(self) -> int:
        return int(self.root_mean.shape[0])

    @property
    def representation_id(self) -> str:
        return self.representation.representation_id

    @property
    def codebook_id(self) -> str:
        return self.representation.codebook_id

    def _compute_codebook_id(self) -> str:
        return _codebook_identity_hash(
            source_space_hash=self.representation.source_space_hash,
            training_corpus_fingerprint=self.representation.training_corpus_fingerprint,
            profile=self.representation.profile,
            relation_name=self.representation.relation_name,
            relation_projection_hash=self.representation.relation_projection_hash,
            root_mean=self.root_mean,
            levels=self._levels_payload(),
        )

    def _levels_payload(self) -> list[dict]:
        return [
            [
                {"node": node, "centroids": centroids.tolist()}
                for node, centroids in level
            ]
            for level in self.levels
        ]

    def _node_maps(self) -> list[dict[int, np.ndarray]]:
        return [dict(level) for level in self.levels]

    def encode(
        self, vectors: npt.ArrayLike
    ) -> SemanticID | tuple[SemanticID, ...]:
        matrix, was_vector = vector_or_matrix(
            vectors, dimensions=self.dimensions, name="vectors"
        )
        if matrix.shape[0] == 0:
            return ()
        node_maps = self._node_maps()
        count = matrix.shape[0]
        codes = np.zeros((count, self.representation.code_length), dtype=np.int64)
        nodes = np.zeros(count, dtype=np.int64)
        for depth, branching in enumerate(self.representation.codebook_sizes):
            level = node_maps[depth]
            for node in np.unique(nodes):
                rows = np.flatnonzero(nodes == node)
                centroids = level.get(int(node))
                if centroids is None:
                    codes[rows, depth] = 0
                else:
                    distances = _sq_distances(matrix[rows], centroids)
                    codes[rows, depth] = np.argmin(distances, axis=1)
            nodes = nodes * branching + codes[:, depth]
        result = tuple(
            SemanticID(codes=tuple(int(value) for value in codes[row]))
            for row in range(count)
        )
        return result[0] if was_vector else result

    def _single_codes(self, value: SemanticID | SemanticAddress) -> tuple[int, ...]:
        if isinstance(value, SemanticAddress):
            value.check_against(self.representation)
            return value.codes
        if isinstance(value, SemanticID):
            return self.representation.validate_codes(value.codes)
        raise SemanticIDError("decode expects SemanticID or SemanticAddress values")

    def _decode_codes(self, codes_matrix: np.ndarray) -> np.ndarray:
        node_maps = self._node_maps()
        output = np.empty((codes_matrix.shape[0], self.dimensions), dtype=np.float64)
        for row in range(codes_matrix.shape[0]):
            node = 0
            vector = self.root_mean
            for depth, branching in enumerate(self.representation.codebook_sizes):
                code = int(codes_matrix[row, depth])
                centroids = node_maps[depth].get(node)
                if centroids is not None:
                    vector = centroids[code]
                node = node * branching + code
            output[row] = vector
        return output

    def decode(
        self,
        semantic_ids: SemanticID
        | SemanticAddress
        | tuple[SemanticID | SemanticAddress, ...]
        | list[SemanticID | SemanticAddress],
    ) -> np.ndarray:
        if isinstance(semantic_ids, (SemanticID, SemanticAddress)):
            codes = self._single_codes(semantic_ids)
            return self._decode_codes(np.asarray([codes], dtype=np.int64))[0]
        if isinstance(semantic_ids, (tuple, list)):
            if len(semantic_ids) == 0:
                return np.empty((0, self.dimensions), dtype=np.float64)
            rows = [self._single_codes(item) for item in semantic_ids]
            return self._decode_codes(np.asarray(rows, dtype=np.int64))
        raise SemanticIDError(
            "decode expects SemanticID, SemanticAddress or a sequence of them"
        )

    def reconstruct(
        self, semantic_id: SemanticID | SemanticAddress
    ) -> np.ndarray:
        return self.decode(semantic_id)

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "codebook_id": self.codebook_id,
            "representation": self.representation.to_dict(),
            "root_mean": self.root_mean.tolist(),
            "levels": self._levels_payload(),
            "fit_summary": self.fit_summary,
        }

    @property
    def content_hash(self) -> str:
        return hash_text(canonical_json(self.to_dict()))

    @classmethod
    def from_dict(cls, values: object) -> HierarchicalCodebook:
        if not isinstance(values, dict):
            raise SemanticIDError("hierarchical codebook artifact must be an object")
        expected = {
            "schema",
            "codebook_id",
            "representation",
            "root_mean",
            "levels",
            "fit_summary",
        }
        if set(values) != expected:
            raise SemanticIDError("hierarchical codebook artifact has invalid fields")
        if values["schema"] != SCHEMA:
            raise SemanticIDError(f"unsupported codebook schema: {values['schema']}")
        representation = SemanticRepresentationIdentity.from_dict(
            values["representation"]
        )
        if values["codebook_id"] != representation.codebook_id:
            raise SemanticIDError("codebook_id does not match representation")
        root_raw = values["root_mean"]
        if not isinstance(root_raw, list) or not root_raw:
            raise SemanticIDError("root_mean must be a non-empty array")
        try:
            root = read_only(np.asarray(root_raw, dtype=np.float64))
        except (TypeError, ValueError):
            raise SemanticIDError("root_mean must contain numeric values") from None
        levels_raw = values["levels"]
        if not isinstance(levels_raw, list):
            raise SemanticIDError("levels must be an array")
        levels: list[tuple[tuple[int, np.ndarray], ...]] = []
        for level_raw in levels_raw:
            if not isinstance(level_raw, list):
                raise SemanticIDError("each level must be an array")
            nodes: list[tuple[int, np.ndarray]] = []
            for node_raw in level_raw:
                if not isinstance(node_raw, dict) or set(node_raw) != {
                    "node",
                    "centroids",
                }:
                    raise SemanticIDError("invalid level node")
                node = node_raw["node"]
                if not isinstance(node_raw["centroids"], list):
                    raise SemanticIDError("node centroids must be an array")
                try:
                    centroids = np.asarray(node_raw["centroids"], dtype=np.float64)
                except (TypeError, ValueError):
                    raise SemanticIDError("node centroids must be numeric") from None
                nodes.append((node, centroids))
            levels.append(tuple(nodes))
        summary = values["fit_summary"]
        if not isinstance(summary, dict):
            raise SemanticIDError("fit_summary must be an object")
        codebook = cls(
            representation=representation,
            levels=tuple(levels),
            root_mean=root,
            fit_summary=summary,
        )
        if values["codebook_id"] != codebook._compute_codebook_id():
            raise SemanticIDError("codebook artifact content does not match its codebook_id")
        return codebook

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            canonical_json(self.to_dict()) + "\n", encoding="utf-8", newline="\n"
        )

    @classmethod
    def load(cls, path: str | Path) -> HierarchicalCodebook:
        try:
            values = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SemanticIDError(f"cannot load hierarchical codebook: {error}") from None
        return cls.from_dict(values)


def fit_hierarchical_codebook(
    vectors: npt.ArrayLike,
    *,
    source_space_hash: str,
    training_corpus_fingerprint: str,
    codebook_sizes: tuple[int, ...] | list[int],
    codebook_version: str,
    seed: int = 0,
    relation_name: str = "",
    relation_projection_hash: str = "",
    max_iter: int = 100,
    tolerance: float = 1e-6,
    calibration_ref: str = "",
    preservation_ref: str = "",
) -> HierarchicalCodebook:
    """Fit a recursive k-means codebook on frozen vectors; transform is separate."""
    matrix = as_matrix(vectors, allow_empty=False, name="fit vectors")
    if not isinstance(codebook_sizes, (tuple, list)):
        raise SemanticIDError("codebook_sizes must be a sequence")
    sizes = tuple(codebook_sizes)
    profile = SemanticEncodingProfile(
        algorithm=ALGORITHM,
        codebook_sizes=sizes,
        code_length=len(sizes),
        distance_policy="euclidean_l2",
        encoder_id=ENCODER_ID,
        encoder_revision="1",
        seed=seed,
        parameters={"max_iter": max_iter, "tolerance": tolerance},
    )
    count = matrix.shape[0]
    current: dict[int, np.ndarray] = {0: np.arange(count, dtype=np.int64)}
    levels: list[tuple[tuple[int, np.ndarray], ...]] = []
    depth_summaries: list[dict] = []
    for depth, branching in enumerate(sizes):
        nodes: list[tuple[int, np.ndarray]] = []
        next_nodes: dict[int, np.ndarray] = {}
        used_total = 0
        inertia_total = 0.0
        for node in sorted(current):
            indices = current[node]
            fit = fit_kmeans(
                matrix[indices],
                branching,
                seed=_derived_seed(seed, depth, node),
                max_iter=max_iter,
                tolerance=tolerance,
            )
            nodes.append((node, fit.centroids))
            used_total += fit.used_codes
            inertia_total += fit.inertia
            for local_code in range(branching):
                members = indices[fit.labels == local_code]
                if members.size:
                    next_nodes[node * branching + local_code] = members
        levels.append(tuple(nodes))
        depth_summaries.append(
            {
                "depth": depth,
                "branching": branching,
                "nodes_fitted": len(nodes),
                "mean_inertia_per_item": inertia_total / max(1, count),
                "used_codes": used_total,
                "possible_codes": len(nodes) * branching,
            }
        )
        current = next_nodes

    root_mean = read_only(matrix.mean(axis=0))
    levels_tuple = tuple(levels)
    codebook_id = _codebook_identity_hash(
        source_space_hash=source_space_hash,
        training_corpus_fingerprint=training_corpus_fingerprint,
        profile=profile,
        relation_name=relation_name,
        relation_projection_hash=relation_projection_hash,
        root_mean=root_mean,
        levels=[
            [
                {"node": node, "centroids": centroids.tolist()}
                for node, centroids in level
            ]
            for level in levels_tuple
        ],
    )
    representation = SemanticRepresentationIdentity(
        source_space_hash=source_space_hash,
        profile=profile,
        codebook_id=codebook_id,
        codebook_version=codebook_version,
        training_corpus_fingerprint=training_corpus_fingerprint,
        relation_name=relation_name,
        relation_projection_hash=relation_projection_hash,
        calibration_ref=calibration_ref,
        preservation_ref=preservation_ref,
    )
    return HierarchicalCodebook(
        representation=representation,
        levels=levels_tuple,
        root_mean=root_mean,
        fit_summary={
            "n_fit": int(count),
            "dimensions": int(matrix.shape[1]),
            "depths": depth_summaries,
            "complete": bool(current),
        },
    )
