"""Residual vector quantization with a sequence of fitted NumPy codebooks."""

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

SCHEMA = "relate.semantic-codebook.residual-quantization.v1"
ALGORITHM = "residual_quantization"
ENCODER_ID = "relate.semantic_ids.residual_quantization"


def _stage_seed(base: int, stage: int) -> int:
    return int((int(base) * 1_000_003 + stage * 1_009) % (2**32))


def _codebook_identity_hash(
    *,
    source_space_hash: str,
    training_corpus_fingerprint: str,
    profile: SemanticEncodingProfile,
    relation_name: str,
    relation_projection_hash: str,
    stages: list[list] | tuple,
) -> str:
    body = {
        "algorithm": ALGORITHM,
        "source_space_hash": source_space_hash,
        "training_corpus_fingerprint": training_corpus_fingerprint,
        "profile": profile.to_dict(),
        "relation_name": relation_name,
        "relation_projection_hash": relation_projection_hash,
        "stages": stages,
    }
    return "sidcb_" + hash_text(canonical_json(body))


@dataclass(frozen=True, slots=True, eq=False)
class ResidualQuantizer:
    """Stage-wise residual codebooks; reconstruction is their summed assignment."""

    representation: SemanticRepresentationIdentity
    stages: tuple[np.ndarray, ...] = field(repr=False)
    fit_summary: dict = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ResidualQuantizer):
            return NotImplemented
        return (
            self.representation == other.representation
            and self.fit_summary == other.fit_summary
            and len(self.stages) == len(other.stages)
            and all(
                np.array_equal(left, right)
                for left, right in zip(self.stages, other.stages, strict=True)
            )
        )

    def __post_init__(self) -> None:
        if not isinstance(self.representation, SemanticRepresentationIdentity):
            raise SemanticIDError("representation must be a SemanticRepresentationIdentity")
        representation = self.representation
        if representation.profile.algorithm != ALGORITHM:
            raise SemanticIDError("residual quantizer needs a residual-quantization profile")
        if representation.profile.encoder_id != ENCODER_ID:
            raise SemanticIDError("unexpected residual-quantization encoder identity")

        raw_stages = tuple(self.stages)
        if len(raw_stages) != representation.code_length:
            raise SemanticIDError("stages must match the representation code length")
        normalized: list[np.ndarray] = []
        dimensions: int | None = None
        for stage, (raw, size) in enumerate(
            zip(raw_stages, representation.codebook_sizes, strict=True)
        ):
            centroids = read_only(np.asarray(raw, dtype=np.float64))
            if centroids.ndim != 2 or centroids.shape[0] != size or centroids.shape[1] == 0:
                raise SemanticIDError(
                    f"stage {stage} centroids must have shape ({size}, dimensions)"
                )
            if dimensions is None:
                dimensions = int(centroids.shape[1])
            elif centroids.shape[1] != dimensions:
                raise SemanticIDError("all stages must share one embedding dimension")
            if not np.isfinite(centroids).all():
                raise SemanticIDError("residual codebook centroids must be finite")
            normalized.append(centroids)
        object.__setattr__(self, "stages", tuple(normalized))
        summary = json.loads(canonical_json(self.fit_summary))
        if not isinstance(summary, dict):
            raise SemanticIDError("fit_summary must be a mapping")
        object.__setattr__(self, "fit_summary", summary)

    @property
    def dimensions(self) -> int:
        return int(self.stages[0].shape[1])

    @property
    def representation_id(self) -> str:
        return self.representation.representation_id

    @property
    def codebook_id(self) -> str:
        return self.representation.codebook_id

    def _stages_payload(self) -> list[list[list[float]]]:
        return [stage.tolist() for stage in self.stages]

    def _compute_codebook_id(self) -> str:
        return _codebook_identity_hash(
            source_space_hash=self.representation.source_space_hash,
            training_corpus_fingerprint=self.representation.training_corpus_fingerprint,
            profile=self.representation.profile,
            relation_name=self.representation.relation_name,
            relation_projection_hash=self.representation.relation_projection_hash,
            stages=self._stages_payload(),
        )

    def encode(
        self, vectors: npt.ArrayLike
    ) -> SemanticID | tuple[SemanticID, ...]:
        matrix, was_vector = vector_or_matrix(
            vectors, dimensions=self.dimensions, name="vectors"
        )
        if matrix.shape[0] == 0:
            return ()
        residual = matrix.copy()
        count = matrix.shape[0]
        codes = np.zeros((count, self.representation.code_length), dtype=np.int64)
        for stage, (centroids, size) in enumerate(
            zip(self.stages, self.representation.codebook_sizes, strict=True)
        ):
            distances = _sq_distances(residual, centroids)
            selected = np.argmin(distances, axis=1)
            codes[:, stage] = selected
            residual -= centroids[selected]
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
        output = np.zeros(
            (codes_matrix.shape[0], self.dimensions), dtype=np.float64
        )
        for stage, (centroids, size) in enumerate(
            zip(self.stages, self.representation.codebook_sizes, strict=True)
        ):
            selected = codes_matrix[:, stage]
            if selected.size and (
                int(selected.min()) < 0
                or int(selected.max()) >= size
            ):
                raise SemanticIDError(f"code at stage {stage} is outside [0, {size})")
            output += centroids[selected]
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
            "stages": self._stages_payload(),
            "fit_summary": self.fit_summary,
        }

    @property
    def content_hash(self) -> str:
        return hash_text(canonical_json(self.to_dict()))

    @classmethod
    def from_dict(cls, values: object) -> ResidualQuantizer:
        if not isinstance(values, dict):
            raise SemanticIDError("residual quantizer artifact must be an object")
        expected = {
            "schema",
            "codebook_id",
            "representation",
            "stages",
            "fit_summary",
        }
        if set(values) != expected:
            raise SemanticIDError("residual quantizer artifact has invalid fields")
        if values["schema"] != SCHEMA:
            raise SemanticIDError(f"unsupported codebook schema: {values['schema']}")
        representation = SemanticRepresentationIdentity.from_dict(
            values["representation"]
        )
        if values["codebook_id"] != representation.codebook_id:
            raise SemanticIDError("codebook_id does not match representation")
        stages_raw = values["stages"]
        if not isinstance(stages_raw, list) or not stages_raw:
            raise SemanticIDError("stages must be a non-empty array")
        stages: list[np.ndarray] = []
        try:
            for stage_raw in stages_raw:
                stages.append(np.asarray(stage_raw, dtype=np.float64))
        except (TypeError, ValueError):
            raise SemanticIDError("stages contain non-numeric centroid data") from None
        summary = values["fit_summary"]
        if not isinstance(summary, dict):
            raise SemanticIDError("fit_summary must be an object")
        quantizer = cls(
            representation=representation,
            stages=tuple(stages),
            fit_summary=summary,
        )
        if values["codebook_id"] != quantizer._compute_codebook_id():
            raise SemanticIDError("codebook artifact content does not match its codebook_id")
        return quantizer

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            canonical_json(self.to_dict()) + "\n", encoding="utf-8", newline="\n"
        )

    @classmethod
    def load(cls, path: str | Path) -> ResidualQuantizer:
        try:
            values = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SemanticIDError(f"cannot load residual quantizer: {error}") from None
        return cls.from_dict(values)


def fit_residual_quantizer(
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
) -> ResidualQuantizer:
    """Fit sequential residual codebooks; each stage quantizes the remainder."""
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
    residual = matrix.copy()
    stages: list[np.ndarray] = []
    stage_summaries: list[dict] = []
    initial_mse = float(np.mean(np.sum(matrix * matrix, axis=1)))
    for stage, centroids_size in enumerate(sizes):
        fit = fit_kmeans(
            residual,
            centroids_size,
            seed=_stage_seed(seed, stage),
            max_iter=max_iter,
            tolerance=tolerance,
        )
        selected = fit.labels
        residual -= fit.centroids[selected]
        stages.append(fit.centroids)
        stage_summaries.append(
            {
                "stage": stage,
                "codebook_size": centroids_size,
                "used_codes": fit.used_codes,
                "iterations": fit.iterations,
                "stage_inertia": fit.inertia,
                "residual_mse_after_stage": float(
                    np.mean(np.sum(residual * residual, axis=1))
                ),
            }
        )
    final_mse = float(np.mean(np.sum(residual * residual, axis=1)))
    stages_tuple = tuple(stages)
    payload = [stage.tolist() for stage in stages_tuple]
    codebook_id = _codebook_identity_hash(
        source_space_hash=source_space_hash,
        training_corpus_fingerprint=training_corpus_fingerprint,
        profile=profile,
        relation_name=relation_name,
        relation_projection_hash=relation_projection_hash,
        stages=payload,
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
    return ResidualQuantizer(
        representation=representation,
        stages=stages_tuple,
        fit_summary={
            "n_fit": int(matrix.shape[0]),
            "dimensions": int(matrix.shape[1]),
            "initial_mse": initial_mse,
            "final_mse": final_mse,
            "stages": stage_summaries,
        },
    )
