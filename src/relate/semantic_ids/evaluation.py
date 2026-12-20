"""Discrete preservation measurement: categorical codes are not coordinates.

Two evaluation kinds are deliberately separate:

- ``reconstructed_vector``: continuous measurements on decoded approximations.
- ``direct_discrete``: codebook utilisation, collisions and prefix behaviour.

A passing reconstructed-vector profile never creates a direct-discrete verdict;
each profile is judged only against policies explicitly supplied for its kind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import numpy.typing as npt

from relate.evaluation import (
    GeometryComparison,
    PreservationPolicy,
    PreservationResult,
    ReferenceFrame,
    SpaceComparisonReport,
    compare_geometry,
    results_from_space_comparison,
)
from relate.model import RelateError
from relate.semantic_ids.contracts import (
    SemanticID,
    SemanticIDError,
    _json_mapping,
    _optional_text,
    _require_text,
)

EVALUATION_KINDS = ("reconstructed_vector", "direct_discrete")


class DiscreteVerdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True, slots=True)
class DiscreteScopeVerdict:
    scope: str
    verdict: DiscreteVerdict
    required_capabilities: tuple[str, ...] = ()
    failed_capabilities: tuple[str, ...] = ()
    missing_capabilities: tuple[str, ...] = ()
    rationale: str = ""


@dataclass(frozen=True, slots=True)
class DiscretePreservationProfile:
    """Scoped verdicts over discrete measurements for one representation."""

    representation_id: str
    source_space_hash: str
    reference_space_hash: str
    evaluation_kind: str
    encoder_id: str
    results: tuple[PreservationResult, ...] = ()
    verdicts: tuple[DiscreteScopeVerdict, ...] = ()
    codebook_id: str = ""
    corpus_fingerprint: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("representation_id", self.representation_id)
        _require_text("source_space_hash", self.source_space_hash)
        _require_text("reference_space_hash", self.reference_space_hash)
        if self.evaluation_kind not in EVALUATION_KINDS:
            raise SemanticIDError(f"unknown evaluation_kind: {self.evaluation_kind}")
        _require_text("encoder_id", self.encoder_id)
        _optional_text("codebook_id", self.codebook_id)
        _optional_text("corpus_fingerprint", self.corpus_fingerprint)
        object.__setattr__(self, "metadata", _json_mapping("metadata", self.metadata))

    def result(self, capability: str, metric: str = "") -> PreservationResult | None:
        for item in self.results:
            if item.capability == capability and (not metric or item.metric == metric):
                return item
        return None

    def verdict_for(self, scope: str) -> DiscreteScopeVerdict | None:
        for verdict in self.verdicts:
            if verdict.scope == scope:
                return verdict
        return None

    def usable_for(self, scope: str) -> bool:
        verdict = self.verdict_for(scope)
        return verdict is not None and verdict.verdict == DiscreteVerdict.PASS

    @property
    def usable_scopes(self) -> tuple[str, ...]:
        return tuple(
            verdict.scope
            for verdict in self.verdicts
            if verdict.verdict == DiscreteVerdict.PASS
        )

    @property
    def not_usable_for(self) -> tuple[str, ...]:
        return tuple(
            verdict.scope
            for verdict in self.verdicts
            if verdict.verdict != DiscreteVerdict.PASS
        )

    def explain(self, scope: str) -> str:
        verdict = self.verdict_for(scope)
        if verdict is None:
            return f"INSUFFICIENT_EVIDENCE — {scope}: no verdict measured"
        lines = [f"{verdict.verdict.value} — {scope} ({self.evaluation_kind})"]
        if verdict.rationale:
            lines.append(f"- {verdict.rationale}")
        elif verdict.verdict == DiscreteVerdict.PASS:
            lines.append("- all required discrete gates pass")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "representation_id": self.representation_id,
            "source_space_hash": self.source_space_hash,
            "reference_space_hash": self.reference_space_hash,
            "evaluation_kind": self.evaluation_kind,
            "encoder_id": self.encoder_id,
            "codebook_id": self.codebook_id,
            "corpus_fingerprint": self.corpus_fingerprint,
            "results": [
                {
                    "capability": item.capability,
                    "metric": item.metric,
                    "value": item.value,
                    "reference_value": item.reference_value,
                    "delta": item.delta,
                    "ratio": item.ratio,
                    "reference_frame": item.reference_frame.value,
                    "evidence_id": item.evidence_id,
                }
                for item in self.results
            ],
            "verdicts": [
                {
                    "scope": verdict.scope,
                    "verdict": verdict.verdict.value,
                    "required_capabilities": list(verdict.required_capabilities),
                    "failed_capabilities": list(verdict.failed_capabilities),
                    "missing_capabilities": list(verdict.missing_capabilities),
                    "rationale": verdict.rationale,
                }
                for verdict in self.verdicts
            ],
            "metadata": self.metadata,
        }


def _judge_discrete_policy(
    policy: PreservationPolicy,
    keyed: dict[tuple[str, str], PreservationResult],
) -> DiscreteScopeVerdict:
    failed: list[str] = []
    missing: list[str] = []
    advisory_missed: list[str] = []
    required: list[str] = []
    notes: list[str] = []
    for requirement in policy.requirements:
        label = f"{requirement.capability}/{requirement.metric}"
        result = keyed.get((requirement.capability, requirement.metric))
        if result is None:
            if requirement.advisory:
                advisory_missed.append(label)
                notes.append(f"advisory unmeasured: {label} (requires {requirement.describe()})")
            else:
                missing.append(label)
                notes.append(f"missing: {label} (requires {requirement.describe()})")
            continue
        outcome = requirement.check(result)
        detail = (
            f"{label} = {result.value:g} "
            f"(requires {requirement.describe()}; frame {result.reference_frame.value})"
        )
        if requirement.advisory:
            if outcome is not True:
                advisory_missed.append(label)
                notes.append(f"advisory miss: {detail}")
            continue
        required.append(label)
        if outcome is not True:
            failed.append(label)
            notes.append(f"failed: {detail}")
    if failed:
        verdict = DiscreteVerdict.FAIL
    elif missing:
        verdict = DiscreteVerdict.INSUFFICIENT_EVIDENCE
    elif advisory_missed:
        verdict = DiscreteVerdict.WARN
    else:
        verdict = DiscreteVerdict.PASS
    return DiscreteScopeVerdict(
        scope=policy.scope,
        verdict=verdict,
        required_capabilities=tuple(required),
        failed_capabilities=tuple(failed),
        missing_capabilities=tuple(missing),
        rationale="; ".join(notes),
    )


def build_discrete_preservation_profile(
    *,
    representation_id: str,
    source_space_hash: str,
    reference_space_hash: str,
    evaluation_kind: str,
    encoder_id: str,
    results: list[PreservationResult] | tuple[PreservationResult, ...],
    policies: list[PreservationPolicy] | tuple[PreservationPolicy, ...],
    codebook_id: str = "",
    corpus_fingerprint: str = "",
    metadata: dict | None = None,
) -> DiscretePreservationProfile:
    """Judge measured discrete results under explicitly supplied policies."""
    if evaluation_kind not in EVALUATION_KINDS:
        raise SemanticIDError(f"unknown evaluation_kind: {evaluation_kind}")
    keyed: dict[tuple[str, str], PreservationResult] = {}
    normalized_results: list[PreservationResult] = []
    for result in results:
        if not isinstance(result, PreservationResult):
            raise SemanticIDError("results must contain PreservationResult values")
        key = (result.capability, result.metric)
        if key in keyed:
            raise SemanticIDError(
                f"duplicate preservation result for {key[0]}/{key[1]}"
            )
        keyed[key] = result
        normalized_results.append(result)
    normalized_policies = list(policies)
    if not normalized_policies:
        raise SemanticIDError("at least one preservation policy is required")
    verdicts: list[DiscreteScopeVerdict] = []
    seen_scopes: set[str] = set()
    for policy in normalized_policies:
        if not isinstance(policy, PreservationPolicy):
            raise SemanticIDError("policies must contain PreservationPolicy values")
        if policy.scope in seen_scopes:
            raise SemanticIDError(f"duplicate preservation policy scope: {policy.scope}")
        seen_scopes.add(policy.scope)
        verdicts.append(_judge_discrete_policy(policy, keyed))
    return DiscretePreservationProfile(
        representation_id=representation_id,
        source_space_hash=source_space_hash,
        reference_space_hash=reference_space_hash,
        evaluation_kind=evaluation_kind,
        encoder_id=encoder_id,
        results=tuple(normalized_results),
        verdicts=tuple(verdicts),
        codebook_id=codebook_id,
        corpus_fingerprint=corpus_fingerprint,
        metadata=dict(metadata or {}),
    )


def _raw_code_matrix(codes: object) -> np.ndarray:
    if isinstance(codes, np.ndarray):
        matrix = np.asarray(codes)
    elif isinstance(codes, (tuple, list)) and (
        not codes or isinstance(codes[0], SemanticID)
    ):
        rows = []
        for item in codes:
            rows.append(item.codes if isinstance(item, SemanticID) else item)
        if not rows:
            raise SemanticIDError("at least one code sequence is required")
        matrix = np.asarray(rows)
    else:
        matrix = np.asarray(codes)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise SemanticIDError("codes must be a non-empty two-dimensional sequence")
    if matrix.dtype.kind not in ("i", "u"):
        if matrix.dtype.kind != "O":
            raise SemanticIDError("codes must be integers")
        try:
            matrix = np.asarray(matrix, dtype=np.int64)
        except (TypeError, ValueError):
            raise SemanticIDError("codes must be integers") from None
    matrix = np.asarray(matrix, dtype=np.int64)
    if np.any(matrix < 0):
        raise SemanticIDError("codes must be non-negative")
    return matrix


def _code_matrix(
    codes: object, *, codebook_sizes: tuple[int, ...]
) -> np.ndarray:
    matrix = _raw_code_matrix(codes)
    if matrix.shape[1] != len(codebook_sizes):
        raise SemanticIDError("code sequence length does not match codebook sizes")
    for position, size in enumerate(codebook_sizes):
        if np.any(matrix[:, position] >= size):
            raise SemanticIDError(
                f"code at position {position} is outside [0, {size})"
            )
    return matrix


def _sizes(codebook_sizes: object) -> tuple[int, ...]:
    sizes = tuple(codebook_sizes)  # type: ignore[arg-type]
    if not sizes:
        raise SemanticIDError("codebook_sizes must be non-empty")
    for index, size in enumerate(sizes):
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise SemanticIDError(f"codebook_sizes[{index}] must be positive")
    return sizes


def code_statistics(
    codes: object, codebook_sizes: tuple[int, ...] | list[int]
) -> dict:
    """Utilisation, entropy, collision and prefix-bucket statistics (pure JSON)."""
    sizes = _sizes(codebook_sizes)
    matrix = _code_matrix(codes, codebook_sizes=sizes)
    count, length = matrix.shape
    unique_addresses = len({tuple(int(v) for v in row) for row in matrix})
    by_position: list[dict] = []
    for position, size in enumerate(sizes):
        values = matrix[:, position]
        counts = np.bincount(values, minlength=size)
        probabilities = counts[counts > 0].astype(np.float64) / count
        entropy = float(-np.sum(probabilities * np.log(probabilities)))
        normalized = entropy / np.log(size) if size > 1 else 0.0
        used = int(np.count_nonzero(counts))
        by_position.append(
            {
                "position": position,
                "codebook_size": size,
                "used_codes": used,
                "utilization": used / size,
                "entropy": entropy,
                "normalized_entropy": float(normalized),
                "effective_codes": float(np.exp(entropy)),
                "max_bucket_fraction": float(counts.max() / count),
            }
        )
    prefixes: dict[str, dict] = {}
    for depth in range(1, length + 1):
        buckets: dict[tuple[int, ...], int] = {}
        for row in matrix:
            prefix = tuple(int(v) for v in row[:depth])
            buckets[prefix] = buckets.get(prefix, 0) + 1
        unique = len(buckets)
        prefixes[str(depth)] = {
            "depth": depth,
            "unique_prefixes": unique,
            "collision_rate": 1.0 - unique / count,
            "max_bucket_size": max(buckets.values()),
            "max_bucket_fraction": max(buckets.values()) / count,
        }
    return {
        "n_items": count,
        "code_length": length,
        "codebook_sizes": list(sizes),
        "unique_addresses": unique_addresses,
        "collision_count": count - unique_addresses,
        "collision_rate": 1.0 - unique_addresses / count,
        "mean_utilization": float(
            np.mean([row["utilization"] for row in by_position])
        ),
        "min_utilization": float(
            np.min([row["utilization"] for row in by_position])
        ),
        "by_position": by_position,
        "prefixes": prefixes,
    }


def reconstruction_metrics(
    original: npt.ArrayLike, reconstructed: npt.ArrayLike
) -> dict:
    source = np.asarray(original, dtype=np.float64)
    rebuilt = np.asarray(reconstructed, dtype=np.float64)
    if source.ndim != 2 or rebuilt.ndim != 2 or source.shape != rebuilt.shape:
        raise RelateError("original and reconstructed must be equal-shape matrices")
    if source.shape[0] == 0 or source.shape[1] == 0:
        raise RelateError("reconstruction metrics need a non-empty matrix")
    if not np.isfinite(source).all() or not np.isfinite(rebuilt).all():
        raise RelateError("reconstruction metrics need finite values")
    difference = source - rebuilt
    squared = np.sum(difference * difference, axis=1)
    mse = float(np.mean(squared))
    source_norms = np.linalg.norm(source, axis=1)
    rebuilt_norms = np.linalg.norm(rebuilt, axis=1)
    if np.all(source_norms > 0.0) and np.all(rebuilt_norms > 0.0):
        cosine = np.sum(source * rebuilt, axis=1) / (source_norms * rebuilt_norms)
        mean_cosine = float(np.mean(cosine))
    else:
        mean_cosine = None
    return {
        "n_items": int(source.shape[0]),
        "dimensions": int(source.shape[1]),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mean_l2_distance": float(np.mean(np.linalg.norm(difference, axis=1))),
        "max_abs_error": float(np.max(np.abs(difference))),
        "mean_cosine_similarity": mean_cosine,
    }


def reconstructed_geometry(
    original: npt.ArrayLike,
    reconstructed: npt.ArrayLike,
    ids: list[str],
    *,
    k: int = 10,
) -> GeometryComparison:
    """Continuous geometry measured only on decoded/reconstructed vectors."""
    return compare_geometry(
        original,
        reconstructed,
        ids,
        with_neighborhood=True,
        neighborhood_k=k,
        with_cka=True,
    )


def prefix_neighbor_recall(
    vectors: npt.ArrayLike,
    codes: object,
    *,
    k: int = 10,
    depths: tuple[int, ...] | list[int] | None = None,
) -> dict[int, float]:
    """Mean fraction of each item's native cosine top-k sharing a prefix."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] == 0:
        raise RelateError("prefix recall needs at least two non-empty vectors")
    if not np.isfinite(matrix).all():
        raise RelateError("prefix recall needs finite vectors")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0.0):
        raise RelateError("prefix recall needs non-zero vectors")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise RelateError("k must be a positive integer")
    raw_codes = _raw_code_matrix(codes)
    count, length = raw_codes.shape
    if count != matrix.shape[0]:
        raise RelateError("codes and vectors need the same number of rows")
    effective_k = min(k, count - 1)
    if depths is None:
        selected_depths = tuple(range(1, length + 1))
    else:
        selected_depths = tuple(depths)
        if not selected_depths or len(set(selected_depths)) != len(selected_depths):
            raise RelateError("depths must be a non-empty unique sequence")
        if any(
            not isinstance(depth, int)
            or isinstance(depth, bool)
            or not 1 <= depth <= length
            for depth in selected_depths
        ):
            raise RelateError("depths are out of range")
    unit = matrix / norms[:, None]
    similarities = unit @ unit.T
    np.fill_diagonal(similarities, -np.inf)
    neighbors = np.argsort(-similarities, axis=1, kind="stable")[:, :effective_k]
    recall: dict[int, float] = {}
    for depth in selected_depths:
        scores: list[float] = []
        for row in range(count):
            prefix = raw_codes[row, :depth]
            same = np.all(raw_codes[:, :depth] == prefix[None, :], axis=1)
            same[row] = False
            hits = int(np.count_nonzero(same[neighbors[row]]))
            scores.append(hits / effective_k)
        recall[int(depth)] = float(np.mean(scores))
    return recall


def direct_discrete_results(
    codes: object,
    codebook_sizes: tuple[int, ...] | list[int],
    *,
    prefix_recall: dict[int, float] | None = None,
    frame: ReferenceFrame = ReferenceFrame.SOURCE_NATIVE,
) -> list[PreservationResult]:
    """Convert code statistics into generic preservation measurements."""
    stats = code_statistics(codes, codebook_sizes)
    results: list[PreservationResult] = []
    for position in stats["by_position"]:
        index = position["position"]
        results.append(
            PreservationResult(
                capability="codebook_utilization",
                metric=f"utilization_at_{index}",
                value=float(position["utilization"]),
                reference_value=1.0,
                ratio=float(position["utilization"]),
                reference_frame=frame,
            )
        )
        results.append(
            PreservationResult(
                capability="codebook_utilization",
                metric=f"normalized_entropy_at_{index}",
                value=float(position["normalized_entropy"]),
                reference_value=1.0,
                ratio=float(position["normalized_entropy"]),
                reference_frame=frame,
            )
        )
    results.append(
        PreservationResult(
            capability="codebook_utilization",
            metric="mean_utilization",
            value=float(stats["mean_utilization"]),
            reference_value=1.0,
            ratio=float(stats["mean_utilization"]),
            reference_frame=frame,
        )
    )
    results.append(
        PreservationResult(
            capability="discrete_identity",
            metric="collision_rate",
            value=float(stats["collision_rate"]),
            reference_value=0.0,
            delta=float(stats["collision_rate"]),
            reference_frame=frame,
        )
    )
    for depth_key in sorted(stats["prefixes"], key=int):
        prefix = stats["prefixes"][depth_key]
        results.append(
            PreservationResult(
                capability="prefix_structure",
                metric=f"collision_rate_at_{depth_key}",
                value=float(prefix["collision_rate"]),
                reference_value=0.0,
                delta=float(prefix["collision_rate"]),
                reference_frame=frame,
            )
        )
    if prefix_recall is not None:
        for depth in sorted(prefix_recall):
            value = float(prefix_recall[depth])
            if not np.isfinite(value):
                raise RelateError("prefix_recall values must be finite")
            results.append(
                PreservationResult(
                    capability="discrete_neighborhood",
                    metric=f"prefix_recall_at_{depth}",
                    value=value,
                    reference_value=1.0,
                    ratio=value,
                    reference_frame=frame,
                )
            )
        mean_recall = float(np.mean([float(v) for v in prefix_recall.values()]))
        results.append(
            PreservationResult(
                capability="discrete_neighborhood",
                metric="prefix_recall_mean",
                value=mean_recall,
                reference_value=1.0,
                ratio=mean_recall,
                reference_frame=frame,
            )
        )
    return results


def reconstructed_vector_results(
    original: npt.ArrayLike,
    reconstructed: npt.ArrayLike,
    ids: list[str],
    *,
    k: int = 10,
    frame: ReferenceFrame = ReferenceFrame.SOURCE_NATIVE,
) -> list[PreservationResult]:
    """Continuous preservation of decoded approximations against source vectors."""
    geometry = reconstructed_geometry(original, reconstructed, ids, k=k)
    report = SpaceComparisonReport(
        source_space_hash="",
        target_space_hash="",
        geometry=geometry,
        neighborhood=geometry.neighborhood,
        k=k,
    )
    results = results_from_space_comparison(report, frame=frame)
    metrics = reconstruction_metrics(original, reconstructed)
    results.extend(
        [
            PreservationResult(
                capability="reconstruction",
                metric="mse",
                value=metrics["mse"],
                reference_value=0.0,
                delta=metrics["mse"],
                reference_frame=frame,
            ),
            PreservationResult(
                capability="reconstruction",
                metric="rmse",
                value=metrics["rmse"],
                reference_value=0.0,
                delta=metrics["rmse"],
                reference_frame=frame,
            ),
            PreservationResult(
                capability="reconstruction",
                metric="mean_l2_distance",
                value=metrics["mean_l2_distance"],
                reference_value=0.0,
                delta=metrics["mean_l2_distance"],
                reference_frame=frame,
            ),
        ]
    )
    if metrics["mean_cosine_similarity"] is not None:
        results.append(
            PreservationResult(
                capability="reconstruction",
                metric="mean_cosine_similarity",
                value=metrics["mean_cosine_similarity"],
                reference_value=1.0,
                ratio=metrics["mean_cosine_similarity"],
                reference_frame=frame,
            )
        )
    return results
