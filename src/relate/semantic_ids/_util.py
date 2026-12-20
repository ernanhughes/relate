"""Shared validation helpers for semantic ID encoders (private)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from relate.model import RelateError


def as_matrix(
    values: npt.ArrayLike,
    *,
    dimensions: int | None = None,
    allow_empty: bool = True,
    name: str = "vectors",
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise RelateError(f"{name} must be a two-dimensional matrix")
    if matrix.shape[1] == 0:
        raise RelateError(f"{name} must have at least one dimension")
    if dimensions is not None and matrix.shape[1] != dimensions:
        raise RelateError(
            f"{name} dimensions {matrix.shape[1]} do not match expected {dimensions}"
        )
    if not allow_empty and matrix.shape[0] == 0:
        raise RelateError(f"{name} must contain at least one row")
    if not np.isfinite(matrix).all():
        raise RelateError(f"{name} must contain only finite values")
    return np.ascontiguousarray(matrix, dtype=np.float64)


def vector_or_matrix(
    values: npt.ArrayLike,
    *,
    dimensions: int,
    name: str = "vectors",
) -> tuple[np.ndarray, bool]:
    array = np.asarray(values, dtype=np.float64)
    was_vector = array.ndim == 1
    if was_vector:
        matrix = array[None, :]
    elif array.ndim == 2:
        matrix = array
    else:
        raise RelateError(f"{name} must be a vector or a two-dimensional matrix")
    matrix = as_matrix(
        matrix,
        dimensions=dimensions,
        allow_empty=not was_vector,
        name=name,
    )
    return matrix, was_vector


def read_only(array: object) -> np.ndarray:
    value = np.asarray(array, dtype=np.float64)
    value.setflags(write=False)
    return value
