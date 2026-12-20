"""Deterministic, NumPy-only k-means used by both discrete encoders (private)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from relate.model import RelateError


@dataclass(frozen=True, slots=True)
class KMeansFit:
    centroids: np.ndarray
    labels: np.ndarray
    iterations: int
    inertia: float
    used_codes: int


def _sq_distances(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = (
        np.sum(points * points, axis=1)[:, None]
        + np.sum(centers * centers, axis=1)[None, :]
        - 2.0 * (points @ centers.T)
    )
    return np.maximum(distances, 0.0)


def _seed_centers(points: np.ndarray, k: int, seed: int) -> np.ndarray:
    n, dimensions = points.shape
    rng = np.random.default_rng(seed)
    centers = np.empty((k, dimensions), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = points[first]
    closest = _sq_distances(points, centers[:1])[:, 0]
    for index in range(1, k):
        total = float(closest.sum())
        if not np.isfinite(total) or total <= 0.0:
            centers[index] = points[(first + index) % n]
        else:
            chosen = int(rng.choice(n, p=closest / total))
            centers[index] = points[chosen]
        distances = _sq_distances(points, centers[index : index + 1])[:, 0]
        closest = np.minimum(closest, distances)
    return centers


def fit_kmeans(
    points: np.ndarray,
    k: int,
    *,
    seed: int,
    max_iter: int = 100,
    tolerance: float = 1e-6,
) -> KMeansFit:
    """Fit deterministic Lloyd k-means with stable tie handling.

    Empty clusters are repaired deterministically when an under-populated
    cluster allows it; otherwise the previous centroid is retained and the
    cluster remains visibly unused in diagnostics rather than being hidden.
    """
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise RelateError("k-means needs a non-empty matrix")
    if not np.isfinite(x).all():
        raise RelateError("k-means needs only finite values")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise RelateError("k-means needs a positive integer cluster count")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
        raise RelateError("max_iter must be a positive integer")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise RelateError("tolerance must be finite and non-negative")

    n = x.shape[0]
    centers = _seed_centers(x, k, seed)
    labels = np.zeros(n, dtype=np.int64)
    iterations = 0
    for iteration in range(1, max_iter + 1):
        iterations = iteration
        distances = _sq_distances(x, centers)
        labels = np.argmin(distances, axis=1).astype(np.int64)
        counts = np.bincount(labels, minlength=k)

        # Repair empty clusters by moving the currently worst-fit point from a
        # cluster that has more than one member. Ties resolve to the lowest row.
        if np.any(counts == 0) and n >= k:
            assigned = distances[np.arange(n), labels]
            movable = np.ones(n, dtype=bool)
            for empty in np.flatnonzero(counts == 0):
                movable &= counts[labels] > 1
                if not np.any(movable):
                    break
                candidates = np.flatnonzero(movable)
                best = int(candidates[np.argmax(assigned[candidates])])
                old = int(labels[best])
                if counts[old] <= 1:
                    break
                labels[best] = int(empty)
                counts[old] -= 1
                counts[int(empty)] += 1
                assigned[best] = -1.0
                movable[best] = False

        new_centers = centers.copy()
        for cluster in range(k):
            members = labels == cluster
            if np.any(members):
                new_centers[cluster] = x[members].mean(axis=0)
            else:
                # Keep a finite, deterministic center; utilization diagnostics
                # expose that this code is unused.
                new_centers[cluster] = x[cluster % n]
        shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        if shift <= tolerance:
            break

    distances = _sq_distances(x, centers)
    labels = np.argmin(distances, axis=1).astype(np.int64)
    inertia = float(distances[np.arange(n), labels].sum())
    used = int(np.unique(labels).size)
    centers.setflags(write=False)
    labels.setflags(write=False)
    return KMeansFit(
        centroids=centers,
        labels=labels,
        iterations=int(iterations),
        inertia=inertia,
        used_codes=used,
    )
