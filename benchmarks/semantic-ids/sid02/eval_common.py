"""Evaluation helpers for RELATE-SID-02 (metrics, baselines, bootstrap)."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".writer" / "sid02"
COHORTS_DIR = CACHE / "cohorts"
EMBEDDINGS_DIR = CACHE / "embeddings"


def load_embeddings(name: str) -> tuple[dict[str, np.ndarray], dict]:
    import json

    manifest = json.loads((EMBEDDINGS_DIR / f"{name}.manifest.json").read_text(encoding="utf-8"))
    with np.load(EMBEDDINGS_DIR / f"{name}.npz") as archive:
        arrays = {key: np.asarray(archive[key], dtype=np.float32) for key in archive.files}
    return arrays, manifest


def index_map(keys: list[str]) -> dict[str, int]:
    return {key: index for index, key in enumerate(keys)}


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, 1e-12)


def cosine_scores(query_vectors: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    return unit_rows(query_vectors) @ unit_rows(doc_vectors).T


def top_k_ids(ids: list[str], scores: np.ndarray, k: int, exclude: int | None = None) -> list[str]:
    scores = np.asarray(scores, dtype=np.float64).copy()
    if exclude is not None:
        scores[exclude] = -np.inf
    k = min(k, len(ids))
    if k <= 0:
        return []
    order = np.lexsort((np.arange(len(ids)), -scores))[:k]
    return [ids[int(index)] for index in order if np.isfinite(scores[int(index)])]


def pseudo_random_scores(seed_text: str, ids: list[str]) -> np.ndarray:
    prefix = hashlib.sha256(seed_text.encode("utf-8")).digest()
    values = np.empty(len(ids), dtype=np.float64)
    for index, item_id in enumerate(ids):
        digest = hashlib.sha256(prefix + item_id.encode("utf-8")).digest()
        values[index] = int.from_bytes(digest[:8], "big") / 2**64
    return values


def bm25_score_matrix(
    documents: list[str],
    queries: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """BM25 over catalogue documents using scikit-learn vocabulary/counters."""
    if not documents or not queries:
        return np.zeros((len(queries), len(documents)), dtype=np.float32)
    vectorizer = CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9_]+\b",
        dtype=np.float32,
    )
    tf = vectorizer.fit_transform(documents).tocsr()
    n_docs = tf.shape[0]
    df = np.asarray((tf > 0).sum(axis=0)).ravel()
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    lengths = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
    avg_len = max(float(lengths.mean()), 1e-9)
    # Convert term frequencies into BM25 weighted document matrix.
    rows, cols = tf.nonzero()
    values = tf.data.astype(np.float32)
    doc_len = lengths[rows]
    denom = values + k1 * (1.0 - b + b * doc_len / avg_len)
    bm25_values = values * (k1 + 1.0) * idf[cols] / np.maximum(denom, 1e-9)
    weights = sparse.csr_matrix((bm25_values, (rows, cols)), shape=tf.shape, dtype=np.float32)

    q_tf = vectorizer.transform(queries).tocsr()
    scores = np.zeros((len(queries), n_docs), dtype=np.float32)
    for q_index in range(len(queries)):
        row = q_tf.getrow(q_index)
        if row.nnz == 0:
            continue
        query_weight = row.copy()
        query_weight.data[:] = 1.0
        scores[q_index] = np.asarray((weights @ query_weight.T).todense()).ravel()
    return scores


def _dcg(relevances: list[float]) -> float:
    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevances, start=1))


def query_metrics(
    ranked_ids: list[str],
    qrels: dict[str, float],
    *,
    k: int = 10,
) -> dict:
    relevant = {item_id: float(rel) for item_id, rel in qrels.items() if rel > 0}
    total_relevant = len(relevant)
    top = ranked_ids[:k]
    retrieved_rels = [relevant.get(item_id, 0.0) for item_id in top]
    hits = sum(1 for rel in retrieved_rels if rel > 0)
    dcg = _dcg(retrieved_rels)
    ideal = _dcg(sorted(relevant.values(), reverse=True)[: min(k, total_relevant)])
    ndcg = dcg / ideal if ideal > 0 else 0.0
    recall = hits / max(1, min(k, total_relevant))
    first = next((rank for rank, item_id in enumerate(top, start=1) if item_id in relevant), None)
    mrr = 1.0 / first if first is not None else 0.0
    return {
        "ndcg": ndcg,
        "recall": recall,
        "mrr": mrr,
        "hit1": 1.0 if top and top[0] in relevant else 0.0,
        "hit5": 1.0 if any(item in relevant for item in top[:5]) else 0.0,
        "hit10": 1.0 if hits > 0 else 0.0,
    }


def candidate_recall_at_k(pool: list[str], qrels: dict[str, float], *, k: int = 10) -> float:
    relevant = {item_id for item_id, rel in qrels.items() if rel > 0}
    total_relevant = len(relevant)
    if total_relevant == 0:
        return 0.0
    in_pool = sum(1 for item_id in pool if item_id in relevant)
    return min(k, in_pool) / min(k, total_relevant)


def bootstrap_ci(
    values: np.ndarray,
    *,
    seed: int = 20261220,
    n_boot: int = 10_000,
    alpha: float = 0.05,
) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_boot, array.size))
    means = array[indices].mean(axis=1)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
    }


def paired_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    seed: int = 20261220,
    n_boot: int = 10_000,
) -> dict:
    difference = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    stats = bootstrap_ci(difference, seed=seed, n_boot=n_boot)
    stats["candidate_mean"] = float(np.mean(candidate))
    stats["baseline_mean"] = float(np.mean(baseline))
    stats["win_count"] = int(np.sum(difference > 0))
    stats["loss_count"] = int(np.sum(difference < 0))
    stats["tie_count"] = int(np.sum(difference == 0))
    return stats


def vector_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def tokenize_texts(texts: list[str]) -> list[Counter]:
    pattern = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
    return [Counter(token.lower() for token in pattern.findall(text)) for text in texts]
