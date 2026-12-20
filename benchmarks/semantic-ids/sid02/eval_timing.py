"""Measured end-to-end retrieval latency for representative SID-02 strategies.

Query embeddings are treated as an external shared stage and timed separately;
all candidate generation, codebook encoding, reconstruction scoring, reranking
and top-k selection are included in each retrieval method timing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common import EVIDENCE, MODEL_ID, dump_json
from eval_common import unit_rows
from eval_retrieval import (
    _decode_codes,
    _fit_or_load_codebook,
    _prefix_mask_pool,
    build_view,
)

from relate.transformations import fit_pca


class BM25Index:
    def __init__(self, documents: list[str], queries: list[str] | None = None):
        self.vectorizer = CountVectorizer(
            lowercase=True, token_pattern=r"(?u)\b[a-zA-Z0-9_]+\b", dtype=np.float32
        )
        tf = self.vectorizer.fit_transform(documents).tocsr()
        n_docs = tf.shape[0]
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        lengths = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        avg_len = max(float(lengths.mean()), 1e-9)
        rows, cols = tf.nonzero()
        values = tf.data.astype(np.float32)
        denominator = values + 1.5 * (1.0 - 0.75 + 0.75 * lengths[rows] / avg_len)
        bm25_values = values * 2.5 * idf[cols] / np.maximum(denominator, 1e-9)
        self.weights = sparse.csr_matrix(
            (bm25_values, (rows, cols)), shape=tf.shape, dtype=np.float32
        )

    def score(self, query: str) -> np.ndarray:
        query_tf = self.vectorizer.transform([query]).tocsr()
        if query_tf.nnz == 0:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray((self.weights @ query_tf.T).todense()).ravel().astype(np.float32)


def _percentiles(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean_ms": round(float(array.mean()), 4),
        "p50_ms": round(float(np.percentile(array, 50)), 4),
        "p95_ms": round(float(np.percentile(array, 95)), 4),
        "p99_ms": round(float(np.percentile(array, 99)), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=300)
    args = parser.parse_args(argv)
    view = build_view("scifact", "test")
    sel = view.query_ids[: args.queries]
    Q = unit_rows(view.query_vectors[: args.queries])
    D = unit_rows(view.catalogue_vectors)
    D_raw = view.catalogue_vectors

    fit_vectors = unit_rows(view.fit_vectors)
    fit_pca_obj = fit_pca(
        fit_vectors,
        output_dimensions=64,
        source_space_hash="sid02:scifact:space",
        fit_corpus_hash="sid02:scifact:fit",
    )
    pca_D = unit_rows(fit_pca_obj.transform(D).astype(np.float32))

    bm25 = BM25Index(view.catalogue_texts)
    h_book, _, _ = _fit_or_load_codebook("H", fit_vectors, name="scifact", seed=0, cache_name="scifact_H_seed0")
    r_book, _, _ = _fit_or_load_codebook("R", fit_vectors, name="scifact", seed=0, cache_name="scifact_R_seed0")
    h_codes_D = np.asarray([s.codes for s in h_book.encode(D)], dtype=np.int16)
    r_codes_D = np.asarray([s.codes for s in r_book.encode(D)], dtype=np.int16)
    h_decoded = _decode_codes(h_book, h_codes_D)
    r_decoded = _decode_codes(r_book, r_codes_D)

    def top_ids(row: np.ndarray, k: int = 10, exclude: int | None = None) -> list[int]:
        if exclude is not None:
            row[exclude] = -np.inf
        order = np.argpartition(-row, min(k, row.size - 1))[:k]
        return [int(v) for v in order[np.argsort(-row[order])]]

    def rank_pool(pool: np.ndarray, decoded: np.ndarray, qvec: np.ndarray, k: int = 10) -> list[int]:
        if pool.size == 0:
            return []
        dist = np.linalg.norm(decoded[pool] - qvec[None, :], axis=1)
        order = np.argsort(dist, kind="stable")[:k]
        return [int(pool[i]) for i in order]

    def time_loop(method: str, fn) -> list[float]:
        times = []
        for qi in range(len(sel)):
            started = time.perf_counter()
            fn(qi)
            times.append((time.perf_counter() - started) * 1000.0)
        return times

    results: dict[str, list[float]] = {}

    results["B_cosine_100"] = time_loop("B_cosine_100", lambda qi: top_ids((D @ Q[qi]).astype(np.float32)))
    def cosine_top10(qi):
        row = (D @ Q[qi]).astype(np.float32)
        budget = max(1, int(np.ceil(0.10 * D.shape[0])))
        pool = np.argpartition(-row, budget - 1)[:budget]
        return pool[np.argsort(-row[pool])[:10]]
    results["B_cosine_10"] = time_loop("B_cosine_10", cosine_top10)

    results["D_pca_100"] = time_loop("D_pca_100", lambda qi: top_ids((pca_D @ unit_rows(fit_pca_obj.transform(Q[qi:qi+1]).astype(np.float32))[0]).astype(np.float32)))
    def pca_top10(qi):
        row = (pca_D @ unit_rows(fit_pca_obj.transform(Q[qi:qi+1]).astype(np.float32))[0]).astype(np.float32)
        budget = max(1, int(np.ceil(0.10 * D.shape[0])))
        pool = np.argpartition(-row, budget - 1)[:budget]
        return pool[np.argsort(-row[pool])[:10]]
    results["D_pca_10"] = time_loop("D_pca_10", pca_top10)

    def bm25_full(qi):
        return top_ids(bm25.score(view.query_texts[qi]))
    def bm25_top10(qi):
        row = bm25.score(view.query_texts[qi])
        budget = max(1, int(np.ceil(0.10 * D.shape[0])))
        pool = np.argpartition(-row, budget - 1)[:budget]
        return pool[np.argsort(-row[pool])[:10]]
    results["BM25_100"] = time_loop("BM25_100", bm25_full)
    results["BM25_10"] = time_loop("BM25_10", bm25_top10)

    def hybrid_row(qi):
        c = (D @ Q[qi]).astype(np.float32)
        b = bm25.score(view.query_texts[qi])
        return (c - c.mean()) / max(float(c.std()), 1e-9) + (b - b.mean()) / max(float(b.std()), 1e-9)
    results["HybridLexDense_100"] = time_loop("HybridLexDense_100", lambda qi: top_ids(hybrid_row(qi)))
    def hybrid_top10(qi):
        row = hybrid_row(qi)
        budget = max(1, int(np.ceil(0.10 * D.shape[0])))
        pool = np.argpartition(-row, budget - 1)[:budget]
        return pool[np.argsort(-row[pool])[:10]]
    results["HybridLexDense_10"] = time_loop("HybridLexDense_10", hybrid_top10)

    for key, book, codes_D, decoded in (("H", h_book, h_codes_D, h_decoded), ("R", r_book, r_codes_D, r_decoded)):
        def prefix_fn(qi, book=book, codes_D=codes_D, decoded=decoded):
            qvec = Q[qi]
            qcodes = np.asarray(book.encode(qvec).codes, dtype=np.int16)
            pool = _prefix_mask_pool(codes_D, qcodes, 2, None)
            return rank_pool(pool, decoded, qvec)
        results[f"{key}_prefix_d2"] = time_loop(f"{key}_prefix_d2", prefix_fn)

        def adaptive_fn(qi, book=book, codes_D=codes_D, decoded=decoded):
            qvec = Q[qi]
            qcodes = np.asarray(book.encode(qvec).codes, dtype=np.int16)
            target = max(1, int(np.ceil(0.05 * D.shape[0])))
            current = codes_D.shape[1]
            pool = _prefix_mask_pool(codes_D, qcodes, current, None)
            while pool.size < target and current > 1:
                current -= 1
                pool = _prefix_mask_pool(codes_D, qcodes, current, None)
            return rank_pool(pool, decoded, qvec)
        results[f"{key}_adaptive_f5"] = time_loop(f"{key}_adaptive_f5", adaptive_fn)

        def expand_fn(qi, book=book, codes_D=codes_D, decoded=decoded):
            qvec = Q[qi]
            qcodes = np.asarray(book.encode(qvec).codes, dtype=np.int16)
            pool = _prefix_mask_pool(codes_D, qcodes, codes_D.shape[1], None)
            target = max(1, int(np.ceil(0.05 * D.shape[0])))
            if pool.size < target:
                full_dist = np.linalg.norm(decoded - qvec[None, :], axis=1)
                order = np.argsort(full_dist, kind="stable")
                present = {int(v) for v in pool}
                extra = [int(i) for i in order if int(i) not in present][: target - pool.size]
                pool = np.concatenate([pool, np.asarray(extra, dtype=np.int64)])
            return rank_pool(pool, decoded, qvec)
        results[f"{key}_recon_expand_f5"] = time_loop(f"{key}_recon_expand_f5", expand_fn)

        # Measure candidate-pool cosine scoring (not a full-catalogue scan).
        def rerank_pool_fn(qi, book=book, codes_D=codes_D):
            qvec = Q[qi]
            qcodes = np.asarray(book.encode(qvec).codes, dtype=np.int16)
            pool = _prefix_mask_pool(codes_D, qcodes, 2, None)
            if pool.size == 0:
                return []
            scores = D_raw[pool] @ qvec
            order = np.argsort(-scores, kind="stable")[:10]
            return [int(pool[i]) for i in order]
        results[f"{key}_prefix_d2_rerank_cosine"] = time_loop(f"{key}_prefix_d2_rerank_cosine", rerank_pool_fn)

        def hybrid_fn(qi, book=book, codes_D=codes_D):
            qvec = Q[qi]
            qcodes = np.asarray(book.encode(qvec).codes, dtype=np.int16)
            pool = _prefix_mask_pool(codes_D, qcodes, 2, None)
            cosine_row = (D @ qvec).astype(np.float32)
            budget = max(1, int(np.ceil(0.10 * D.shape[0])))
            cos_pool = {int(v) for v in np.argpartition(-cosine_row, budget - 1)[:budget]}
            union = np.asarray(sorted({int(v) for v in pool} | cos_pool), dtype=np.int64)
            if union.size == 0:
                return []
            return top_ids(cosine_row, k=10)
        results[f"{key}_hybrid_union_10"] = time_loop(f"{key}_hybrid_union_10", hybrid_fn)

    # Query embedding single-query latency on a deterministic 60-query sample.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_ID, device="cpu", local_files_only=True)
    embed_times = []
    for qi in range(min(60, len(sel))):
        started = time.perf_counter()
        model.encode([view.query_texts[qi]], batch_size=1, normalize_embeddings=True, show_progress_bar=False)
        embed_times.append((time.perf_counter() - started) * 1000.0)

    output = {
        "cohort": "scifact",
        "split": "test",
        "queries_measured": len(sel),
        "catalogue_size": len(view.catalogue_ids),
        "query_embedding_stage": {
            "note": "shared external query embedding stage; model local MiniLM; measured separately on first 60 test queries, batch size 1",
            **_percentiles(embed_times),
        },
        "retrieval_stage_given_cached_query_embedding": {
            name: _percentiles(times) for name, times in results.items()
        },
        "notes": [
            "Retrieval timings include query-side codebook encoding, candidate generation and top-k selection; cosine/BM25 baselines include full or top-budget scoring as labeled.",
            "Timings exclude one-time codebook fitting, catalogue decoding and offline embedding-cache creation.",
            "Machine and load may vary; use relative comparisons and p50/p95 rather than single-run absolute claims.",
        ],
    }
    dump_json(EVIDENCE / "results" / "timing_scifact_test.json", output)
    print(f"wrote {EVIDENCE / 'results' / 'timing_scifact_test.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
