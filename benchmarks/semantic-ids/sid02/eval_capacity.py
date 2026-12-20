"""Post-hoc exploratory capacity diagnostic (SciFact validation only, no test).

Tests whether the candidate-recall loss is associated with the small number of
possible addresses in the pre-registered 3-token codebooks.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from common import EVIDENCE, dump_json
from eval_common import candidate_recall_at_k, query_metrics, unit_rows
from eval_retrieval import _decode_codes, _prefix_mask_pool, build_view

from relate.semantic_ids import fit_residual_quantizer


def main() -> int:
    view = build_view("scifact", "validation")
    fit_vectors = unit_rows(view.fit_vectors)
    cat_vectors = unit_rows(view.catalogue_vectors)
    query_vectors = unit_rows(view.query_vectors)
    variants = [
        ("R_8x8x8", (8, 8, 8)),
        ("R_16x16x16", (16, 16, 16)),
        ("R_16x16x16x16", (16, 16, 16, 16)),
        ("R_32x32x32", (32, 32, 32)),
    ]
    output = {
        "cohort": "scifact",
        "split": "validation",
        "status": "post-hoc exploratory capacity diagnostic; not used for held-out test selection",
        "fit_count": len(view.fit_ids),
        "catalogue_count": len(view.catalogue_ids),
        "query_count": len(view.query_ids),
        "variants": {},
    }
    for label, sizes in variants:
        started = time.perf_counter()
        book = fit_residual_quantizer(
            fit_vectors,
            source_space_hash="sid02:scifact:space",
            training_corpus_fingerprint="sid02:scifact:fit",
            codebook_sizes=sizes,
            codebook_version="sid02-capacity",
            seed=0,
        )
        fit_seconds = time.perf_counter() - started
        codes_cat = np.asarray([s.codes for s in book.encode(cat_vectors)], dtype=np.int16)
        codes_q = np.asarray([s.codes for s in book.encode(query_vectors)], dtype=np.int16)
        decoded = _decode_codes(book, codes_cat)
        unique = len({tuple(int(v) for v in row) for row in codes_cat})
        collision = 1.0 - unique / len(codes_cat)
        per_position = []
        for position, size in enumerate(sizes):
            used = len(np.unique(codes_cat[:, position]))
            per_position.append({"size": size, "used": int(used), "utilization": used / size})
        depths = sorted({1, 2, min(3, len(sizes)), len(sizes)})
        depth_results = {}
        for depth in depths:
            cand_recall = []
            ndcg_recon = []
            ndcg_cosine = []
            pool_sizes = []
            for qi in range(len(view.query_ids)):
                qcodes = codes_q[qi]
                pool = _prefix_mask_pool(codes_cat, qcodes, depth, None)
                pool_sizes.append(pool.size)
                pool_ids = [view.catalogue_ids[int(j)] for j in pool]
                cand_recall.append(candidate_recall_at_k(pool_ids, view.qrels[qi], k=10))
                if pool.size:
                    qvec = query_vectors[qi]
                    dist = np.linalg.norm(decoded[pool] - qvec[None, :], axis=1)
                    top = pool[np.argsort(dist, kind="stable")[:10]]
                    ndcg_recon.append(query_metrics([view.catalogue_ids[int(j)] for j in top], view.qrels[qi], k=10)["ndcg"])
                    cos = cat_vectors[pool] @ qvec
                    top_cos = pool[np.argsort(-cos, kind="stable")[:10]]
                    ndcg_cosine.append(query_metrics([view.catalogue_ids[int(j)] for j in top_cos], view.qrels[qi], k=10)["ndcg"])
                else:
                    ndcg_recon.append(0.0)
                    ndcg_cosine.append(0.0)
            depth_results[str(depth)] = {
                "mean_pool_size": float(np.mean(pool_sizes)),
                "candidate_recall_at_10": float(np.mean(cand_recall)),
                "ndcg_at_10_reconstruction": float(np.mean(ndcg_recon)),
                "ndcg_at_10_cosine_rerank_pool": float(np.mean(ndcg_cosine)),
            }
        output["variants"][label] = {
            "sizes": list(sizes),
            "possible_addresses": int(np.prod(sizes)),
            "unique_addresses": unique,
            "collision_rate": collision,
            "fit_seconds": fit_seconds,
            "per_position": per_position,
            "depths": depth_results,
        }
        print(label, "unique", unique, "collision", round(collision, 4), "fit_s", round(fit_seconds, 2))
    dump_json(EVIDENCE / "results" / "capacity_validation.json", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
