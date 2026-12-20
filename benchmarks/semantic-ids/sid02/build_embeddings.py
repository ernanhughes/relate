"""Generate reusable, fingerprinted real embeddings with the local MiniLM model.

Model files are read from the local Hugging Face cache; raw embeddings stay in
`.writer/sid02/embeddings/` and are never committed.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
from common import (
    COHORTS,
    EMBEDDINGS,
    EVIDENCE,
    MODEL_ID,
    MODEL_MAX_LENGTH,
    MODEL_SNAPSHOT,
    array_sha256,
    dump_json,
    load_json,
    sha256_file,
    sha256_text,
)


def _model_snapshot_dir() -> Path:
    hub_cache = Path(os.environ.get("HF_HUB_CACHE", r"C:\huggingface_models\hub"))
    cache_name = MODEL_ID.replace("/", "--")
    snapshot = hub_cache / f"models--{cache_name}" / "snapshots" / MODEL_SNAPSHOT
    if not snapshot.exists():
        raise RuntimeError(f"local model snapshot not found: {snapshot}")
    return snapshot


def _model_files(snapshot: Path) -> dict:
    files = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file() and path.stat().st_size > 0:
            rel = str(path.relative_to(snapshot)).replace("\\", "/")
            files[rel] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return files


def _cohort_texts(name: str, cohort: dict) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return ordered keys and texts per embedding group."""
    if name == "relate_diagnostic":
        item_ids = sorted(cohort["items"])
        query_ids = sorted(
            {q["query_id"] for q in cohort["validation_queries"]}
            | {q["query_id"] for q in cohort["test_queries"]}
        )
        queries = {
            q["query_id"]: q["text"]
            for q in cohort["validation_queries"] + cohort["test_queries"]
        }
        return (
            {"items": item_ids, "queries": query_ids},
            {"items": [cohort["items"][i]["text"] for i in item_ids],
             "queries": [queries[i] for i in query_ids]},
        )
    if name == "scifact":
        doc_ids = sorted(cohort["docs"])
        query_ids = sorted(cohort["queries"])
        return (
            {"docs": doc_ids, "queries": query_ids},
            {"docs": [cohort["docs"][i]["text"] for i in doc_ids],
             "queries": [cohort["queries"][i] for i in query_ids]},
        )
    if name == "code_ast":
        func_ids = sorted(cohort["functions"])
        return (
            {"functions": func_ids},
            {"functions": [cohort["functions"][i]["text"] for i in func_ids]},
        )
    raise ValueError(name)


def build(name: str, *, force: bool = False) -> dict:
    cohort = load_json(COHORTS / f"{name}.json")
    keys, texts = _cohort_texts(name, cohort)
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    npz_path = EMBEDDINGS / f"{name}.npz"
    manifest_path = EMBEDDINGS / f"{name}.manifest.json"
    source_hashes = {
        group: {
            "count": len(texts[group]),
            "combined_text_sha256": sha256_text("\n\0".join(texts[group])),
        }
        for group in texts
    }
    if not force and npz_path.exists() and manifest_path.exists():
        previous = load_json(manifest_path)
        if (
            previous.get("model", {}).get("id") == MODEL_ID
            and previous.get("model", {}).get("snapshot") == MODEL_SNAPSHOT
            and previous.get("source_texts") == source_hashes
        ):
            print(f"{name}: reusing verified cache {npz_path}")
            return previous

    from sentence_transformers import SentenceTransformer

    snapshot = _model_snapshot_dir()
    model_files = _model_files(snapshot)
    started = time.perf_counter()
    import torch

    model = SentenceTransformer(
        MODEL_ID,
        device="cpu",
        local_files_only=True,
    )
    if model.max_seq_length != MODEL_MAX_LENGTH:
        raise RuntimeError(f"unexpected max_seq_length: {model.max_seq_length}")
    load_seconds = time.perf_counter() - started
    arrays: dict[str, np.ndarray] = {}
    group_timings = {}
    peak_rss = 0
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        process = psutil.Process()
        peak_rss = int(process.memory_info().rss)
    else:
        process = None

    for group, group_texts in texts.items():
        group_started = time.perf_counter()
        vectors = model.encode(
            group_texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        elapsed = time.perf_counter() - group_started
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(group_texts), 384):
            raise RuntimeError(f"unexpected embedding shape for {name}/{group}: {vectors.shape}")
        if not np.isfinite(vectors).all():
            raise RuntimeError("non-finite embedding generated")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=2e-5):
            raise RuntimeError("embedding normalization verification failed")
        arrays[group] = vectors
        group_timings[group] = {
            "count": len(group_texts),
            "seconds": round(elapsed, 3),
            "texts_per_second": round(len(group_texts) / max(elapsed, 1e-9), 2),
        }
        if process is not None:
            peak_rss = max(peak_rss, int(process.memory_info().rss))
        print(
            f"{name}/{group}: {vectors.shape} in {elapsed:.2f}s "
            f"({len(group_texts) / max(elapsed, 1e-9):.1f}/s)"
        )

    np.savez_compressed(npz_path, **arrays)
    total_seconds = time.perf_counter() - started
    manifest = {
        "cohort": name,
        "model": {
            "id": MODEL_ID,
            "snapshot": MODEL_SNAPSHOT,
            "dimensions": 384,
            "dtype": "float32",
            "normalization": "l2",
            "max_sequence_length": MODEL_MAX_LENGTH,
            "query_prefix": "",
            "document_prefix": "",
            "pooling": "mean_pooling_attention_mask_then_l2_normalize",
            "truncation": "tokenizer truncation to max_sequence_length",
            "device": "cpu",
            "torch_version": torch.__version__,
            "sentence_transformers_version": __import__("sentence_transformers").__version__,
            "local_files_only": True,
        },
        "model_files": model_files,
        "source_texts": source_hashes,
        "groups": {
            group: {
                "count": int(arrays[group].shape[0]),
                "dimensions": int(arrays[group].shape[1]),
                "array_sha256": array_sha256(arrays[group]),
                "keys_in_order_manifest": f"evidence/sid02/manifests/{name}.json",
                "timing": group_timings[group],
            }
            for group in arrays
        },
        "cache_file": str(npz_path),
        "cache_file_sha256": sha256_file(npz_path),
        "cache_file_bytes": npz_path.stat().st_size,
        "execution": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "load_seconds": round(load_seconds, 3),
            "total_seconds": round(total_seconds, 3),
            "peak_rss_mb_observed": round(peak_rss / (1024 * 1024), 2) if peak_rss else None,
            "batch_size": 64,
        },
        "keys": {
            group: keys[group]
            for group in keys
        },
    }
    dump_json(manifest_path, manifest)
    print(f"{name}: wrote {npz_path} ({manifest['cache_file_bytes']} bytes) total={total_seconds:.2f}s")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["relate_diagnostic", "scifact", "code_ast", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    names = ["relate_diagnostic", "scifact", "code_ast"] if args.cohort == "all" else [args.cohort]
    manifests = {}
    manifest_out = EVIDENCE / "embeddings_manifest.json"
    if manifest_out.exists() and not args.force:
        manifests = load_json(manifest_out)  # type: ignore[assignment]
    for name in names:
        manifests[name] = build(name, force=args.force)
    dump_json(manifest_out, manifests)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
