"""Shared paths and provenance helpers for RELATE-SID-02 experiments."""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / ".writer" / "sid02"
DATASETS = CACHE / "datasets"
COHORTS = CACHE / "cohorts"
EMBEDDINGS = CACHE / "embeddings"
EVIDENCE = ROOT / "evidence" / "sid02"

SCIFACT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)
SCIFACT_ZIP_SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_SNAPSHOT = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MODEL_MAX_LENGTH = 256


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def json_sha256(value: object) -> str:
    return sha256_text(canonical_json(value))


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
        digest.update(str(contiguous.shape).encode("utf-8"))
        digest.update(b"|")
        digest.update(contiguous.tobytes())
        digest.update(b"|")
    return digest.hexdigest()


def dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_scifact() -> Path:
    """Download the public SciFact zip once, verify hash, extract and return root."""
    target = DATASETS / "scifact" / "scifact"
    zip_path = DATASETS / "scifact" / "scifact.zip"
    if not target.exists():
        if not zip_path.exists():
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(SCIFACT_URL, timeout=120) as response:
                zip_path.write_bytes(response.read())
        actual = sha256_file(zip_path)
        if actual != SCIFACT_ZIP_SHA256:
            raise RuntimeError(f"SciFact zip hash mismatch: {actual}")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(DATASETS / "scifact")
    return target
