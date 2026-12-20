"""Freeze RELATE-SID-02 cohort manifests and local cohort text caches.

Raw datasets/text remain in ignored `.writer/sid02/`; compact manifests are
written to `evidence/sid02/manifests/` for reproducibility and review.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from common import (
    COHORTS,
    EVIDENCE,
    ROOT,
    SCIFACT_URL,
    SCIFACT_ZIP_SHA256,
    dump_json,
    ensure_scifact,
    json_sha256,
    sha256_file,
    sha256_text,
)

from relate.python import PYTHON_RELATION_NAMES, extract_python_structure

CODE_ROOTS = {
    "relate": ROOT / "src",
    "ai": Path(r"C:\Projects\ai\src"),
    "writer": Path(r"C:\Projects\writer\packages"),
}
SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "build",
    "dist",
    "tests",
    "test",
}
MAX_CODE_FUNCTIONS_PER_REPO = 400
MAX_SOURCE_BYTES = 200_000


def _load_relate() -> tuple[dict, list[dict]]:
    base = ROOT / "corpus" / "relate-0.2.0"
    items = [
        json.loads(line)
        for line in (base / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = [
        json.loads(line)
        for line in (base / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    split = json.loads((base / "splits" / "entity.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in items}
    catalogue = {
        part: [item["id"] for item in items if split["by_item"].get(item["id"]) == part]
        for part in ("train", "dev", "test")
    }

    def build_queries(part: str) -> list[dict]:
        members = set(catalogue[part])
        out = []
        for query in queries:
            if query.get("target_item_id") not in members:
                continue
            relevance = {}
            for positive in query.get("positives", []):
                if positive["item_id"] in members:
                    relevance[positive["item_id"]] = int(positive["grade"])
            if query["target_item_id"] not in relevance:
                relevance[query["target_item_id"]] = 3
            out.append(
                {
                    "query_id": query["id"],
                    "text": query["text"],
                    "catalogue_split": part,
                    "qrels": relevance,
                    "hard_negative_ids": [
                        row["item_id"]
                        for row in query.get("hard_negatives", [])
                        if row["item_id"] in members
                    ],
                    "target_item_id": query["target_item_id"],
                }
            )
        return out

    cohort = {
        "cohort": "relate_diagnostic",
        "source": {
            "path": "corpus/relate-0.2.0",
            "split_file": "splits/entity.json",
            "corpus_manifest_sha256": sha256_file(base / "manifest.json"),
            "items_sha256": sha256_file(base / "items.jsonl"),
            "queries_sha256": sha256_file(base / "queries.jsonl"),
        },
        "items": {
            item_id: {
                "text": by_id[item_id]["text"],
                "split": split["by_item"][item_id],
                "entity_family": by_id[item_id].get("entity_family", ""),
                "template_family": by_id[item_id].get("template_family", ""),
                "domain": by_id[item_id].get("domain", ""),
            }
            for item_id in by_id
        },
        "catalogues": catalogue,
        "fit_item_ids": catalogue["train"],
        "validation_catalogue_item_ids": catalogue["dev"],
        "test_catalogue_item_ids": catalogue["test"],
        "validation_queries": build_queries("dev"),
        "test_queries": build_queries("test"),
    }
    manifest = {
        "cohort": "relate_diagnostic",
        "source": cohort["source"],
        "split": "entity",
        "counts": {
            "items": len(items),
            "train_items": len(catalogue["train"]),
            "validation_items": len(catalogue["dev"]),
            "test_items": len(catalogue["test"]),
            "validation_queries": len(cohort["validation_queries"]),
            "test_queries": len(cohort["test_queries"]),
        },
        "fit_item_ids": catalogue["train"],
        "validation_catalogue_item_ids": catalogue["dev"],
        "test_catalogue_item_ids": catalogue["test"],
        "validation_query_ids": [q["query_id"] for q in cohort["validation_queries"]],
        "test_query_ids": [q["query_id"] for q in cohort["test_queries"]],
        "validation_qrels": {q["query_id"]: q["qrels"] for q in cohort["validation_queries"]},
        "test_qrels": {q["query_id"]: q["qrels"] for q in cohort["test_queries"]},
        "full_texts_in": ".writer/sid02/cohorts/relate_diagnostic.json",
    }
    manifest["manifest_sha256"] = json_sha256(manifest)
    return cohort, manifest


def _load_scifact() -> tuple[dict, dict]:
    base = ensure_scifact()
    docs = [
        json.loads(line)
        for line in (base / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = [
        json.loads(line)
        for line in (base / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qrels: dict[str, dict[str, list[tuple[str, int]]]] = {"train": {}, "test": {}}
    for split in ("train", "test"):
        for line in (base / "qrels" / f"{split}.tsv").read_text(encoding="utf-8").splitlines()[1:]:
            query_id, doc_id, score = line.split("\t")
            if int(score) > 0:
                qrels[split].setdefault(query_id, []).append((doc_id, int(score)))
        for query_id in qrels[split]:
            qrels[split][query_id].sort()

    all_positive_docs = {
        doc_id
        for split in ("train", "test")
        for rows in qrels[split].values()
        for doc_id, _ in rows
    }
    doc_ids = [doc["_id"] for doc in docs]
    fit_doc_ids = [doc_id for doc_id in doc_ids if doc_id not in all_positive_docs]
    train_positive_docs = {doc_id for rows in qrels["train"].values() for doc_id, _ in rows}
    test_positive_docs = {doc_id for rows in qrels["test"].values() for doc_id, _ in rows}
    test_only_docs = sorted(test_positive_docs - train_positive_docs)
    test_only_set = set(test_only_docs)
    cold_query_ids = sorted(
        query_id
        for query_id, rows in qrels["test"].items()
        if rows and all(doc_id in test_only_set for doc_id, _ in rows)
    )
    combine = lambda doc: f"{doc.get('title', '').strip()}\n{doc.get('text', '').strip()}".strip()
    cohort = {
        "cohort": "scifact",
        "docs": {
            doc["_id"]: {"text": combine(doc), "title": doc.get("title", "")}
            for doc in docs
        },
        "queries": {query["_id"]: query["text"] for query in queries},
        "fit_doc_ids": fit_doc_ids,
        "catalogue_doc_ids": doc_ids,
        "qrels": {
            split: {query_id: dict(rows) for query_id, rows in split_map.items()}
            for split, split_map in qrels.items()
        },
        "validation_query_ids": sorted(qrels["train"]),
        "test_query_ids": sorted(qrels["test"]),
        "cold_start": {
            "catalogue_doc_ids": test_only_docs,
            "query_ids": cold_query_ids,
            "qrels": {query_id: dict(qrels["test"][query_id]) for query_id in cold_query_ids},
        },
    }
    manifest = {
        "cohort": "scifact",
        "source": {
            "url": SCIFACT_URL,
            "zip_sha256": SCIFACT_ZIP_SHA256,
            "license": "cc-by-sa-4.0",
            "hf_dataset": "BeIR/scifact",
        },
        "counts": {
            "docs": len(docs),
            "queries": len(queries),
            "fit_docs": len(fit_doc_ids),
            "validation_queries": len(cohort["validation_query_ids"]),
            "test_queries": len(cohort["test_query_ids"]),
            "positive_docs_train": len(train_positive_docs),
            "positive_docs_test": len(test_positive_docs),
            "positive_docs_test_only": len(test_only_docs),
            "cold_start_docs": len(test_only_docs),
            "cold_start_queries": len(cold_query_ids),
        },
        "fit_doc_ids": fit_doc_ids,
        "catalogue_doc_ids": doc_ids,
        "validation_query_ids": cohort["validation_query_ids"],
        "test_query_ids": cohort["test_query_ids"],
        "validation_qrels": cohort["qrels"]["train"],
        "test_qrels": cohort["qrels"]["test"],
        "cold_start": {
            "catalogue_doc_ids": test_only_docs,
            "query_ids": cold_query_ids,
            "qrels": cohort["cold_start"]["qrels"],
        },
        "full_texts_in": ".writer/sid02/cohorts/scifact.json",
    }
    manifest["manifest_sha256"] = json_sha256(manifest)
    return cohort, manifest


def _normalize_source(source: str) -> str:
    lines = [line.rstrip() for line in source.splitlines()]
    out: list[str] = []
    blank = False
    for line in lines:
        if not line.strip():
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(line)
            blank = False
    return "\n".join(out).strip()


def _iter_python_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        parts = {part.lower() for part in path.parts}
        if parts & SKIP_DIR_NAMES:
            continue
        name = path.name.lower()
        if name.startswith("test_") or name == "conftest.py":
            continue
        try:
            if path.stat().st_size > MAX_SOURCE_BYTES:
                continue
        except OSError:
            continue
        yield path


def _extract_repo(repo: str, root: Path) -> list[dict]:
    candidates: list[dict] = []
    for path in _iter_python_files(root):
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.end_lineno is None or node.end_lineno - node.lineno + 1 < 3:
                continue
            # Dedent source that lives inside a top-level construct by using the
            # exact node segment from ast, so the standalone parse is valid.
            segment = ast.get_source_segment(text, node)
            if not segment or not segment.strip():
                continue
            normalized = _normalize_source(segment)
            try:
                structure = extract_python_structure(normalized + "\n")
            except (SyntaxError, ValueError):
                continue
            source_hash = sha256_text(normalized)
            selection_key = sha256_text(f"{repo}|{rel}|{node.name}|{node.lineno}|{source_hash}")
            candidates.append(
                {
                    "repo": repo,
                    "path": rel,
                    "function": node.name,
                    "lineno": node.lineno,
                    "end_lineno": node.end_lineno,
                    "source_sha256": source_hash,
                    "selection_key": selection_key,
                    "text": normalized,
                    "coords": {
                        name: float(value)
                        for name, value in zip(
                            PYTHON_RELATION_NAMES,
                            structure.as_array(),
                            strict=True,
                        )
                    },
                }
            )
    # Deduplicate identical normalized source within repository.
    unique: dict[str, dict] = {}
    for candidate in sorted(candidates, key=lambda item: item["selection_key"]):
        unique.setdefault(candidate["source_sha256"], candidate)
    return sorted(
        unique.values(), key=lambda item: item["selection_key"]
    )[:MAX_CODE_FUNCTIONS_PER_REPO]


def _load_code() -> tuple[dict, dict]:
    functions: list[dict] = []
    per_repo = {}
    for repo, root in CODE_ROOTS.items():
        selected = _extract_repo(repo, root)
        per_repo[repo] = len(selected)
        for index, item in enumerate(selected):
            item["id"] = f"code-{repo}-{index:04d}"
            if repo in ("relate", "ai"):
                validation_key = sha256_text(f"val|{item['selection_key']}")
                item["split"] = "validation" if int(validation_key[:8], 16) % 100 < 15 else "train"
            else:
                item["split"] = "test"
            functions.append(item)
    train_ids = sorted(f["id"] for f in functions if f["split"] == "train")
    validation_ids = sorted(f["id"] for f in functions if f["split"] == "validation")
    test_ids = sorted(f["id"] for f in functions if f["split"] == "test")
    cohort = {
        "cohort": "code_ast",
        "functions": {
            f["id"]: {
                "text": f["text"],
                "repo": f["repo"],
                "path": f["path"],
                "function": f["function"],
                "lineno": f["lineno"],
                "end_lineno": f["end_lineno"],
                "source_sha256": f["source_sha256"],
                "selection_key": f["selection_key"],
                "split": f["split"],
                "coords": f["coords"],
            }
            for f in functions
        },
        "fit_function_ids": train_ids,
        "validation_function_ids": validation_ids,
        "test_function_ids": test_ids,
        "relation_names": list(PYTHON_RELATION_NAMES),
    }
    manifest = {
        "cohort": "code_ast",
        "source": {
            "roots": {repo: str(root) for repo, root in CODE_ROOTS.items()},
            "selection": "sha256-hash ordered, <=400/repo, top-level functions >=3 lines, no tests, no duplicates, <=200KB file",
            "relation_names": list(PYTHON_RELATION_NAMES),
        },
        "per_repo_candidates": per_repo,
        "counts": {
            "functions": len(functions),
            "train": len(train_ids),
            "validation": len(validation_ids),
            "test": len(test_ids),
            "by_repo": dict(Counter(f["repo"] for f in functions)),
            "by_repo_split": {
                f"{repo}/{split}": count
                for (repo, split), count in sorted(
                    Counter((f["repo"], f["split"]) for f in functions).items()
                )
            },
        },
        "fit_function_ids": train_ids,
        "validation_function_ids": validation_ids,
        "test_function_ids": test_ids,
        "function_metadata": {
            f["id"]: {
                "repo": f["repo"],
                "path": f["path"],
                "function": f["function"],
                "lineno": f["lineno"],
                "end_lineno": f["end_lineno"],
                "source_sha256": f["source_sha256"],
                "split": f["split"],
                "coords": f["coords"],
            }
            for f in functions
        },
        "full_texts_in": ".writer/sid02/cohorts/code_ast.json",
    }
    manifest["manifest_sha256"] = json_sha256(manifest)
    return cohort, manifest


def main() -> int:
    COHORTS.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "manifests").mkdir(parents=True, exist_ok=True)
    builders = [
        ("relate_diagnostic", _load_relate),
        ("scifact", _load_scifact),
        ("code_ast", _load_code),
    ]
    for name, builder in builders:
        cohort, manifest = builder()
        dump_json(COHORTS / f"{name}.json", cohort)
        dump_json(EVIDENCE / "manifests" / f"{name}.json", manifest)
        print(name, manifest["counts"])
        print("  manifest_sha256", manifest["manifest_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
