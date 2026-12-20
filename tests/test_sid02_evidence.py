"""Regression checks for committed SID-02 manifests and result artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "sid02"
RESULTS = EVIDENCE / "results"
MANIFESTS = EVIDENCE / "manifests"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_manifests_are_self_consistent_and_hashed() -> None:
    for name in ("relate_diagnostic", "scifact", "code_ast"):
        manifest = _json(MANIFESTS / f"{name}.json")
        stored = manifest.pop("manifest_sha256")
        assert stored == _json_sha256(manifest), name
        counts = manifest["counts"]
        if name == "relate_diagnostic":
            assert len(manifest["fit_item_ids"]) == counts["train_items"]
            assert len(manifest["validation_catalogue_item_ids"]) == counts["validation_items"]
            assert len(manifest["test_catalogue_item_ids"]) == counts["test_items"]
            assert len(manifest["validation_query_ids"]) == counts["validation_queries"]
            assert len(manifest["test_query_ids"]) == counts["test_queries"]
            assert set(manifest["fit_item_ids"]).isdisjoint(manifest["test_catalogue_item_ids"])
        elif name == "scifact":
            assert len(manifest["fit_doc_ids"]) == counts["fit_docs"]
            assert len(manifest["catalogue_doc_ids"]) == counts["docs"]
            assert len(manifest["test_query_ids"]) == counts["test_queries"]
            assert len(manifest["validation_query_ids"]) == counts["validation_queries"]
            positives = {
                doc_id
                for qrels in (manifest["validation_qrels"], manifest["test_qrels"])
                for rows in qrels.values()
                for doc_id in rows
            }
            assert set(manifest["fit_doc_ids"]).isdisjoint(positives)
            cold = manifest["cold_start"]
            assert set(cold["catalogue_doc_ids"]) == {
                doc_id for rows in manifest["test_qrels"].values() for doc_id in rows
            } - {
                doc_id for rows in manifest["validation_qrels"].values() for doc_id in rows
            }
            assert set(cold["query_ids"]) <= set(manifest["test_query_ids"])
        else:
            assert len(manifest["fit_function_ids"]) == counts["train"]
            assert len(manifest["validation_function_ids"]) == counts["validation"]
            assert len(manifest["test_function_ids"]) == counts["test"]
            fit = set(manifest["fit_function_ids"])
            validation = set(manifest["validation_function_ids"])
            test = set(manifest["test_function_ids"])
            assert fit.isdisjoint(validation)
            assert fit.isdisjoint(test)
            assert validation.isdisjoint(test)
            meta = manifest["function_metadata"]
            assert all(meta[fid]["repo"] in {"relate", "ai"} for fid in fit | validation)
            assert all(meta[fid]["repo"] == "writer" for fid in test)
            assert set(meta) == fit | validation | test


def test_embedding_manifest_pins_real_local_model_and_hashes() -> None:
    manifest = _json(EVIDENCE / "embeddings_manifest.json")
    assert set(manifest) == {"relate_diagnostic", "scifact", "code_ast"}
    for name, entry in manifest.items():
        assert entry["model"]["id"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert entry["model"]["snapshot"] == "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
        assert entry["model"]["dimensions"] == 384
        assert entry["model"]["device"] == "cpu"
        assert entry["model"]["local_files_only"] is True
        assert "model.safetensors" in entry["model_files"]
        assert entry["model_files"]["model.safetensors"]["sha256"]
        for data in entry["groups"].values():
            assert data["count"] > 0
            assert data["dimensions"] == 384
            assert len(data["array_sha256"]) == 64
            assert data["array_sha256"] in json.dumps(entry["groups"])
            assert name in entry["cache_file"]
            # Raw embeddings stay in ignored cache paths, not evidence/.
            assert ".writer" in entry["cache_file"]


def test_result_artifacts_cover_cohorts_and_have_bounded_interval_estimates() -> None:
    expected = {
        "relate_diagnostic_validation": 72,
        "relate_diagnostic_test": 78,
        "scifact_validation": 809,
        "scifact_test": 300,
        "scifact_cold_start": 104,
        "code_ast_validation": 86,
        "code_ast_test": 400,
    }
    for name, query_count in expected.items():
        payload = _json(RESULTS / f"{name}.json")
        assert payload["metadata"]["query_count"] == query_count
        methods = payload["methods"]
        assert "B_cosine_100" in methods
        assert "H_longest_prefix" in methods
        assert "R_recon_top_100" in methods
        for method in methods.values():
            metrics = method["metrics"]
            for key in ("ndcg_at_10", "recall_at_10", "candidate_recall_at_10"):
                assert 0.0 <= metrics[key] <= 1.0
            for comparison in method.get("paired", {}).values():
                for interval in comparison.values():
                    if not isinstance(interval, dict) or "ci_low" not in interval:
                        continue
                    assert -1.0 <= interval["ci_low"] <= interval["ci_high"] <= 1.0
                    assert -1.0 <= interval["mean"] <= 1.0

    key_summary = _json(RESULTS / "key_summary.json")
    curves = _json(RESULTS / "budget_curves.json")
    assert set(key_summary) == set(expected)
    assert "scifact_test" in curves and "B_cosine" in curves["scifact_test"]
    assert "H" in curves["scifact_test"] and "R" in curves["scifact_test"]


def test_lifecycle_and_timing_artifacts_are_present_and_honest() -> None:
    lifecycle = _json(RESULTS / "lifecycle.json")
    assert lifecycle["seed_stability"]["representations"]["H"]["config"]["seeds"] == [0, 1, 2, 3, 4]
    unseen = lifecycle["rebuild_and_unseen"]["unseen_items_without_refit"]
    assert unseen["deterministic_repeat"] is True
    assert unseen["cold_doc_count"] == 102
    operational = lifecycle["operational_checks"]
    assert operational["active_old_status"] == "resolved"
    assert operational["retired_entry_status"] == "retired_entry"
    assert operational["unknown_representation_status"] == "unknown_representation"
    assert operational["version_coexistence_namespaces"] == 2

    timing = _json(RESULTS / "timing_scifact_test.json")
    assert timing["queries_measured"] == 300
    assert timing["query_embedding_stage"]["n"] == 60
    assert "B_cosine_100" in timing["retrieval_stage_given_cached_query_embedding"]
    assert "H_recon_expand_f5" in timing["retrieval_stage_given_cached_query_embedding"]
    for row in timing["retrieval_stage_given_cached_query_embedding"].values():
        assert row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
