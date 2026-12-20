"""Summarize SID-02 result artifacts into key tables and budget curves."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "evidence" / "sid02" / "results"

KEY_METHODS = [
    "A_random_full",
    "B_cosine_100",
    "D_pca_100",
    "BM25_100",
    "HybridLexDense_100",
    "C_relation_100",
    "H_exact",
    "H_prefix_d1",
    "H_prefix_d2",
    "H_prefix_d3",
    "H_adaptive_f5",
    "H_adaptive_f10",
    "H_recon_expand_f5",
    "H_neighbor_f5",
    "H_multi_codebook_d2",
    "H_prefix_d2_rerank_cosine",
    "H_adaptive_f5_rerank_cosine",
    "H_hybrid_union_10",
    "H_recon_top_10",
    "R_exact",
    "R_prefix_d1",
    "R_prefix_d2",
    "R_prefix_d3",
    "R_adaptive_f5",
    "R_adaptive_f10",
    "R_recon_expand_f5",
    "R_prefix_d2_rerank_cosine",
    "R_adaptive_f5_rerank_cosine",
    "R_hybrid_union_10",
    "R_recon_top_10",
    "RP_prefix_d1",
    "RP_prefix_d2",
    "RP_adaptive_f5",
    "RP_adaptive_f10",
    "RP_recon_expand_f5",
    "RP_recon_top_10",
    "RP_prefix_d2_rerank_relation",
    "RP_adaptive_f10_rerank_relation",
    "R_adaptive_f10_rerank_relation",
    "H_adaptive_f10_rerank_relation",
]


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def key_row(method: dict) -> dict:
    metrics = method["metrics"]
    return {
        "ndcg_at_10": metrics["ndcg_at_10"],
        "recall_at_10": metrics["recall_at_10"],
        "mrr_at_10": metrics["mrr_at_10"],
        "hit_at_1": metrics["hit_at_1"],
        "hit_at_5": metrics["hit_at_5"],
        "candidate_recall_at_10": metrics["candidate_recall_at_10"],
        "mean_pool_size": metrics["mean_pool_size"],
        "mean_candidate_fraction": metrics["mean_candidate_fraction"],
        "candidate_reduction_ratio": metrics["candidate_reduction_ratio"],
        "fallback_rate": metrics["fallback_rate"],
        "mean_fallbacks": metrics["mean_fallbacks"],
        "empty_result_rate": metrics["empty_result_rate"],
        "latency_ms_mean": metrics["latency_ms_mean"],
        "latency_ms_p50": metrics["latency_ms_p50"],
        "latency_ms_p95": metrics["latency_ms_p95"],
    }


def build_curves(results: dict) -> dict:
    methods = results["methods"]
    curves = {}
    for label, prefix in (
        ("B_cosine", "B_cosine_"),
        ("D_pca", "D_pca_"),
        ("BM25", "BM25_"),
        ("HybridLexDense", "HybridLexDense_"),
        ("H_recon_top", "H_recon_top_"),
        ("R_recon_top", "R_recon_top_"),
        ("RP_recon_top", "RP_recon_top_"),
    ):
        series = []
        for name, method in sorted(methods.items()):
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix):]
            if not suffix.isdigit():
                continue
            series.append(
                {
                    "budget_fraction_target": int(suffix) / 100.0,
                    **key_row(method),
                }
            )
        if series:
            curves[label] = sorted(series, key=lambda row: row["budget_fraction_target"])
    for key in ("H", "R", "RP"):
        prefix_series = []
        for depth in (1, 2, 3):
            name = f"{key}_prefix_d{depth}"
            if name in methods:
                prefix_series.append({"depth": depth, **key_row(methods[name])})
        adaptive_series = []
        for frac in (2, 5, 10, 20):
            name = f"{key}_adaptive_f{frac}"
            if name in methods:
                adaptive_series.append({"target_fraction": frac / 100.0, **key_row(methods[name])})
        hybrid_series = []
        for frac in (5, 10, 20, 30, 50, 75):
            name = f"{key}_hybrid_union_{frac}"
            if name in methods:
                hybrid_series.append({"target_fraction": frac / 100.0, **key_row(methods[name])})
        if prefix_series or adaptive_series or hybrid_series:
            curves[key] = {
                "prefix_depths": prefix_series,
                "adaptive_targets": adaptive_series,
                "hybrid_union_cosine": hybrid_series,
            }
    return curves


def main() -> int:
    files = {
        "relate_diagnostic_validation": load("relate_diagnostic_validation"),
        "relate_diagnostic_test": load("relate_diagnostic_test"),
        "scifact_validation": load("scifact_validation"),
        "scifact_test": load("scifact_test"),
        "scifact_cold_start": load("scifact_cold_start"),
        "code_ast_validation": load("code_ast_validation"),
        "code_ast_test": load("code_ast_test"),
    }
    summary = {}
    for name, payload in files.items():
        methods = payload["methods"]
        summary[name] = {
            "metadata": {
                key: payload.get("metadata", {}).get(key)
                for key in (
                    "cohort",
                    "split",
                    "fit_count",
                    "catalogue_count",
                    "query_count",
                    "source_manifest_sha256",
                    "relation_projection_hash",
                )
            },
            "methods": {
                method: {
                    **key_row(data),
                    "paired": data.get("paired", {}),
                }
                for method, data in sorted(methods.items())
            },
        }
    (RESULTS / "key_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    curves = {name: build_curves(payload) for name, payload in files.items()}
    (RESULTS / "budget_curves.json").write_text(
        json.dumps(curves, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("wrote key_summary.json and budget_curves.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
